"""Cache plate-crop DINOv2 features for the public DFood-TJ development study."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from download_food_detector import FILES as DETECTOR_FILES, MODEL_ID, REVISION, digest as upstream_digest
from foodcal.chinese_portions import PlateLocator, plate_box
from foodcal.dfood_visual import possible_lcd
from foodcal.dino_patch_features import encode_single_rgb_batch
from foodcal.file_lock import lock_exclusive
from infer_dfood_region_bags import prep_plate
from run_dfood_energy_public import ENCODER, ENCODER_HASHES, load_dataset, verified_encoder
from score_dfood_energy_loss import digest, read, write_new


DATASET = ROOT / "data/processed/dfood_energy_public_676"
OUTPUT = ROOT / "runs/dfood_plate_features_public_676"
DETECTOR = ROOT / "models/grounding-dino-tiny"
ROLES = ("train", "development", "calibration")
PATCH_COUNT = 64
TOKEN_WIDTH = 384
ENCODER_BATCH = 8


def detector_identity(detector_dir):
    provenance_path = detector_dir / "provenance.json"
    provenance = read(provenance_path)
    if (provenance["model_id"], provenance["revision"]) != (MODEL_ID, REVISION):
        raise ValueError("Grounding DINO provenance does not match the pinned upstream release")
    for name, (size, expected) in DETECTOR_FILES.items():
        path = detector_dir / name
        if path.stat().st_size != size or upstream_digest(path, size, expected) != expected:
            raise ValueError(f"Grounding DINO asset does not match upstream: {name}")
    return {"model": MODEL_ID, "revision": REVISION, "device": "cpu",
            "provenance_sha256": digest(provenance_path),
            "upstream_digests": {name: expected for name, (_, expected) in DETECTOR_FILES.items()}}


def make_protocol(dataset, detector_dir, device, chunk_size, cohorts):
    project_inputs = (
        Path(__file__).resolve(), ROOT / "foodcal/chinese_portions.py", ROOT / "foodcal/detection.py",
        ROOT / "foodcal/regions.py", ROOT / "foodcal/dfood_visual.py", ROOT / "foodcal/dino_patch_features.py",
        ROOT / "foodcal/context_mass.py", ROOT / "scripts/infer_dfood_region_bags.py",
    )
    for name, expected in ENCODER_HASHES.items():
        if digest(ENCODER / name) != expected:
            raise ValueError(f"DINOv2 asset does not match upstream: {name}")
    return {
        "source": str(dataset), "manifest_sha256": digest(dataset / "manifest.json"),
        "photos_by_role": {role: len(cohorts[role]) for role in ROLES},
        "detector_dir": str(detector_dir), "detector": detector_identity(detector_dir),
        "encoder_sha256": ENCODER_HASHES, "encoder_device": device, "encoder_batch": ENCODER_BATCH,
        "chunk_size": chunk_size, "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
        "versions": {name: version(name) for name in ("torch", "torchvision", "transformers", "numpy", "Pillow")},
        "inputs_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in project_inputs},
        "scope": "EXIF-oriented native RGB; CPU plate or bowl localization; historical ellipse mask at native crop "
                 "aspect ratio; shared LCD masking and public DINOv2 grid. Missing or ambiguous plate uses "
                 "the full-RGB baseline preprocessing. No heldout photo is opened.",
    }


def photo_view(row, locator):
    path = ROOT / row["path"]
    if digest(path) != row["image_sha256"]:
        raise ValueError(f"Source photo changed: {row['photo']}")
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    started = perf_counter()
    box = plate_box(image, locator)
    detect_seconds = perf_counter() - started
    if box is None:
        view = image
    else:
        view, _, _ = prep_plate(image, box)
    pixels = np.array(view)
    pixels[possible_lcd(pixels)] = (122, 117, 106)
    return Image.fromarray(pixels), {
        "photo": row["photo"], "image_sha256": row["image_sha256"], "rgb_size": list(image.size),
        "plate_box": box, "view_size": list(view.size), "detect_seconds": detect_seconds,
    }


def chunks(cohorts, size, roles=ROLES):
    for role in roles:
        rows = cohorts[role]
        for start in range(0, len(rows), size):
            yield f"{role}-{start:04d}", rows[start:start + size]


def validate_chunk(path, rows, *, return_tokens=False):
    receipt = read(path / "receipt.json")
    token_path = path / "tokens.npy"
    if (receipt["tokens_sha256"] != digest(token_path)
            or [(r["photo"], r["image_sha256"]) for r in receipt["photos"]]
            != [(r["photo"], r["image_sha256"]) for r in rows]):
        raise ValueError(f"Feature chunk does not match its frozen source rows: {path.name}")
    features = np.load(token_path, allow_pickle=False)
    if (features.shape != (len(rows), PATCH_COUNT + 1, TOKEN_WIDTH) or features.dtype != np.float16
            or not np.isfinite(features).all()):
        raise ValueError(f"Unexpected feature array in {path.name}")
    return (receipt, features) if return_tokens else receipt


@torch.inference_mode()
def write_chunk(path, rows, locator, encoder, device):
    tokens, records = [], []
    encode_seconds = 0.
    for start in range(0, len(rows), ENCODER_BATCH):
        prepared = [photo_view(row, locator) for row in rows[start:start + ENCODER_BATCH]]
        views, observations = zip(*prepared, strict=True)
        started = perf_counter()
        tokens.append(encode_single_rgb_batch(views, encoder, device))
        # The encoder returns a CPU array, so GPU devices have completed their work at this point.
        encode_seconds += perf_counter() - started
        records.extend(observations)
    with TemporaryDirectory(dir=path.parent, prefix=".chunk-") as staging:
        ready = Path(staging) / path.name
        ready.mkdir()
        token_path = ready / "tokens.npy"
        np.save(token_path, np.concatenate(tokens), allow_pickle=False)
        write_new(ready / "receipt.json", {
            "tokens_sha256": digest(token_path), "photos": records, "encode_seconds": encode_seconds,
        })
        validate_chunk(ready, rows)
        ready.rename(path)


def elapsed_summary(values):
    return {"sum": float(sum(values)), "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def cache_unlocked(output, protocol, cohorts, detector_dir, device, chunk_size):
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if read(protocol_path) != protocol:
            raise ValueError("Cannot resume with a different manifest, software environment or feature protocol")
    else:
        write_new(protocol_path, protocol)
    index = list(chunks(cohorts, chunk_size))
    locator = encoder = None
    completed = output / "receipt.json"
    if completed.exists():
        return load_receipt(output)
    results, hashes = {role: [] for role in ROLES}, {}
    for number, (name, rows) in enumerate(index, start=1):
        path = output / name
        if not path.exists():
            if locator is None:
                locator = PlateLocator(model_dir=detector_dir, device="cpu")
                encoder = verified_encoder(device)
            write_chunk(path, rows, locator, encoder, device)
        receipt = validate_chunk(path, rows)
        hashes[name] = digest(path / "receipt.json")
        results[rows[0]["role"]].append(receipt)
        print(f"{number}/{len(index)} {name}: {sum(r['plate_box'] is not None for r in receipt['photos'])}"
              f"/{len(rows)} found plates", flush=True)
    summary = {}
    for role, receipts in results.items():
        observations = [row for receipt in receipts for row in receipt["photos"]]
        located = sum(row["plate_box"] is not None for row in observations)
        summary[role] = {
            "meals": len(observations), "located": located, "fallback": len(observations) - located,
            "detect_seconds_per_photo": elapsed_summary([row["detect_seconds"] for row in observations]),
            "encode_seconds": sum(receipt["encode_seconds"] for receipt in receipts),
        }
    receipt = {"protocol_sha256": digest(protocol_path), "chunks_sha256": hashes, "roles": summary}
    write_new(completed, receipt)
    return receipt


def extract(dataset: Path, output: Path, detector_dir: Path, *, device="cpu", chunk_size=16):
    """Extract or resume only train, development and calibration features."""
    dataset, output, detector_dir = (path.resolve() for path in (dataset, output, detector_dir))
    if chunk_size < 1 or chunk_size % ENCODER_BATCH:
        raise ValueError(f"Chunk size must be a positive multiple of {ENCODER_BATCH}")
    cohorts = load_dataset(dataset)
    protocol = make_protocol(dataset, detector_dir, device, chunk_size, cohorts)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".extract.lock").open("a+b") as lock:
        lock_exclusive(lock)
        return cache_unlocked(output, protocol, cohorts, detector_dir, device, chunk_size)


def load_receipt(output: Path):
    """Check the completed index and return cohort-level coverage and timing."""
    receipt = read(output / "receipt.json")
    if digest(output / "protocol.json") != receipt["protocol_sha256"]:
        raise ValueError("Feature index no longer matches the frozen protocol")
    for chunk, expected in receipt["chunks_sha256"].items():
        if digest(output / chunk / "receipt.json") != expected:
            raise ValueError(f"Receipt changed in feature chunk {chunk}")
    return receipt


def load_features(dataset: Path, output: Path, roles: tuple[str, ...]):
    """Return regions, mask and whole vectors in the requested role and manifest order."""
    if not roles or len(set(roles)) != len(roles) or not set(roles) <= set(ROLES):
        raise ValueError("Select distinct train, development or calibration roles")
    protocol = read(output / "protocol.json")
    receipt = load_receipt(output)
    if digest(dataset / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Frozen feature cache is for a different source manifest")
    cohorts = load_dataset(dataset)
    matrices = []
    for chunk, rows in chunks(cohorts, protocol["chunk_size"], roles):
        if chunk not in receipt["chunks_sha256"]:
            raise ValueError(f"Chunk absent from the completed feature index: {chunk}")
        _, features = validate_chunk(output / chunk, rows, return_tokens=True)
        matrices.append(features)
    features = torch.from_numpy(np.concatenate(matrices).astype(np.float32))
    regions = features[:, 1:]
    return regions, torch.ones(regions.shape[:2], dtype=torch.bool), features[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu",
                        help="DINOv2 embedding device; plate detection always runs on CPU")
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    receipt = extract(args.dataset, args.output, args.detector, device=args.device, chunk_size=args.chunk_size)
    print(f"Completed {args.output}: {receipt['roles']}")


if __name__ == "__main__":
    main()
