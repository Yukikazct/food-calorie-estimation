"""Encode fixed padded plate rectangles using the sealed DFood-TJ detector boxes."""

import argparse
from importlib.metadata import version
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from extract_dfood_public_plate_features import (
    DATASET, ENCODER_BATCH, ENCODER_HASHES, OUTPUT as ELLIPSE_SOURCE, ROLES, ROOT, chunks, digest,
    elapsed_summary, encode_single_rgb_batch, load_dataset, load_receipt, lock_exclusive, possible_lcd,
    read, validate_chunk, verified_encoder, write_new,
)


OUTPUT = ROOT / "runs/dfood_plate_rect_features_public_676"
PADDING = .04


def rectangle_bounds(box, size):
    """Return clipped normalized bounds and the equivalent outward-rounded RGB crop."""
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("The frozen plate box has invalid normalized bounds")
    dx, dy = (right - left) * PADDING, (bottom - top) * PADDING
    extended = (max(0., left - dx), max(0., top - dy), min(1., right + dx), min(1., bottom + dy))
    x1, y1, x2, y2 = extended
    width, height = size
    return list(extended), (math.floor(x1 * width), math.floor(y1 * height),
                            math.ceil(x2 * width), math.ceil(y2 * height))


def rectangle_view(row, source):
    path = ROOT / row["path"]
    if digest(path) != row["image_sha256"]:
        raise ValueError(f"Source photo changed: {row['photo']}")
    with Image.open(path) as unrotated:
        image = ImageOps.exif_transpose(unrotated).convert("RGB")
    if list(image.size) != source["rgb_size"]:
        raise ValueError(f"EXIF-oriented dimensions changed for {row['photo']}")
    box = None
    if source["plate_box"] is not None:
        box, extent = rectangle_bounds(source["plate_box"], image.size)
        image = image.crop(extent)
    pixels = np.array(image)
    pixels[possible_lcd(pixels)] = (122, 117, 106)
    return Image.fromarray(pixels), source | {"rectangle_box": box, "view_size": list(image.size)}


@torch.inference_mode()
def record_chunk(path, rows, sources, encoder, device):
    before = perf_counter()
    features, observations = [], []
    encode_seconds = 0.
    for start in range(0, len(rows), ENCODER_BATCH):
        views = [rectangle_view(row, source) for row, source in
                 zip(rows[start:start + ENCODER_BATCH], sources[start:start + ENCODER_BATCH], strict=True)]
        images, records = zip(*views, strict=True)
        started = perf_counter()
        features.append(encode_single_rgb_batch(images, encoder, device))
        encode_seconds += perf_counter() - started
        observations.extend(records)
    seconds = perf_counter() - before
    with TemporaryDirectory(dir=path.parent, prefix=".chunk-") as staging:
        ready = Path(staging) / path.name
        ready.mkdir()
        np.save(ready / "tokens.npy", np.concatenate(features), allow_pickle=False)
        write_new(ready / "receipt.json", {"tokens_sha256": digest(ready / "tokens.npy"),
                  "photos": observations, "encode_seconds": encode_seconds,
                  "rectangle_rgb_and_encode_seconds": seconds})
        validate_chunk(ready, rows)
        ready.rename(path)


def run(dataset, output, ellipse_source, *, device="cpu"):
    dataset, output, ellipse_source = (p.resolve() for p in (dataset, output, ellipse_source))
    if output == ellipse_source:
        raise ValueError("The output must differ from the sealed ellipse detector cache")
    ellipse_protocol = read(ellipse_source / "protocol.json")
    ellipse_receipt = load_receipt(ellipse_source)
    manifest_sha = digest(dataset / "manifest.json")
    if (ellipse_protocol["manifest_sha256"] != manifest_sha
            or ellipse_protocol["encoder_sha256"] != ENCODER_HASHES):
        raise ValueError("The frozen detector boxes must match this dataset and DINOv2 version")
    if device != ellipse_protocol["encoder_device"]:
        raise ValueError("Use the same DINOv2 backend as the ellipse crop control")
    shared_sources = ("foodcal/dfood_visual.py", "foodcal/dino_patch_features.py", "foodcal/context_mass.py")
    if (any(digest(ROOT / path) != ellipse_protocol["inputs_sha256"][path] for path in shared_sources)
            or any(version(name) != pinned for name, pinned in ellipse_protocol["versions"].items())
            or torch.get_num_threads() != ellipse_protocol["torch_threads"]
            or cv2.getNumThreads() != ellipse_protocol["opencv_threads"]):
        raise ValueError("Use the same software and shared image preprocessing as the ellipse crop control")
    chunk_size = ellipse_protocol["chunk_size"]
    cohorts = load_dataset(dataset)
    protocol = {
        "source": str(dataset), "manifest_sha256": manifest_sha, "chunk_size": chunk_size,
        "detector_boxes_from": str(ellipse_source),
        "detector_receipt_sha256": digest(ellipse_source / "receipt.json"),
        "scope": "Locked CPU Grounding DINO plate boxes; crop with 4% of box width and height padding on "
                 "all sides, clipped to original image. No ellipse. No box uses full RGB. Train/dev/cal only.",
        "padding_each_side": PADDING, "encoder_device": device, "encoder_sha256": ENCODER_HASHES,
        "script_sha256": digest(Path(__file__)), "torch_threads": torch.get_num_threads(),
        "detection_timings": "Reused from the sealed ellipse detector run; no new localization pass.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".extract.lock").open("a+b") as lock:
        lock_exclusive(lock)
        protocol_path = output / "protocol.json"
        receipt_path = output / "receipt.json"
        if protocol_path.exists():
            if read(protocol_path) != protocol:
                raise ValueError("The frozen rectangle crop protocol does not match this request")
        else:
            write_new(protocol_path, protocol)
        if receipt_path.exists():
            return load_receipt(output)
        encoder = None
        checked, by_role = {}, {role: [] for role in ROLES}
        index = list(chunks(cohorts, chunk_size))
        for i, (name, rows) in enumerate(index, start=1):
            if name not in ellipse_receipt["chunks_sha256"]:
                raise ValueError(f"Missing sealed detector chunk {name}")
            source = validate_chunk(ellipse_source / name, rows)
            path = output / name
            if not path.exists():
                if encoder is None:
                    encoder = verified_encoder(device)
                record_chunk(path, rows, source["photos"], encoder, device)
            receipt = validate_chunk(path, rows)
            checked[name] = digest(path / "receipt.json")
            by_role[rows[0]["role"]].append(receipt)
            print(f"{i}/{len(index)} {name}: {len(rows)} encoded", flush=True)
        summary = {}
        for role, parts in by_role.items():
            photos = [photo for part in parts for photo in part["photos"]]
            located = sum(photo["rectangle_box"] is not None for photo in photos)
            summary[role] = {"meals": len(photos), "located": located, "fallback": len(photos) - located,
                             "detect_seconds_per_photo":
                                 elapsed_summary([photo["detect_seconds"] for photo in photos]),
                             "encode_seconds": sum(part["encode_seconds"] for part in parts),
                             "rectangle_rgb_and_encode_seconds":
                                 sum(part["rectangle_rgb_and_encode_seconds"] for part in parts)}
        receipt = {"protocol_sha256": digest(protocol_path), "chunks_sha256": checked, "roles": summary}
        write_new(receipt_path, receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--ellipse-source", type=Path, default=ELLIPSE_SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    receipt = run(args.dataset, args.output, args.ellipse_source, device=args.device)
    print(f"Completed {args.output}: {receipt['roles']}")


if __name__ == "__main__":
    main()
