"""Fit the published 180-way task on Apple Silicon using the notebook's verified image lists."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import perf_counter

from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]
import train_unified_dishes as study
from unified_images import read_split_manifest, verified_image
from foodcal.model import resolve_device
from foodcal.vireo_classifier import CONFIG_SHA256, ENCODER_DIR, ENCODER_SHA256

RELEASE = ROOT / "reports/course_submission"
LABELS = ROOT / "models/unified-dishes/class_ids.json"
TRAIN = ROOT / "notebooks/data/unified_train_val.csv.gz"
TEST = RELEASE / "evaluation_manifests/unified_test.csv"
TRAIN_SHA = "934444f01f61ce9790192ec95775cc51887517a6d8f65bd627fe051b8a0745f3"
TEST_SHA = "082f1c3e9282c77d3ff27289b85d2611c5921adc782500455ea1674b02f5f914"
IMAGES = {"food101": ROOT / "data/raw/food-101", "vireo": ROOT / "data/raw/vireofood172"}


def verified_groups(path, labels, reference, previous=()):
    expected = TEST_SHA if path == TEST else TRAIN_SHA
    if study.file_sha256(path) != expected:
        raise ValueError(f"Course split manifest changed: {path}")
    groups = read_split_manifest(path, labels)
    for (domain, split), rows in groups.items():
        if (len(rows) != reference["counts"][domain][split]
                or any(row.sha256 in previous for row in rows)):
            raise ValueError(f"Invalid or overlapping split: {domain}/{split}")
    return groups


@torch.no_grad()
def encode(rows, domain, split, encoder, out):
    device, dtype = encoder.device, encoder.dtype
    features = torch.empty((len(rows), 768), dtype=torch.float16)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(rows), 64):
            block = rows[i:i+64]
            images = pool.map(lambda r: verified_image(r, domain, IMAGES[domain]), block)
            pixels = torch.stack(list(images)).to(device, dtype=dtype)
            # Keep weights and numerically sensitive operations in float32 on MPS.
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "mps"):
                cls = encoder(pixel_values=pixels).last_hidden_state[:, 0]
            if i == 0 and device.type == "mps":
                reference = encoder(pixel_values=pixels[:8]).last_hidden_state[:, 0]
                if not (F.cosine_similarity(cls[:8].float(), reference) > .999).all():
                    raise ValueError("Mixed-precision features diverged from the float32 encoder")
            features[i:i+len(block)] = F.normalize(cls.float(), dim=1).cpu().half()
            if i % 2048 == 0 or i + len(block) == len(rows):
                print(f"{domain}/{split} {i + len(block)}/{len(rows)}", flush=True)
    if not torch.isfinite(features).all():
        raise ValueError(f"Invalid features: {domain}/{split}")
    save_file({"cls": features}, str(out / f"{domain}-{split}.safetensors"))
    return features.to(device, dtype=torch.float32), torch.tensor([r.label for r in rows], device=device)


def train(out, device):
    start = perf_counter()
    reference = study.read(RELEASE / "unified_protocol.json")
    for path, sha in ((ENCODER_DIR / "config.json", CONFIG_SHA256),
                      (ENCODER_DIR / "model.safetensors", ENCODER_SHA256),
                      (LABELS, reference["class_ids_sha256"]),
                      (Path(study.__file__), reference["training_script_sha256"])):
        if study.file_sha256(path) != sha:
            raise ValueError(f"Unexpected training asset: {path}")
    labels = study.read(LABELS)
    train_val = verified_groups(TRAIN, labels, reference)
    out.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(LABELS, out / LABELS.name)
    protocol = {k: reference[k] for k in ("architecture", "counts", "seed", "epochs", "course_weights",
                "optimizer", "selection", "class_ids_sha256", "encoder_sha256", "training_script_sha256")}
    protocol.update(device=str(device), torch=str(torch.__version__), encoder_dtype="torch.float32",
                    mps_autocast=device.type == "mps",
                    train_val_sha256=TRAIN_SHA, test_sha256=TEST_SHA,
                    preprocessing_sha256=study.file_sha256(ROOT / "foodcal/context_mass.py"),
                    local_script_sha256=study.file_sha256(Path(__file__)))
    study.write_json(out / "protocol.json", protocol)
    encoder = AutoModel.from_pretrained(ENCODER_DIR, local_files_only=True, use_safetensors=True)
    encoder.to(device).eval().requires_grad_(False)
    def load_split(groups, split):
        return {d: encode(groups[d, split], d, split, encoder, out) for d in IMAGES}

    train_data = load_split(train_val, "train")
    validation = load_split(train_val, "val")
    print("Fitting two 60-epoch heads", flush=True)
    head, selected = study.train_head(train_data, validation, out)
    print("Locked validation selection", selected, flush=True)
    if selected["head_sha256"] != study.file_sha256(out / "head.safetensors"):
        raise ValueError("Changed selected head")
    previous = {row.sha256 for rows in train_val.values() for row in rows}
    test = verified_groups(TEST, labels, reference, previous)
    result = {d: study.rank(head, data)[0] for d, data in load_split(test, "test").items()}
    study.write_json(out / "test_metrics.json", result)
    print("Locked test results", result, "seconds", perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.output.resolve(), resolve_device(args.device))
