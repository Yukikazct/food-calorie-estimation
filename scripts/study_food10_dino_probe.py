"""Fit a frozen DINOv2 Base probe on the course split and lock selection before test."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel

from foodcal.metrics import classification_metrics
from foodcal.dino_classifier import pooled_features
from foodcal.model import NORMALIZATION, resolve_device
from foodcal.training import FoodDataset, ROOT, _sha, _write_json, read_manifest
from foodcal.vireo_classifier import CONFIG_SHA256, ENCODER_SHA256 as ENCODER_SHA


ENCODER = ROOT / "models/dinov2-base"
INCUMBENT = ROOT / "runs/food10_windows_recovery_20261129"
MANIFEST = ROOT / "data/processed/food101_10_clean_v2/manifest.csv"
CONFIG = ROOT / "configs/clean_v2.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_encoder(device):
    if _sha(ENCODER / "model.safetensors") != ENCODER_SHA or _sha(ENCODER / "config.json") != CONFIG_SHA256:
        raise ValueError("Unexpected DINOv2 Base weights or config")
    return AutoModel.from_pretrained(ENCODER, local_files_only=True, use_safetensors=True).to(device).eval().requires_grad_(False)


@torch.no_grad()
def features(rows, encoder, device):
    inputs, targets = [], []
    for batch, labels in DataLoader(FoodDataset(rows), batch_size=16):
        inputs.append(pooled_features(encoder, batch.to(device)).cpu())
        targets.append(labels)
        if len(inputs) % 80 == 0:
            print(f"Encoded {16*len(inputs)}/{len(rows)}", flush=True)
    return torch.cat(inputs).to(device), torch.cat(targets).to(device)


def fit(features, labels, classes):
    mean = features.mean(0)
    scale = features.std(0).clamp_min(1e-5)
    x = (features - mean) / scale
    head = nn.Linear(x.shape[1], len(classes)).to(x.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.03)
    for _ in range(25):
        for index in torch.randperm(len(x), device=x.device).split(256):
            loss = nn.functional.cross_entropy(head(x[index]), labels[index], label_smoothing=.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return {"mean": mean, "scale": scale, "weight": head.weight.detach(), "bias": head.bias.detach()}


def predict_head(x, weights):
    standardized = (x - weights["mean"]) / weights["scale"]
    return nn.functional.linear(standardized, weights["weight"], weights["bias"]).softmax(-1)


def score(rows, labels, scores, classes, out, split):
    predicted = scores.argmax(1)
    metrics = classification_metrics(labels.cpu().numpy(), predicted.cpu().numpy(), classes)
    top3 = scores.topk(3).indices
    metrics["top3_accuracy"] = (labels[:, None] == top3).any(1).float().mean().item()
    _write_json(out / f"{split}_metrics.json", metrics)
    with (out / f"{split}_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "class_name", "sha256", "top1", "top2", "top3"))
        for row, top in zip(rows, top3.cpu().tolist(), strict=True):
            writer.writerow((row["sample_id"], row["class_name"], row["sha256"], *(classes[i] for i in top)))
    return metrics


def export_checkpoint(run, destination):
    """Package all frozen encoder and fitted head weights for the normal web app."""
    lock, protocol, config = read(run / "selection.json"), read(run / "protocol.json"), read(CONFIG)
    if (lock["selected"] != "dino_base" or _sha(run / "head.safetensors") != lock["head_sha256"]
            or protocol["encoder_sha256"] != ENCODER_SHA or protocol["classes"] != config["classes"]):
        raise ValueError("Cannot export an unselected or changed probe")
    weights = load_file(str(run / "head.safetensors"))
    encoder = load_encoder("cpu")
    state = {f"encoder.{k}": v for k, v in encoder.state_dict().items()}
    state.update({"head.weight": weights["weight"], "head.bias": weights["bias"],
                  "mean": weights["mean"], "scale": weights["scale"]})
    payload = {"format": "foodcal-classifier", "version": 1, "trained": True,
               "architecture": "dinov2_base_linear", "state_dict": state, "input_size": 224,
               "class_names": config["classes"], "class_names_zh": config["class_names_zh"],
               "normalization": NORMALIZATION, "selection_sha256": _sha(run / "selection.json")}
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu", "auto"), default="cuda")
    parser.add_argument("--incumbent", type=Path, default=INCUMBENT,
                        help="Validation run directory with MobileNet summary.json and checkpoint.pt")
    parser.add_argument("--export-checkpoint", type=Path, help="Package an existing selected run at --output")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.export_checkpoint:
        export_checkpoint(out, args.export_checkpoint)
        return
    classes = read(CONFIG)["classes"]
    incumbent = args.incumbent.resolve()
    baseline = read(incumbent / "summary.json")
    manifest_sha = _sha(MANIFEST)
    checkpoint_sha = _sha(incumbent / "checkpoint.pt")
    checkpoint = torch.load(incumbent / "checkpoint.pt", map_location="cpu", weights_only=True)
    if (any(record.get("manifest_sha256") != manifest_sha or record.get("class_names") != classes
            or record.get("test_evaluated") for record in (baseline, checkpoint))
            or checkpoint.get("architecture") != "mobilenet_v3_small"
            or checkpoint.get("validation_macro_f1") != baseline["macro_f1"]):
        raise ValueError("Incumbent belongs to a different split or checkpoint")
    device = resolve_device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new or empty experiment directory")
    torch.manual_seed(42)
    torch.set_num_threads(3)
    _write_json(out / "protocol.json", {
        "seed": 42, "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
        "manifest_sha256": manifest_sha, "incumbent": str(args.incumbent),
        "encoder_sha256": ENCODER_SHA, "incumbent_sha256": checkpoint_sha,
        "classes": classes, "preprocess": "original FoodDataset RGB, 256 resize, 224 center crop",
        "features": "frozen DINOv2-base CLS and mean patch tokens, standardized using train only",
        "head": "linear, AdamW lr .001, decay .03, 25 epochs, batch 256, label smoothing .05",
        "selection": "single candidate must improve both validation accuracy and macro-F1 over recorded MobileNet",
        "test": "evaluate locked candidate once on historical official test only if selected; ten external photos are separate",
    })
    start = perf_counter()
    encoder = load_encoder(device)
    rows = read_manifest(MANIFEST, classes, verify_splits=("train", "val"))
    train_rows = [r for r in rows if r["split"] == "train"]
    print(f"Extracting {len(train_rows)} train images", flush=True)
    train, targets = features(train_rows, encoder, device)
    weights = fit(train, targets, classes)
    path = out / "head.safetensors"
    save_file({k: v.contiguous().cpu() for k, v in weights.items()}, str(path))
    weights = {key: value.to(device) for key, value in load_file(str(path)).items()}
    val_rows = [r for r in rows if r["split"] == "val"]
    val, labels = features(val_rows, encoder, device)
    metrics = score(val_rows, labels, predict_head(val, weights), classes, out, "val")
    selected = all(metrics[k] > baseline[k] for k in ("accuracy", "macro_f1"))
    _write_json(out / "selection.json", {
        "selected": "dino_base" if selected else "mobilenet", "head_sha256": _sha(path),
        "train_count": len(train_rows), "validation_count": len(val_rows),
        "validation_accuracy_f1": [metrics["accuracy"], metrics["macro_f1"]],
        "incumbent_validation_accuracy_f1": [baseline["accuracy"], baseline["macro_f1"]],
        "trainable_parameters": weights["weight"].numel() + weights["bias"].numel(),
        "frozen_parameters": sum(p.numel() for p in encoder.parameters()),
    })
    print(read(out / "selection.json"), flush=True)
    if selected:
        test_rows = [r for r in read_manifest(MANIFEST, classes, verify_splits=("test",)) if r["split"] == "test"]
        test, labels = features(test_rows, encoder, device)
        metrics = score(test_rows, labels, predict_head(test, weights), classes, out, "test")
        print("Official test:", metrics["sample_count"], metrics["accuracy"], metrics["macro_f1"], flush=True)
    _write_json(out / "timing.json", {"elapsed_seconds": perf_counter()-start})


if __name__ == "__main__":
    main()
