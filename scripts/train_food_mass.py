"""Fit a measured whole-plate mass head, select on validation, never read test images.

Frozen ImageNet features are cached once. Regression-head choices and stopping
are fixed before fitting. Test evaluation belongs to a separate command after
the validation-selected checkpoint has been saved.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from foodcal.mass import ARCHITECTURE, PREPROCESSING, MassNetwork, mass_transform
from foodcal.model import resolve_device
from foodcal.runtime import file_sha256


def metrics(predicted, truth):
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return {"count": len(error), "mae_grams": float(np.abs(error).mean()),
            "rmse_grams": float(np.sqrt(np.square(error).mean())),
            "mape_percent": float((np.abs(error) / truth).mean() * 100)}


class SourceImages(Dataset):
    def __init__(self, rows):
        self.rows, self.transform = rows, mass_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = ROOT / row["image_path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError("Source image changed: " + row["dish_id"])
        with Image.open(path) as image:
            return self.transform(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/nutrition5k_mass_v1/manifest.csv")
    parser.add_argument("--pretrained", default="models/pretrained/mobilenet_v3_small-047dcff4.pth")
    parser.add_argument("--output", default="runs/food_mass_v1")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new output under runs; previous evidence is preserved")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    device = resolve_device(args.device)
    torch.set_num_threads(5)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    rows = list(csv.DictReader(manifest_bytes.decode().splitlines()))
    # Do not load, hash, extract, or score official test images here.
    selected = [row for row in rows if row["split"] in ("train", "val")]
    if not selected or any(row["official_split"] != "train" for row in selected):
        raise ValueError("Training/validation must derive only from official training IDs")
    groups, hashes = {}, {}
    for row in rows:
        for table, key in ((groups, row["group_id"]), (hashes, row["sha256"])):
            if key in table and table[key] != row["split"]:
                raise ValueError("Source group or image crosses splits")
            table[key] = row["split"]
    if set(row["split"] for row in selected) != {"train", "val"}:
        raise ValueError("Both train and validation are required")
    choices = [{"hidden": hidden, "weight_decay": decay} for hidden in (0, 64, 128) for decay in (.001, .01)]
    output.mkdir(parents=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
                "target_scope": "meal_total", "target": "measured_total_mass_grams",
                "manifest_sha256": manifest_sha, "pretrained_sha256": file_sha256(args.pretrained),
                "preprocessing": PREPROCESSING, "architecture": ARCHITECTURE,
                "choices": choices, "max_epochs": args.epochs, "patience": 15,
                "learning_rate": .002, "batch_size": args.batch_size,
                "loss": "SmoothL1_on_train_standardized_log_grams",
                "selection": "minimum_validation_MAE_grams; test images not opened",
                "counts": dict(Counter(row["split"] for row in selected)),
                "source_sha256": {name: file_sha256(ROOT / name) for name in ("foodcal/mass.py", "scripts/train_food_mass.py")}}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    network = MassNetwork(pretrained_weights=args.pretrained).to(device).eval()
    features = []
    start = time.monotonic()
    loader = DataLoader(SourceImages(selected), batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for index, images in enumerate(loader):
            features.append(network.extract(images.to(device)).cpu())
            if index % 10 == 0:
                print(json.dumps({"stage": "extract", "images": min((index + 1) * args.batch_size, len(selected)), "total": len(selected)}), flush=True)
    # Clone outside inference_mode so features can be used in autograd head fitting.
    x = torch.cat(features).clone()
    y = torch.tensor([float(row["total_mass_grams"]) for row in selected])
    train = torch.tensor([row["split"] == "train" for row in selected])
    val = ~train
    network.feature_mean.copy_(x[train].mean(0).to(device))
    network.feature_scale.copy_(x[train].std(0).clamp_min(.01).to(device))
    logs = y.log()
    network.target_mean.copy_(logs[train].mean().to(device))
    network.target_scale.copy_(logs[train].std().clamp_min(.01).to(device))
    cache = {"features": x, "grams": y, "dish_ids": [row["dish_id"] for row in selected],
             "splits": [row["split"] for row in selected], "manifest_sha256": manifest_sha,
             "protocol_sha256": file_sha256(output / "protocol.json")}
    torch.save(cache, output / "features.pt")
    standardized_x = ((x.to(device) - network.feature_mean) / network.feature_scale)
    standardized_y = (logs.to(device) - network.target_mean) / network.target_scale
    train_indices = torch.where(train)[0]
    val_indices = torch.where(val)[0].to(device)
    baseline = float(y[train].median())
    baseline_metrics = metrics(np.full(int(val.sum()), baseline), y[val].numpy())
    best, history = None, []
    for number, choice in enumerate(choices):
        torch.manual_seed(42)
        hidden = choice["hidden"]
        head = (nn.Linear(576, 1) if hidden == 0 else
                nn.Sequential(nn.Linear(576, hidden), nn.ReLU(), nn.Linear(hidden, 1))).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=choice["weight_decay"])
        choice_best, bad = float("inf"), 0
        generator = torch.Generator().manual_seed(42)
        for epoch in range(1, args.epochs + 1):
            head.train()
            permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
            for offset in range(0, len(permutation), args.batch_size):
                indices = permutation[offset:offset + args.batch_size].to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = head(standardized_x[indices]).squeeze(-1)
                loss = nn.functional.smooth_l1_loss(prediction, standardized_y[indices])
                loss.backward(); optimizer.step()
            head.eval()
            with torch.no_grad():
                estimates = torch.exp((head(standardized_x[val_indices]).squeeze(-1) * network.target_scale + network.target_mean).clamp(math_log_one(), math_log_max())).cpu().numpy()
            result = metrics(estimates, y[val].numpy())
            row = {"choice": number, **choice, "epoch": epoch, **result}
            history.append(row)
            if result["mae_grams"] < choice_best:
                choice_best, bad = result["mae_grams"], 0
                if best is None or choice_best < best["validation"]["mae_grams"]:
                    network.head = head
                    best = {"format": "foodcal-mass-regressor", "version": 1, "trained": True,
                            "architecture": ARCHITECTURE, "hidden": hidden,
                            "target_scope": "meal_total", "target_transform": "standardized_log_grams",
                            "preprocessing": PREPROCESSING, "manifest_sha256": manifest_sha,
                            "validation": result, "training": {"seed": 42, "epoch": epoch,
                                "choice": choice, "train_count": int(train.sum()), "validation_count": int(val.sum()),
                                "features": "frozen_ImageNet_initialization", "test_used_for_selection": False},
                            "state_dict": {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}}
                    torch.save(best, output / "best.pt")
                    (output / "selection.json").write_text(json.dumps({key: value for key, value in best.items() if key != "state_dict"}, indent=2) + "\n")
                    np.savez(output / "validation_predictions.npz", predicted=estimates, truth=y[val].numpy(),
                             dish_ids=np.array([row["dish_id"] for row in selected if row["split"] == "val"]))
            else:
                bad += 1
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"stage": "fit", **row, "best_mae": best["validation"]["mae_grams"]}), flush=True)
            if bad >= 15:
                break
        print(json.dumps({"stage": "choice_finished", "choice": number, "best_validation_mae": choice_best}), flush=True)
    if file_sha256(args.manifest) != manifest_sha:
        raise ValueError("Manifest changed during training")
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    report = {"validation": best["validation"], "constant_train_median_baseline": baseline_metrics,
              "train_median_grams": baseline, "checkpoint_sha256": file_sha256(output / "best.pt"),
              "protocol_sha256": file_sha256(output / "protocol.json"),
              "elapsed_seconds": time.monotonic() - start, "test_evaluated": False}
    (output / "training_complete.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def math_log_one():
    return 0.


def math_log_max():
    return 8.517193191416238  # ln(5000), the declared deployment mass cap.


if __name__ == "__main__":
    main()
