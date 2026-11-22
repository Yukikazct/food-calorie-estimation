"""Train six fixed given-ROI/class regressors; keep final test images unopened."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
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

from foodcal.portion_mass import (ARCHITECTURE, TARGET_SCOPE, PREPROCESSING,
    PortionMassNetwork, crop_portion, portion_transform, regression_head)
from foodcal.model import resolve_device
from foodcal.runtime import file_sha256


def read_manifest(path):
    raw = Path(path).read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    if not rows or len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError("Missing or duplicate food ROI IDs")
    classes = sorted({row["class_name"] for row in rows if row["split"] == "train"})
    groups, hashes, images = {}, {}, {}
    for row in rows:
        if row["split"] not in ("train", "val", "test") or row["view"] != "T":
            raise ValueError("Only fixed top-view train/val/test ROIs are supported")
        if row["class_name"] not in classes:
            raise ValueError("Every evaluation class must already exist in train")
        for table, key in ((groups, row["physical_group_id"]),
                           (hashes, row["image_sha256"]), (images, row["image_file"])):
            if not key or key in table and table[key] != row["split"]:
                raise ValueError("Physical group/source image crosses data splits")
            table[key] = row["split"]
        grams = float(row["measured_grams"])
        if not np.isfinite(grams) or not 0 < grams <= 5000:
            raise ValueError("Invalid real measured target")
        bbox = tuple(int(row["bbox_" + field]) for field in ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= bbox[0] < bbox[2] <= int(row["width"])
                and 0 <= bbox[1] < bbox[3] <= int(row["height"])):
            raise ValueError("Invalid zero-based half-open food ROI")
        row["bbox"] = bbox
    if {row["split"] for row in rows} != {"train", "val", "test"}:
        raise ValueError("All three frozen splits are required")
    return rows, classes, hashlib.sha256(raw).hexdigest()


def metrics(predicted, truth, rows):
    predicted, truth = np.asarray(predicted, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    absolute = np.abs(predicted - truth)
    by_class, by_group = {}, {}
    for index, row in enumerate(rows):
        by_class.setdefault(row["class_name"], []).append(float(absolute[index]))
        by_group.setdefault(row["physical_group_id"], []).append(float(absolute[index]))
    return {"count": len(truth), "mae_grams": float(absolute.mean()),
            "rmse_grams": float(np.sqrt(np.square(absolute).mean())),
            "mape_percent": float((absolute / truth).mean() * 100),
            "group_macro_mae_grams": float(np.mean([np.mean(values) for values in by_group.values()])),
            "per_class": {name: {"count": len(values), "mae_grams": float(np.mean(values))}
                          for name, values in sorted(by_class.items())}}


def train_medians(rows, classes, minimum_count=3):
    train = [row for row in rows if row["split"] == "train"]
    global_median = float(np.median([float(row["measured_grams"]) for row in train]))
    per_class, fallback = {}, []
    for name in classes:
        values = [float(row["measured_grams"]) for row in train if row["class_name"] == name]
        per_class[name] = float(np.median(values)) if len(values) >= minimum_count else global_median
        if len(values) < minimum_count:
            fallback.append(name)
    return {"minimum_class_training_rois": minimum_count, "global_train_median_grams": global_median,
            "class_median_grams": per_class, "fallback_classes": fallback}


class CroppedFood(Dataset):
    def __init__(self, rows):
        self.rows, self.transform = rows, portion_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (ROOT / row["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError("Food image changed: " + row["instance_id"])
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != (int(row["width"]), int(row["height"])):
                raise ValueError("Source pixel size differs from annotated ROI")
            return self.transform(crop_portion(image, row["bbox"]))


def extract(network, rows, device, batch_size):
    features = []
    loader = DataLoader(CroppedFood(rows), batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for index, crops in enumerate(loader):
            features.append(network.extract(crops.to(device)).cpu())
            if index % 5 == 0:
                print(json.dumps({"stage": "extract_food_crop", "rois": min((index + 1) * batch_size, len(rows)),
                                  "total": len(rows)}), flush=True)
    return torch.cat(features).clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/ecustfd_portion_mass_v1/manifest.csv")
    parser.add_argument("--pretrained", default="models/pretrained/mobilenet_v3_small-047dcff4.pth")
    parser.add_argument("--output", default="runs/portion_mass_v1")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new output under runs; existing evidence is preserved")
    rows, classes, manifest_sha = read_manifest(args.manifest)
    data_protocol = Path(args.manifest).parent / "protocol.json"
    if json.loads(data_protocol.read_text())["manifest_sha256"] != manifest_sha:
        raise ValueError("Frozen ECUSTFD prepared manifest changed")
    selected = [row for row in rows if row["split"] in ("train", "val")]
    val_rows = [row for row in selected if row["split"] == "val"]
    medians = train_medians(rows, classes)
    baseline = metrics([medians["class_median_grams"][row["class_name"]] for row in val_rows],
                       [float(row["measured_grams"]) for row in val_rows], val_rows)
    choices = [{"hidden": hidden, "weight_decay": decay} for hidden in (0, 64, 128) for decay in (.001, .01)]
    tracked = {"manifest": Path(args.manifest), "prepared_protocol": data_protocol,
               "pretrained": Path(args.pretrained), "implementation": ROOT / "foodcal/portion_mass.py",
               "trainer": Path(__file__)}
    hashes = {key: file_sha256(path) for key, path in tracked.items()}
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
        "target_scope": TARGET_SCOPE, "usage_status": "research_only_not_deployed",
        "manifest_sha256": manifest_sha, "assets": hashes, "class_names": classes,
        "architecture": ARCHITECTURE, "preprocessing": PREPROCESSING,
        "inputs": "576 frozen ImageNet food-crop features plus supplied 19-way class one-hot",
        "excluded_inputs": ["numeric_bbox_area", "numeric_bbox_dimensions", "coin", "full_image", "volume", "measured_grams_as_input"],
        "target": "original_measured_grams", "normalization": "train_ROIs_only_feature_mean_std_and_log_mass_mean_std",
        "baseline": medians, "baseline_definition": "per-class training-ROI statistical median; fewer than 3 training ROIs uses global training median",
        "choices": choices, "max_epochs": 100, "patience": 15, "learning_rate": .002,
        "head_training_device": "cpu", "feature_device": args.device, "batch_size": 64,
        "optimizer": "AdamW", "loss": "SmoothL1_on_train_standardized_log_measured_grams",
        "prediction_bounds_grams": [1, 5000], "selection": "minimum_validation_ROI_mean_absolute_error_grams; earliest strict improvement",
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "physical_group_counts": {split: len({row["physical_group_id"] for row in rows if row["split"] == split}) for split in ("train", "val", "test")},
        "missing_validation_classes": sorted(set(classes) - {row["class_name"] for row in val_rows}),
        "test_policy": "No test RGB extraction or test scoring until selected checkpoint is frozen; never choose model, hyperparameters, threshold or deployment from test",
        "deployment": "No web changes and no deployment, even if validation/test improve baseline",
        "limitations": ["known class and reviewed ROI required", "few conservative physical groups", "grape has no validation coverage", "19 fruits/snacks do not validate 114 Chinese cooked dishes", "crop resizing removes absolute scale; camera distance and geometry are unresolved"]}
    output.mkdir(parents=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.set_num_threads(4)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    start = time.monotonic()
    network = PortionMassNetwork(classes, pretrained_weights=args.pretrained).to(resolve_device(args.device)).eval()
    x = extract(network, selected, resolve_device(args.device), 64)
    network.cpu()
    class_indices = torch.tensor([classes.index(row["class_name"]) for row in selected], dtype=torch.int64)
    y = torch.tensor([float(row["measured_grams"]) for row in selected], dtype=torch.float32)
    train = torch.tensor([row["split"] == "train" for row in selected])
    val = ~train
    network.feature_mean.copy_(x[train].mean(0))
    network.feature_scale.copy_(x[train].std(0).clamp_min(.01))
    logs = y.log()
    network.target_mean.copy_(logs[train].mean())
    network.target_scale.copy_(logs[train].std().clamp_min(.01))
    cache = {"features": x, "class_indices": class_indices, "grams": y,
             "instance_ids": [row["instance_id"] for row in selected],
             "splits": [row["split"] for row in selected], "manifest_sha256": manifest_sha,
             "protocol_sha256": file_sha256(output / "protocol.json")}
    torch.save(cache, output / "features.pt")
    inputs = network.head_inputs(x, class_indices).detach()
    targets = (logs - network.target_mean) / network.target_scale
    train_indices, val_indices = torch.where(train)[0], torch.where(val)[0]
    history, best = [], None
    for number, choice in enumerate(choices):
        torch.manual_seed(42)
        head = regression_head(inputs.shape[1], choice["hidden"])
        optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=choice["weight_decay"])
        generator = torch.Generator().manual_seed(42)
        choice_best, bad = float("inf"), 0
        for epoch in range(1, 101):
            head.train()
            permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
            for offset in range(0, len(permutation), 64):
                indices = permutation[offset:offset + 64]
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.smooth_l1_loss(head(inputs[indices]).squeeze(-1), targets[indices])
                loss.backward(); optimizer.step()
            head.eval()
            with torch.no_grad():
                estimate = torch.exp((head(inputs[val_indices]).squeeze(-1) * network.target_scale + network.target_mean).clamp(0., np.log(5000.))).numpy()
            score = metrics(estimate, y[val].numpy(), val_rows)
            history.append({"choice": number, **choice, "epoch": epoch, "mae_grams": score["mae_grams"]})
            if score["mae_grams"] < choice_best:
                choice_best, bad = score["mae_grams"], 0
                if best is None or choice_best < best["validation"]["mae_grams"]:
                    network.head = head
                    best = {"format": "foodcal-portion-mass-research", "version": 1, "trained": True,
                        "architecture": ARCHITECTURE, "target_scope": TARGET_SCOPE,
                        "usage_status": "research_only_not_deployed", "class_names": classes, "hidden": choice["hidden"],
                        "preprocessing": PREPROCESSING, "target_transform": "train_standardized_log_measured_grams",
                        "manifest_sha256": manifest_sha, "pretrained_sha256": hashes["pretrained"],
                        "protocol_sha256": file_sha256(output / "protocol.json"), "features_sha256": file_sha256(output / "features.pt"),
                        "validation": score, "validation_class_median_baseline": baseline, "baseline": medians,
                        "missing_validation_classes": protocol["missing_validation_classes"],
                        "training": {"seed": 42, "epoch": epoch, "choice": choice,
                            "train_count": int(train.sum()), "validation_count": int(val.sum()),
                            "test_used_for_selection": False, "supervision": "real_original_measured_food_portion_grams"},
                        "state_dict": {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}}
                    torch.save(best, output / "best.pt")
                    (output / "selection.json").write_text(json.dumps({key: value for key, value in best.items() if key != "state_dict"}, indent=2) + "\n")
                    np.savez(output / "validation_predictions.npz", instance_ids=np.array([row["instance_id"] for row in val_rows]),
                        class_names=np.array([row["class_name"] for row in val_rows]), predicted=estimate,
                        truth=y[val].numpy(), baseline=np.array([medians["class_median_grams"][row["class_name"]] for row in val_rows]))
            else:
                bad += 1
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"stage": "fit_portion_head", "choice": number, "epoch": epoch,
                                  "mae_grams": score["mae_grams"], "best_mae": best["validation"]["mae_grams"]}), flush=True)
            if bad >= 15:
                break
        print(json.dumps({"stage": "choice_finished", "choice": number, "best_validation_mae": choice_best}), flush=True)
    for key, path in tracked.items():
        if file_sha256(path) != hashes[key]:
            raise ValueError("Frozen asset changed during training: " + key)
    for path, expected in {(row["image_path"], row["image_sha256"]) for row in selected}:
        if file_sha256(ROOT / path) != expected:
            raise ValueError("Training/validation RGB changed after feature extraction")
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    complete = {"complete": True, "validation": best["validation"], "class_median_baseline": baseline,
                "validation_beats_baseline": best["validation"]["mae_grams"] < baseline["mae_grams"],
                "checkpoint_sha256": file_sha256(output / "best.pt"), "selection_sha256": file_sha256(output / "selection.json"),
                "protocol_sha256": file_sha256(output / "protocol.json"), "features_sha256": file_sha256(output / "features.pt"),
                "elapsed_seconds": time.monotonic() - start, "test_evaluated": False, "deployed": False}
    (output / "training_complete.json").write_text(json.dumps(complete, indent=2) + "\n")
    print(json.dumps(complete), flush=True)


if __name__ == "__main__":
    main()
