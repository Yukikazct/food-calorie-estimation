"""Train and evaluate a 10-class multi-label model on synthetic mixed plates.

Only the train split composes training plates.  Validation chooses the
checkpoint and fits thresholds.  The official test split is opened once, after
those choices are written, for the final synthetic-plate and single-dish
checks.  These numbers are not real canteen overlap accuracy.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodcal.data import load_config
from foodcal.model import build_model, image_transform, load_classifier, resolve_device
from foodcal.plates import (PLATE_FORMAT, PLATE_VERSION, RenderedPlateDataset, component_metrics,
                            fit_class_thresholds, fit_global_threshold, json_dump, load_checkpoint,
                            predict_parts, read_specs, save_checkpoint, single_label_metrics,
                            validate_specs)
from foodcal.training import FoodDataset, configure_trainable, read_manifest, set_training_mode


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(dataset, batch_size, *, shuffle, num_workers, seed):
    generator = torch.Generator().manual_seed(seed)
    kwargs = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers,
              "generator": generator, "drop_last": False, "pin_memory": False}
    if num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def _predict(model, loader, device, *, tta=True):
    model.eval()
    probabilities, targets = [], []
    with torch.inference_mode():
        for images, target in loader:
            images = images.to(device)
            values = torch.sigmoid(model(images))
            if tta:
                values = torch.maximum(values, torch.sigmoid(model(torch.flip(images, dims=[3]))))
            probabilities.append(values.cpu().numpy())
            targets.append(target.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(targets)


def _predict_softmax(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    with torch.inference_mode():
        for images, target in loader:
            probabilities.append(model(images.to(device)).softmax(dim=1).cpu().numpy())
            targets.append(target.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(targets)


def _write_plate_predictions(path, specs, probabilities, thresholds, class_names):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        fields = ["plate_id", "truth", "prediction", "exact"] + ["p_" + name for name in class_names]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spec, row in zip(specs, probabilities):
            predicted = predict_parts(row, class_thresholds=thresholds)
            truth = set(spec["labels"])
            writer.writerow({"plate_id": spec["plate_id"],
                             "truth": ";".join(class_names[index] for index in sorted(truth)),
                             "prediction": ";".join(class_names[index] for index in predicted),
                             "exact": int(set(predicted) == truth),
                             **{"p_" + name: float(value) for name, value in zip(class_names, row)}})


def _plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[1].plot(epochs, [row["val_component_f1"] for row in history], label="val component F1")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
        axis.legend()
    axes[0].set_ylabel("BCE loss")
    axes[1].set_ylabel("Component F1 @ 0.5")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _stratified_metrics(truth, probabilities, threshold, class_names):
    result = {}
    for count in sorted({len(labels) for labels in truth}):
        indices = np.asarray([index for index, labels in enumerate(truth) if len(labels) == count])
        if len(indices):
            result[str(count)] = component_metrics([truth[index] for index in indices],
                                                   probabilities[indices], threshold,
                                                   class_names=class_names)
    return result


def _plot_examples(specs, probabilities, thresholds, image_dir, class_names, path, count=12):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    columns = 4
    chosen = specs[:count]
    rows = (len(chosen) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(11, 3.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, spec, row in zip(axes, chosen, probabilities[:count]):
        with Image.open(Path(image_dir) / spec["split"] / (spec["plate_id"] + ".jpg")) as image:
            axis.imshow(image)
        truth = " + ".join(class_names[index] for index in sorted(spec["labels"]))
        pred = " + ".join(class_names[index] for index in predict_parts(row, class_thresholds=thresholds))
        axis.set_title("true: " + truth + "\npred: " + (pred or "(none)"), fontsize=8)
        axis.axis("off")
    for axis in axes[len(chosen):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train(args):
    config = load_config(args.config)
    classes = list(config["classes"])
    benchmark = Path(args.benchmark)
    output = Path(args.output)
    if not (benchmark / "protocol.json").is_file():
        raise SystemExit("benchmark protocol is missing; run scripts/build_plate_benchmark.py first")
    protocol = json.loads((benchmark / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("manifest_sha256") != _sha(config["data"]["manifest"]):
        raise SystemExit("benchmark and current manifest disagree")
    if protocol.get("classes") != classes:
        raise SystemExit("benchmark classes disagree with the configured classes")
    rows = read_manifest(config["data"]["manifest"], classes, verify_splits=("train", "val"))
    rows_by_id = {row["sample_id"]: row for row in rows}
    specs = {split: read_specs(benchmark / "specs" / (split + ".csv")) for split in ("train", "val", "test")}
    for split, values in specs.items():
        validate_specs(values, rows, classes)
    output.mkdir(parents=True, exist_ok=False)
    try:
        device = resolve_device(args.device)
        _seed_everything(args.seed)
        init = Path(args.init)
        if not init.is_file():
            raise FileNotFoundError("Single-dish initialization checkpoint is missing: " + str(init))
        model, init_metadata = load_classifier(init, "cpu")
        if init_metadata["class_names"] != classes:
            raise ValueError("Initialization checkpoint classes disagree with the task")
        model.to(device)
        configure_trainable(model, "last_block")
        optimizer = torch.optim.AdamW([
            {"params": list(model.classifier.parameters()), "lr": args.lr},
            {"params": list(model.features[-1].parameters()), "lr": args.backbone_lr},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        criterion = nn.BCEWithLogitsLoss()
        train_dataset = RenderedPlateDataset(specs["train"], benchmark / "images", len(classes),
                                             input_size=224, augment=True)
        val_dataset = RenderedPlateDataset(specs["val"], benchmark / "images", len(classes),
                                           input_size=224, augment=False)
        train_loader = _loader(train_dataset, args.batch_size, shuffle=True,
                               num_workers=args.num_workers, seed=args.seed)
        val_loader = _loader(val_dataset, args.batch_size, shuffle=False,
                             num_workers=args.num_workers, seed=args.seed + 1)
        run_protocol = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Synthetic mixed plates; not real canteen overlap accuracy",
            "benchmark": str(benchmark), "benchmark_protocol_sha256": _sha(benchmark / "protocol.json"),
            "benchmark_manifest_sha256": protocol["manifest_sha256"],
            "config": config, "classes": classes, "seed": args.seed,
            "device": str(device), "init_checkpoint": str(init), "init_sha256": _sha(init),
            "init_validation_macro_f1": init_metadata.get("validation_macro_f1"),
            "training": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                         "backbone_lr": args.backbone_lr, "weight_decay": args.weight_decay,
                         "patience": args.patience, "num_workers": args.num_workers},
            "selection": "Earliest maximum validation component F1 at a fixed 0.5 threshold; test never used",
            "thresholds": "Global and per-class thresholds fitted only on validation plates after checkpoint selection",
            "augmentation": "Random horizontal flip and ColorJitter(.18,.18,.18,.02); no random crop",
            "composition": protocol["recipes"],
            "implementation_sha256": {name: _sha(ROOT / "foodcal" / name) for name in
                                      ("plates.py", "model.py", "training.py")},
            "test_evaluated": False,
        }
        json_dump(output / "protocol.json", run_protocol)
        best_score, best_epoch, best_state = -1.0, 0, None
        best_validation_loss = math.inf
        history = []
        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            set_training_mode(model, "last_block")
            total_loss, seen = 0.0, 0
            for images, target in train_loader:
                images, target = images.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, target)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(target)
                seen += len(target)
            scheduler.step()
            val_probs, val_targets = _predict(model, val_loader, device, tta=False)
            val_truth = [np.flatnonzero(row).tolist() for row in val_targets]
            val = component_metrics(val_truth, val_probs, .5, class_names=classes)
            row = {"epoch": epoch, "train_loss": total_loss / seen,
                   "val_loss": float(-np.mean(np.where(val_targets > 0, np.log(np.clip(val_probs, 1e-8, 1)),
                                                       np.log(np.clip(1 - val_probs, 1e-8, 1))))),
                   "val_component_f1": val["component_f1"], "val_exact_match": val["exact_match"]}
            history.append(row)
            with (output / "history.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(json.dumps(row), flush=True)
            if row["val_component_f1"] > best_score + 1e-12:
                best_score, best_epoch = row["val_component_f1"], epoch
                best_validation_loss = row["val_loss"]
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if epoch - best_epoch >= args.patience:
                break
        if best_state is None:
            raise RuntimeError("Training produced no checkpoint")
        model.load_state_dict(best_state)
        model.to(device)
        val_probs, val_targets = _predict(model, val_loader, device, tta=True)
        val_truth = [np.flatnonzero(row).tolist() for row in val_targets]
        global_threshold = fit_global_threshold(val_truth, val_probs)
        class_thresholds = fit_class_thresholds(val_truth, val_probs)
        val_global = component_metrics(val_truth, val_probs, global_threshold, class_names=classes)
        val_per_class = component_metrics(val_truth, val_probs, class_thresholds=class_thresholds,
                                          class_names=classes)
        json_dump(output / "val_metrics.json", {"global_threshold": global_threshold,
                                                "class_thresholds": class_thresholds,
                                                "global": val_global, "per_class": val_per_class,
                                                "scope": "Validation plates; thresholds fitted on this split, so per-class numbers are optimistic"})
        _write_plate_predictions(output / "val_predictions.csv", specs["val"], val_probs,
                                 class_thresholds, classes)
        _plot_history(history, output / "training_curves.png")
        checkpoint_metadata = {
            "seed": args.seed, "best_epoch": best_epoch, "epochs_completed": len(history),
            "validation_component_f1_at_0_5": best_score, "validation_loss": best_validation_loss,
            "global_threshold": global_threshold, "class_thresholds": class_thresholds,
            "benchmark": str(benchmark), "benchmark_manifest_sha256": protocol["manifest_sha256"],
            "init_checkpoint": str(init), "init_sha256": _sha(init),
            "training_settings": run_protocol["training"], "selection": run_protocol["selection"],
            "test_evaluated": False, "scope": run_protocol["scope"],
        }
        save_checkpoint(output / "checkpoint.pt", model, class_names=classes,
                        class_names_zh=config["class_names_zh"], input_size=224,
                        metadata=checkpoint_metadata)
        # Final evaluation starts here.  The checkpoint and thresholds are already on disk.
        test_dataset = RenderedPlateDataset(specs["test"], benchmark / "images", len(classes),
                                            input_size=224, augment=False)
        test_loader = _loader(test_dataset, args.batch_size, shuffle=False,
                              num_workers=args.num_workers, seed=args.seed + 2)
        test_probs, test_targets = _predict(model, test_loader, device, tta=True)
        test_truth = [np.flatnonzero(row).tolist() for row in test_targets]
        test_global = component_metrics(test_truth, test_probs, global_threshold, class_names=classes)
        test_per_class = component_metrics(test_truth, test_probs, class_thresholds=class_thresholds,
                                           class_names=classes)
        test_strata = _stratified_metrics(test_truth, test_probs, global_threshold, classes)
        _write_plate_predictions(output / "test_predictions.csv", specs["test"], test_probs,
                                 class_thresholds, classes)
        _plot_examples(specs["test"], test_probs, class_thresholds, benchmark / "images", classes,
                       output / "test_examples.png")
        # Same test plates against the existing single-label deployment model.
        baseline_model, baseline_metadata = load_classifier(init, device)
        baseline_probs, _ = _predict_softmax(baseline_model, test_loader, device)
        baseline = single_label_metrics(test_truth, baseline_probs)
        # Single-dish official test: does multi-label training preserve top-1?
        test_rows = [row for row in rows if row["split"] == "test"]
        single_dataset = FoodDataset(test_rows, 224, False)
        single_loader = _loader(single_dataset, args.batch_size, shuffle=False,
                                num_workers=args.num_workers, seed=args.seed + 3)
        single_probs, single_targets = _predict(model, single_loader, device, tta=False)
        multi_single_top1 = float(np.mean(single_probs.argmax(axis=1) == single_targets))
        baseline_single_probs, baseline_single_targets = _predict_softmax(baseline_model, single_loader, device)
        baseline_single_top1 = float(np.mean(baseline_single_probs.argmax(axis=1) == baseline_single_targets))
        test_metrics = {
            "scope": run_protocol["scope"], "global_threshold": global_threshold,
            "class_thresholds": class_thresholds, "global": test_global, "per_class": test_per_class,
            "strata_by_true_plate_size": test_strata,
            "single_label_baseline_on_same_plates": baseline,
            "single_dish_test_top1": {"multi_label_model": multi_single_top1,
                                      "single_label_deployment": baseline_single_top1,
                                      "baseline_metadata_validation_macro_f1": baseline_metadata.get("validation_macro_f1"),
                                      "sample_count": len(test_rows)},
            "checkpoint_sha256": _sha(output / "checkpoint.pt"),
            "test_evaluated_once": True,
        }
        json_dump(output / "test_metrics.json", test_metrics)
        run_protocol["test_evaluated"] = True
        run_protocol["test_evaluated_utc"] = datetime.now(timezone.utc).isoformat()
        json_dump(output / "protocol.json", run_protocol)
        summary = {
            "scope": run_protocol["scope"], "best_epoch": best_epoch,
            "epochs_completed": len(history), "elapsed_seconds": time.perf_counter() - started,
            "validation_component_f1_at_0_5": best_score,
            "validation_global_threshold": global_threshold,
            "validation_component_f1": val_global["component_f1"],
            "validation_exact_match": val_global["exact_match"],
            "test_component_f1": test_global["component_f1"],
            "test_exact_match": test_global["exact_match"],
            "test_component_f1_per_class_thresholds": test_per_class["component_f1"],
            "test_component_f1_by_plate_size": {name: value["component_f1"]
                                                for name, value in test_strata.items()},
            "test_single_label_top1_in_plate": baseline["top1_in_plate"],
            "test_single_label_top3_covers_all": baseline["top3_covers_all"],
            "single_dish_test_top1": multi_single_top1,
            "single_dish_baseline_top1": baseline_single_top1,
            "checkpoint": str(output / "checkpoint.pt"),
            "test_metrics": str(output / "test_metrics.json"),
            "test_evaluated": True,
            "limitations": "Synthetic plates from single-dish photographs; no real occlusion or canteen-domain ground truth",
        }
        json_dump(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    except Exception as exc:
        json_dump(output / "failure.json", {"error_type": type(exc).__name__, "error": str(exc),
                                            "scope": "Failed attempt; no completed experiment claim"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--benchmark", default="runs/plate_benchmark_v1")
    parser.add_argument("--output", default="runs/plate_multilabel_v1")
    parser.add_argument("--init", default="models/food10/best.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--backbone-lr", type=float, default=.0001)
    parser.add_argument("--weight-decay", type=float, default=.0001)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        raise SystemExit("epochs, batch size and patience must be positive")
    if args.num_workers < 0:
        raise SystemExit("num_workers cannot be negative")
    train(args)


if __name__ == "__main__":
    main()
