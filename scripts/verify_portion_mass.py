"""Independently verify the frozen ECUSTFD ROI/class regression experiment.

No preparer, trainer, evaluator or foodcal model code is imported. Metrics and
training medians are rebuilt with Decimal, and every held-out crop is inferred
again on CPU using its original RGB pixels. This does not establish accuracy on
Chinese cooked dishes or arbitrary phone photographs.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, getcontext
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[1]
getcontext().prec = 40


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def metric(predictions, truth, rows):
    predictions = [Decimal(str(float(value))) for value in predictions]
    truth = [Decimal(str(value)) for value in truth]
    absolute = [abs(predicted - target) for predicted, target in zip(predictions, truth)]
    by_class, by_group = defaultdict(list), defaultdict(list)
    for error, row in zip(absolute, rows):
        by_class[row["class_name"]].append(error)
        by_group[row["physical_group_id"]].append(error)
    group_errors = [sum(values) / len(values) for values in by_group.values()]
    return {
        "count": len(rows),
        "mae_grams": float(sum(absolute) / len(rows)),
        "rmse_grams": float((sum(value * value for value in absolute) / len(rows)).sqrt()),
        "mape_percent": float(sum(error / target for error, target in zip(absolute, truth)) / len(rows) * 100),
        "group_macro_mae_grams": float(sum(group_errors) / len(group_errors)),
        "per_class": {name: {"count": len(values), "mae_grams": float(sum(values) / len(values))}
                      for name, values in sorted(by_class.items())},
    }


def same_metrics(actual, expected):
    require(actual.keys() == expected.keys(), "Reported metric fields differ")
    for key in ("mae_grams", "rmse_grams", "mape_percent", "group_macro_mae_grams"):
        require(abs(actual[key] - expected[key]) < 1e-9, "Reported metric differs: " + key)
    require(actual["count"] == expected["count"], "Metric sample count differs")
    require(actual["per_class"].keys() == expected["per_class"].keys(), "Metric class coverage differs")
    for name, values in actual["per_class"].items():
        require(values["count"] == expected["per_class"][name]["count"], "Per-class sample count differs")
        require(abs(values["mae_grams"] - expected["per_class"][name]["mae_grams"]) < 1e-9,
                "Per-class metric differs: " + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/portion_mass_v1")
    parser.add_argument("--dataset", default="data/processed/ecustfd_portion_mass_v1")
    parser.add_argument("--output", default="runs/portion_mass_v1/independent_verification.json")
    args = parser.parse_args(argv)
    run, dataset, output = Path(args.run).resolve(), Path(args.dataset).resolve(), Path(args.output).resolve()
    require(output.is_relative_to(ROOT / "runs") and not output.exists(),
            "Choose a new output under runs; preserve existing verification evidence")
    manifest = dataset / "manifest.csv"
    rows = list(csv.DictReader(manifest.open(newline="")))
    selection = json.loads((run / "selection.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    complete = json.loads((run / "training_complete.json").read_text())
    eval_complete = json.loads((run / "evaluation/complete.json").read_text())
    eval_protocol = json.loads((run / "evaluation/protocol.json").read_text())
    report = json.loads((run / "evaluation/metrics.json").read_text())
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    cache = torch.load(run / "features.pt", map_location="cpu", weights_only=True)
    require(complete["complete"] and eval_complete["complete"], "Experiment is incomplete")
    require(complete["deployed"] is False and eval_complete["deployed"] is False
            and report["deployed"] is False, "Research experiment unexpectedly deployed")
    require(complete["test_evaluated"] is False, "Training selection used test evaluation")
    require(selection == {key: value for key, value in checkpoint.items() if key != "state_dict"},
            "Selection metadata differs from checkpoint")
    require(selection["usage_status"] == "research_only_not_deployed"
            and selection["target_scope"] == "given_food_roi_and_class"
            and selection["training"]["test_used_for_selection"] is False,
            "Research-only known-ROI/class scope changed")
    require(protocol["choices"] == [{"hidden": hidden, "weight_decay": decay}
            for hidden in (0, 64, 128) for decay in (.001, .01)], "Fixed search space changed")
    for key, name in (("checkpoint_sha256", "best.pt"), ("protocol_sha256", "protocol.json"),
                      ("features_sha256", "features.pt"), ("selection_sha256", "selection.json")):
        require(digest(run / name) == complete[key], "Frozen training asset changed: " + name)
    for key, name in (("protocol_sha256", "protocol.json"), ("metrics_sha256", "metrics.json"),
                      ("validation_predictions_sha256", "val_predictions.npz"),
                      ("test_predictions_sha256", "test_predictions.npz")):
        require(digest(run / "evaluation" / name) == eval_complete[key], "Frozen evaluation asset changed: " + name)
    require(digest(manifest) == selection["manifest_sha256"] == cache["manifest_sha256"]
            == protocol["manifest_sha256"] == eval_protocol["assets"]["manifest"],
            "Frozen data manifest changed")
    require(digest(run / "best.pt") == eval_complete["checkpoint_sha256"]
            == eval_protocol["assets"]["checkpoint"] == report["checkpoint_sha256"],
            "Evaluation used a different checkpoint")
    source_paths = {
        "manifest": manifest, "prepared_protocol": dataset / "protocol.json",
        "pretrained": ROOT / "models/pretrained/mobilenet_v3_small-047dcff4.pth",
        "implementation": ROOT / "foodcal/portion_mass.py", "trainer": ROOT / "scripts/train_portion_mass.py",
    }
    for key, path in source_paths.items():
        require(digest(path) == protocol["assets"][key], "Frozen experiment source changed: " + key)
    require(digest(ROOT / "scripts/evaluate_portion_mass.py") == eval_protocol["assets"]["evaluator"],
            "Frozen evaluation source changed")
    classes = sorted({row["class_name"] for row in rows if row["split"] == "train"})
    require(classes == selection["class_names"] == protocol["class_names"], "Known class list changed")
    require(len({row["instance_id"] for row in rows}) == len(rows), "Duplicate ROI identities")
    split_rows = {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}
    for field in ("physical_group_id", "image_sha256", "source_portion_id", "image_file"):
        members = defaultdict(set)
        for row in rows:
            members[row[field]].add(row["split"])
        require(all(len(splits) == 1 for splits in members.values()), "Cross-split source reuse: " + field)
    require(dict(Counter(row["split"] for row in rows)) == protocol["split_counts"], "Split count changed")
    selected = [row for row in rows if row["split"] != "test"]
    require(cache["instance_ids"] == [row["instance_id"] for row in selected]
            and cache["splits"] == [row["split"] for row in selected], "Test ROI entered feature cache")
    require(tuple(cache["features"].shape) == (len(selected), 576), "Unexpected cached visual feature shape")
    require(cache["protocol_sha256"] == digest(run / "protocol.json"), "Cache protocol binding changed")
    require(torch.equal(cache["class_indices"], torch.tensor([classes.index(row["class_name"]) for row in selected])),
            "Cached known class input differs from manifest")
    require(torch.equal(cache["grams"], torch.tensor([float(row["measured_grams"]) for row in selected])),
            "Cached measured targets differ from manifest")
    state = checkpoint["state_dict"]
    train = torch.tensor([row["split"] == "train" for row in selected])
    require(torch.equal(state["feature_mean"], cache["features"][train].mean(0))
            and torch.equal(state["feature_scale"], cache["features"][train].std(0).clamp_min(.01))
            and torch.equal(state["target_mean"], cache["grams"][train].log().mean())
            and torch.equal(state["target_scale"], cache["grams"][train].log().std().clamp_min(.01)),
            "Normalization was not fit exclusively on training ROIs")
    training_targets = [Decimal(row["measured_grams"]) for row in split_rows["train"]]
    global_median = median(training_targets)
    class_medians, fallback = {}, []
    for name in classes:
        values = [Decimal(row["measured_grams"]) for row in split_rows["train"] if row["class_name"] == name]
        class_medians[name] = median(values) if len(values) >= 3 else global_median
        if len(values) < 3:
            fallback.append(name)
    require(selection["baseline"] == {
        "minimum_class_training_rois": 3, "global_train_median_grams": float(global_median),
        "class_median_grams": {name: float(value) for name, value in class_medians.items()},
        "fallback_classes": fallback,
    }, "Baseline differs from independently computed training-only Decimal medians")
    history = json.loads((run / "history.json").read_text())
    best = min(history, key=lambda entry: entry["mae_grams"])
    require(best["mae_grams"] == selection["validation"]["mae_grams"]
            and best["epoch"] == selection["training"]["epoch"]
            and {"hidden": best["hidden"], "weight_decay": best["weight_decay"]} == selection["training"]["choice"],
            "Checkpoint does not match earliest minimum validation history score")
    require({entry["choice"] for entry in history} == set(range(6)), "Fixed configuration search incomplete")
    missing = sorted(set(classes) - {row["class_name"] for row in split_rows["val"]})
    require(missing == selection["missing_validation_classes"] == protocol["missing_validation_classes"],
            "Missing validation coverage was not disclosed")
    # Reconstruct only public torchvision layers, without production loader,
    # crop, feature extraction, prediction, training or evaluation helpers.
    torch.set_num_threads(4)
    backbone = mobilenet_v3_small(weights=None).eval()
    backbone.features.load_state_dict({key[len("features."):]: value for key, value in state.items()
                                      if key.startswith("features.")}, strict=True)
    hidden, inputs = selection["hidden"], 576 + len(classes)
    head = (nn.Linear(inputs, 1) if hidden == 0 else
            nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))).eval()
    head.load_state_dict({key[len("head."):]: value for key, value in state.items() if key.startswith("head.")}, strict=True)
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    metrics, rgb_checks, image_hashes = {}, {}, {}
    for split in ("val", "test"):
        held = split_rows[split]
        with np.load(run / "evaluation" / (split + "_predictions.npz"), allow_pickle=False) as saved:
            require(saved["instance_ids"].tolist() == [row["instance_id"] for row in held]
                    and saved["class_names"].tolist() == [row["class_name"] for row in held]
                    and saved["physical_group_ids"].tolist() == [row["physical_group_id"] for row in held],
                    "Saved prediction identities differ from frozen held-out ROIs")
            truth = np.array([float(row["measured_grams"]) for row in held])
            baseline = np.array([float(class_medians[row["class_name"]]) for row in held])
            require(np.array_equal(saved["truth"], truth) and np.array_equal(saved["baseline"], baseline),
                    "Saved targets or training-only baseline changed")
            score = metric(saved["predicted"], [row["measured_grams"] for row in held], held)
            baseline_score = metric(baseline, [row["measured_grams"] for row in held], held)
            same_metrics(score, report["splits"][split]["model"])
            same_metrics(baseline_score, report["splits"][split]["class_median_baseline"])
            require(report["splits"][split]["beats_baseline"] == (score["mae_grams"] < baseline_score["mae_grams"]),
                    "Reported baseline comparison differs")
            max_prediction_difference, max_feature_difference = 0., 0.
            for offset in range(0, len(held), 32):
                batch_rows, tensors = held[offset:offset + 32], []
                for row in batch_rows:
                    path = ROOT / row["image_path"]
                    raw = path.read_bytes()
                    image_hash = hashlib.sha256(raw).hexdigest()
                    require(image_hash == row["image_sha256"], "Held-out source RGB changed")
                    image_hashes[row["image_path"]] = image_hash
                    bbox = tuple(int(row["bbox_" + key]) for key in ("xmin", "ymin", "xmax", "ymax"))
                    with Image.open(io.BytesIO(raw)) as image:
                        require(image.size == (int(row["width"]), int(row["height"])), "ROI source dimensions changed")
                        require(0 <= bbox[0] < bbox[2] <= image.width
                                and 0 <= bbox[1] < bbox[3] <= image.height, "Invalid source-pixel crop")
                        crop = image.crop(bbox).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                        pixels = np.array(crop, dtype=np.uint8, copy=True)
                    tensor = torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32).div_(255.)
                    tensors.append((tensor - mean) / std)
                with torch.inference_mode():
                    features = backbone.avgpool(backbone.features(torch.stack(tensors))).flatten(1)
                    indices = torch.tensor([classes.index(row["class_name"]) for row in batch_rows])
                    standardized = (features - state["feature_mean"]) / state["feature_scale"]
                    condition = nn.functional.one_hot(indices, len(classes)).to(features.dtype)
                    log_mass = head(torch.cat((standardized, condition), dim=1)).squeeze(-1)
                    prediction = torch.exp((log_mass * state["target_scale"] + state["target_mean"]).clamp(0., np.log(5000.))).numpy()
                end = offset + len(batch_rows)
                max_prediction_difference = max(max_prediction_difference, float(np.max(np.abs(prediction - saved["predicted"][offset:end]))))
                max_feature_difference = max(max_feature_difference, float(np.max(np.abs(features.numpy() - saved["features"][offset:end]))))
            require(max_prediction_difference < .01, "Original-RGB CPU rerun does not reproduce saved grams within 0.01g")
            require(max_feature_difference < .001, "Original-RGB CPU rerun does not reproduce frozen visual features")
            metrics[split] = {"model": score, "class_median_baseline": baseline_score,
                              "beats_baseline": score["mae_grams"] < baseline_score["mae_grams"]}
            rgb_checks[split] = {"rois": len(held), "max_prediction_difference_grams": max_prediction_difference,
                                 "max_visual_feature_absolute_difference": max_feature_difference}
    result = {
        "passed": True,
        "scope": "Independent Decimal metric/median reconstruction, split/selection checks and all held-out original RGB CPU reruns; not Chinese cooked-dish or arbitrary-phone-image accuracy",
        "target_scope": "given_food_roi_and_class", "deployed": False,
        "split_counts": {split: len(values) for split, values in split_rows.items()},
        "group_counts": {split: len({row["physical_group_id"] for row in values}) for split, values in split_rows.items()},
        "source_split_isolation": True, "test_excluded_from_training_cache": True,
        "normalization_fit_on_train_only": True, "Decimal_train_only_medians_match": True,
        "selected_earliest_minimum_validation_score": True, "missing_validation_classes": missing,
        "metrics": metrics, "original_RGB_CPU_reruns": rgb_checks,
        "unique_original_RGB_images_rehashed": len(image_hashes),
        "conclusion": "Frozen model underperforms training class-median baseline on validation and test; remains research only and undeployed",
        "manifest_sha256": digest(manifest), "checkpoint_sha256": digest(run / "best.pt"),
        "train_protocol_sha256": digest(run / "protocol.json"),
        "evaluation_protocol_sha256": digest(run / "evaluation/protocol.json"),
        "verifier_sha256": digest(__file__),
    }
    require(not any(values["beats_baseline"] for values in metrics.values()),
            "Frozen failure conclusion no longer matches measured comparisons")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
