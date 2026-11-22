"""Independently audit frozen measured-mass artifacts without fitting a model.

This verifier does not import the training/evaluation implementations or the
deployed mass loader. It rebuilds the saved architecture and preprocessing from
the declared protocol, recomputes metrics with Python scalar arithmetic, and
checks fixed original images against the saved predictions.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, tolerance=1e-8):
    require(math.isfinite(float(actual)) and math.isfinite(float(expected))
            and abs(float(actual) - float(expected)) <= tolerance, message)


def recalculate(predictions, truths):
    require(len(predictions) == len(truths) and len(truths) > 0, "Missing prediction rows")
    errors = [abs(prediction - truth) for prediction, truth in zip(predictions, truths)]
    return {"count": len(truths), "mae_grams": math.fsum(errors) / len(truths),
            "rmse_grams": math.sqrt(math.fsum(error * error for error in errors) / len(truths)),
            "median_absolute_error_grams": statistics.median(errors),
            "mape_percent": math.fsum(error / truth for error, truth in zip(errors, truths)) / len(truths) * 100}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/food_mass_v1")
    parser.add_argument("--manifest", default="data/processed/nutrition5k_mass_v1/manifest.csv")
    parser.add_argument("--raw", default="data/raw/nutrition5k")
    parser.add_argument("--pretrained", default="models/pretrained/mobilenet_v3_small-047dcff4.pth")
    parser.add_argument("--output", default="runs/food_mass_v1/independent_verification.json")
    parser.add_argument("--samples-per-split", type=int, default=3)
    args = parser.parse_args()
    run, raw = Path(args.run), Path(args.raw)
    output = Path(args.output).resolve()
    require(output.is_relative_to(ROOT / "runs") and not output.exists(), "Choose a new verifier output under runs")
    require(args.samples_per_split > 0, "Sample count must be positive")
    paths = {"manifest": Path(args.manifest), "checkpoint": run / "best.pt",
             "protocol": run / "protocol.json", "selection": run / "selection.json",
             "training_complete": run / "training_complete.json", "history": run / "history.json",
             "feature_cache": run / "features.pt", "selected_validation": run / "validation_predictions.npz",
             "evaluation_protocol": run / "evaluation/protocol.json",
             "evaluation_metrics": run / "evaluation/metrics.json",
             "evaluation_predictions": run / "evaluation/predictions.csv",
             "evaluation_complete": run / "evaluation/complete.json",
             "pretrained": Path(args.pretrained),
             "mass_source": ROOT / "foodcal/mass.py", "trainer_source": ROOT / "scripts/train_food_mass.py",
             "evaluator_source": ROOT / "scripts/evaluate_food_mass.py",
             "verifier": Path(__file__)}
    for name in ("depth_train_ids.txt", "depth_test_ids.txt"):
        paths["official_" + name] = raw / "dish_ids/splits" / name
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        paths[name] = raw / "metadata" / name
    hashes = {name: digest(path) for name, path in paths.items()}
    snapshots = {name: path.read_bytes() for name, path in paths.items()
                 if path.suffix in (".json", ".csv", ".txt")}
    for name, snapshot in snapshots.items():
        require(hashlib.sha256(snapshot).hexdigest() == hashes[name], "Asset changed while reading: " + name)
    read_json = lambda name: json.loads(snapshots[name])
    protocol, selection, complete = (read_json(name) for name in ("protocol", "selection", "training_complete"))
    evaluation_protocol, report, evaluation_complete = (read_json(name) for name in
        ("evaluation_protocol", "evaluation_metrics", "evaluation_complete"))
    history = read_json("history")
    require(protocol["manifest_sha256"] == hashes["manifest"] == selection["manifest_sha256"], "Manifest not frozen consistently")
    require(protocol["pretrained_sha256"] == hashes["pretrained"], "ImageNet initialization changed")
    require(complete["checkpoint_sha256"] == hashes["checkpoint"] and complete["protocol_sha256"] == hashes["protocol"], "Training completion hashes changed")
    require(evaluation_complete.get("complete") is True, "Evaluation is not complete")
    for key, name in (("protocol_sha256", "evaluation_protocol"), ("predictions_sha256", "evaluation_predictions"),
                      ("metrics_sha256", "evaluation_metrics")):
        require(evaluation_complete[key] == hashes[name], "Evaluation completion hash mismatch: " + key)
    for key, name in (("checkpoint", "checkpoint"), ("selection", "selection"),
                      ("training_complete", "training_complete"), ("manifest", "manifest"),
                      ("mass_implementation", "mass_source"), ("evaluator", "evaluator_source")):
        require(evaluation_protocol["assets"][key] == hashes[name], "Evaluation source asset changed: " + key)
    for name, expected in protocol["source_sha256"].items():
        require(digest(ROOT / name) == expected, "Training implementation changed: " + name)

    rows = list(csv.DictReader(io.StringIO(snapshots["manifest"].decode())))
    counts = dict(Counter(row["split"] for row in rows))
    require(counts == {"train": 2203, "val": 552, "test": 507}, "Unexpected source split coverage")
    indexed = {row["dish_id"]: row for row in rows}
    require(len(indexed) == len(rows), "Duplicate dish IDs")
    official_train = set(snapshots["official_depth_train_ids.txt"].decode().split())
    official_test = set(snapshots["official_depth_test_ids.txt"].decode().split())
    require(not official_train.intersection(official_test), "Official source split overlaps")
    require({row["dish_id"] for row in rows if row["split"] == "test"} == official_test, "Official test coverage differs")
    source_masses = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        for row in csv.reader(io.StringIO(snapshots[name].decode())):
            if row:
                if row[0] in source_masses:
                    close(float(row[2]), source_masses[row[0]], "Conflicting source mass")
                source_masses[row[0]] = float(row[2])
    groups, images = {}, {}
    for row in rows:
        identifier, split = row["dish_id"], row["split"]
        require(identifier in (official_test if split == "test" else official_train), "Source ID is in the wrong split")
        require(row["official_split"] == ("test" if split == "test" else "train"), "Original split was changed")
        close(float(row["total_mass_grams"]), source_masses[identifier], "Measured mass differs from upstream")
        for table, key in ((groups, row["group_id"]), (images, row["sha256"])):
            require(key not in table or table[key] == split, "Image/group crosses splits")
            table[key] = split
        require(digest(ROOT / row["image_path"]) == row["sha256"], "Original image changed: " + identifier)

    predicted_rows = list(csv.DictReader(io.StringIO(snapshots["evaluation_predictions"].decode())))
    predicted_ids = {row["dish_id"] for row in predicted_rows}
    expected_ids = {row["dish_id"] for row in rows if row["split"] in ("val", "test")}
    require(predicted_ids == expected_ids and len(predicted_ids) == len(predicted_rows), "Prediction coverage is incomplete or duplicated")
    train_median = statistics.median(float(row["total_mass_grams"]) for row in rows if row["split"] == "train")
    close(train_median, complete["train_median_grams"], "Baseline is not training-only median")
    close(train_median, report["train_median_baseline_grams"], "Evaluation baseline differs")
    for row in predicted_rows:
        original = indexed[row["dish_id"]]
        require(row["split"] == original["split"] and row["image_sha256"] == original["sha256"], "Prediction identity differs")
        close(float(row["measured_grams"]), float(original["total_mass_grams"]), "Prediction target differs")
        require(math.isfinite(float(row["predicted_grams"])) and 1 <= float(row["predicted_grams"]) <= 5000.01, "Invalid predicted mass")
    independently_computed = {}
    for split in ("val", "test"):
        subset = [row for row in predicted_rows if row["split"] == split]
        truths = [float(row["measured_grams"]) for row in subset]
        estimates = [float(row["predicted_grams"]) for row in subset]
        model_metrics = recalculate(estimates, truths)
        baseline_metrics = recalculate([train_median] * len(subset), truths)
        for label, measured in (("model", model_metrics), ("constant_train_median_baseline", baseline_metrics)):
            for name, value in measured.items():
                close(value, report["splits"][split][label][name], "Saved metric differs: " + split + "/" + label + "/" + name)
        independently_computed[split] = {"model": model_metrics, "constant_train_median_baseline": baseline_metrics}

    best_history = min(history, key=lambda row: row["mae_grams"])
    require(best_history["epoch"] == selection["training"]["epoch"] and best_history["hidden"] == selection["hidden"], "Selection is not the best validation epoch")
    require(protocol["choices"][best_history["choice"]] == selection["training"]["choice"], "Selected head/hyperparameters differ")
    for name in ("mae_grams", "rmse_grams", "mape_percent", "count"):
        close(best_history[name], selection["validation"][name], "Selected validation evidence differs")
    require(selection["training"].get("test_used_for_selection") is False and complete["test_evaluated"] is False,
            "Training artifacts do not establish validation-only selection")
    require(set(row["choice"] for row in history) == set(range(len(protocol["choices"]))), "Missing predefined head choices")
    for row in history:
        require(row["count"] == counts["val"] and 1 <= row["epoch"] <= protocol["max_epochs"], "Invalid history coverage")
        require({"hidden": row["hidden"], "weight_decay": row["weight_decay"]} == protocol["choices"][row["choice"]], "History changes a predefined choice")

    torch.set_num_threads(5)
    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
    require({key: value for key, value in checkpoint.items() if key != "state_dict"} == selection,
            "Checkpoint metadata differs from selection fixed before test")
    require(checkpoint["format"] == "foodcal-mass-regressor" and checkpoint["trained"] is True
            and checkpoint["target_scope"] == "meal_total", "Not a trained whole-plate regression checkpoint")
    weights = checkpoint["state_dict"]
    pretrained = torch.load(paths["pretrained"], map_location="cpu", weights_only=True)
    feature_weights = {key.removeprefix("features."): value for key, value in weights.items() if key.startswith("features.")}
    require(all(torch.equal(value, pretrained["features." + key]) for key, value in feature_weights.items()), "Backbone differs from declared frozen ImageNet features")
    backbone = mobilenet_v3_small(weights=None).eval()
    backbone.features.load_state_dict(feature_weights, strict=True)
    torch.manual_seed(42)
    hidden = checkpoint["hidden"]
    head = (nn.Linear(576, 1) if hidden == 0 else
            nn.Sequential(nn.Linear(576, hidden), nn.ReLU(), nn.Linear(hidden, 1)))
    initial_head = {key: value.clone() for key, value in head.state_dict().items()}
    head_weights = {key.removeprefix("head."): value for key, value in weights.items() if key.startswith("head.")}
    head.load_state_dict(head_weights, strict=True); head.eval()
    head_change = math.sqrt(math.fsum(float(torch.square(value - initial_head[key]).sum()) for key, value in head_weights.items()))
    require(head_change > 1e-6, "Regression head is still its fixed random initialization")
    cache = torch.load(paths["feature_cache"], map_location="cpu", weights_only=True)
    fitting_rows = [row for row in rows if row["split"] in ("train", "val")]
    require(cache["dish_ids"] == [row["dish_id"] for row in fitting_rows], "Feature cache includes missing, reordered or test images")
    require(cache["splits"] == [row["split"] for row in fitting_rows] and "test" not in cache["splits"], "Test features used during fitting")
    require(cache["manifest_sha256"] == hashes["manifest"] and cache["protocol_sha256"] == hashes["protocol"], "Cache is bound to different source/protocol")
    require(tuple(cache["features"].shape) == (len(fitting_rows), 576), "Wrong feature cache shape")
    targets = torch.tensor([float(row["total_mass_grams"]) for row in fitting_rows])
    require(torch.equal(targets, cache["grams"]), "Cached regression targets differ from measured masses")
    train_mask = torch.tensor([row["split"] == "train" for row in fitting_rows])
    for key, expected in (("feature_mean", cache["features"][train_mask].mean(0)),
                          ("feature_scale", cache["features"][train_mask].std(0).clamp_min(.01)),
                          ("target_mean", targets[train_mask].log().mean()),
                          ("target_scale", targets[train_mask].log().std().clamp_min(.01))):
        require(torch.allclose(weights[key], expected, rtol=1e-6, atol=1e-6), "Normalization does not use training-only targets/features: " + key)

    def predict_features(features):
        standardized = (features - weights["feature_mean"]) / weights["feature_scale"]
        log_mass = head(standardized).squeeze(-1) * weights["target_scale"] + weights["target_mean"]
        return log_mass.clamp(0., math.log(5000.)).exp()

    validation_npz = np.load(paths["selected_validation"], allow_pickle=False)
    val_ids = [row["dish_id"] for row in fitting_rows if row["split"] == "val"]
    require(list(validation_npz["dish_ids"]) == val_ids, "Selected validation rows differ")
    require(np.array_equal(validation_npz["truth"], targets[~train_mask].numpy()), "Selected validation labels differ from measured masses")
    with torch.inference_mode():
        reproduced_val = predict_features(cache["features"][~train_mask]).tolist()
    maximum_cache_difference = max(abs(first - float(second)) for first, second in zip(reproduced_val, validation_npz["predicted"]))
    require(maximum_cache_difference <= .05, "Saved selected head cannot reproduce cached validation predictions")
    for name, value in recalculate(reproduced_val, validation_npz["truth"].tolist()).items():
        if name in selection["validation"]:
            close(value, selection["validation"][name], "Independent head metric differs: " + name, tolerance=.01)

    expected_preprocessing = {"input_size": 224, "resize": "full_frame_square_bilinear",
        "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]}, "exif_transpose": True}
    require(protocol["preprocessing"] == expected_preprocessing == checkpoint["preprocessing"], "Unsupported preprocessing contract")
    prediction_index = {row["dish_id"]: float(row["predicted_grams"]) for row in predicted_rows}
    samples = []
    for split in ("val", "test"):
        samples.extend(sorted((row for row in rows if row["split"] == split), key=lambda row: row["dish_id"])[:args.samples_per_split])
    sample_results = []
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    scale = torch.tensor([.229, .224, .225])[:, None, None]
    with torch.inference_mode():
        for row in samples:
            with Image.open(ROOT / row["image_path"]) as original:
                image = ImageOps.exif_transpose(original).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div(255.)
            features = backbone.avgpool(backbone.features(((tensor - mean) / scale).unsqueeze(0))).flatten(1)
            grams = float(predict_features(features)[0])
            difference = abs(grams - prediction_index[row["dish_id"]])
            require(difference <= .05, "Raw-image CPU inference differs from saved prediction: " + row["dish_id"])
            sample_results.append({"dish_id": row["dish_id"], "split": row["split"],
                                   "predicted_grams_cpu": grams, "saved_grams": prediction_index[row["dish_id"]],
                                   "absolute_difference_grams": difference})
    for name, path in paths.items():
        require(digest(path) == hashes[name], "Asset changed during verification: " + name)
    result = {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Independent saved-artifact, source-label and fixed-input inference audit; not a new test-based model selection",
              "target_scope": "meal_total", "split_counts": counts, "images_rehashed": len(rows),
              "training_validation_feature_cache_count": len(fitting_rows), "cached_test_images": 0,
              "frozen_backbone_matches_imagenet": True, "fitted_head_l2_change_from_initialization": head_change,
              "selected_epoch": best_history["epoch"], "selected_choice": selection["training"]["choice"],
              "independent_metrics": independently_computed,
              "maximum_cached_validation_prediction_difference_grams": maximum_cache_difference,
              "fixed_raw_image_cpu_checks": sample_results, "asset_sha256": hashes,
              "limitations": ["Whole-plate measured mass, not per-food mass", "Only Nutrition5k overhead domain was evaluated",
                              "MAPE remains approximately 39 percent on test; not precise weighing",
                              "No calibrated prediction interval or accuracy guarantee for user photos"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
