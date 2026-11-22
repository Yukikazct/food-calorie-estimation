"""Train one wider data arm and evaluate it on a new, fixed localization audit."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

from compare_dish_localizers import GATE, THRESHOLDS, calibrate, compare, geometry
from evaluate_dishseg_pilot import CONFIDENCE, MATCH_IOU, yolo_predictions
from prepare_dish_localizer_expansion import OUTPUT, source_bucket
from prepare_dishseg_pilot import ROOT, SEED, digest_file, write_json
from run_dishseg_overlap import START, START_SHA
from train_dish_localizers import CONTROLS, WEIGHTS, WEIGHTS_SHA, validate_data


COMPACT = ROOT / "runs/dish_localizer_train_v1"
COMPACT_EVAL = ROOT / "runs/dish_localizer_compare_v1"
AUDIT_NAMES = ("prefixed", "numeric")
RESOLUTIONS = (384, 640)


def load_frozen(dataset):
    index = json.loads((dataset / "protocol.json").read_text())
    pilot, _ = validate_data()
    if pilot["manifest_sha256"] != index["pilot_sha256"]:
        raise ValueError("The development manifest changed")
    for path, expected in index["hashes"].items():
        if digest_file(dataset / path) != expected:
            raise ValueError(f"Changed experiment input: {path}")
    parts = {name: json.loads((dataset / f"{name}.json").read_text()) for name in ("train_and_dev", *AUDIT_NAMES)}
    seen_names, seen_hashes = set(), set()
    for part, rows in parts.items():
        for row in rows:
            bucket, group = source_bucket(row["source_name"], pilot)
            expected = ("train" if row["split"] == "train" else "prefixed") if part == "train_and_dev" else part
            if (bucket != expected or group != row["group"] or row["source_name"] in seen_names
                    or row["source_sha256"] in seen_hashes or digest_file(dataset / row["path"]) != row["sha256"]):
                raise ValueError(f"Photo or partition mismatch: {row['id']}")
            seen_names.add(row["source_name"])
            seen_hashes.add(row["source_sha256"])
            if part == "train_and_dev" and digest_file(dataset / row["label"]) != row["label_sha256"]:
                raise ValueError(f"Changed training label: {row['id']}")
    return parts


def predict(rows, dataset, device, checkpoint, resolution):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    for start in range(0, len(rows), 16):
        paths = [str(dataset / row["path"]) for row in rows[start:start + 16]]
        results = model.predict(paths, device=device, imgsz=resolution, conf=min(THRESHOLDS) - .01, iou=.7,
                                agnostic_nms=True, max_det=12, verbose=False)
        for path, result in zip(paths, results, strict=True):
            if path != result.path:
                raise ValueError("Detector prediction order changed")
            boxes = result.boxes.cpu()
            yield [{"bbox": box, "score": score} for box, score in zip(boxes.xyxyn.tolist(), boxes.conf.tolist(), strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs")
    parts = load_frozen(dataset)
    original, compact = START, COMPACT / "one_label/weights/last.pt"
    compact_protocol = json.loads((COMPACT / "protocol.json").read_text())
    compact_sha = json.loads((COMPACT / "checkpoints.json").read_text())["one_label"]
    compact_dev = json.loads((COMPACT_EVAL / "development.json").read_text())
    compact_threshold = compact_dev["arms"]["one_label"]["selected"]["threshold"]
    if any(digest_file(path) != expected for path, expected in ((original, START_SHA), (compact, compact_sha), (WEIGHTS, WEIGHTS_SHA))):
        raise ValueError("A fixed checkpoint changed")
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    settings.update({key: False for key in ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "hub") if key in settings})
    torch.set_num_threads(5)
    common = {**compact_protocol["common"], "device": args.device}
    if common["imgsz"] != RESOLUTIONS[0] or common["seed"] != SEED or common["freeze"] != CONTROLS["partial_color"]["freeze"]:
        raise ValueError("Unmatched training plan")
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "script_sha256": digest_file(Path(__file__)), "compact_protocol_sha256": digest_file(COMPACT / "protocol.json"),
               "compact_development_sha256": digest_file(COMPACT_EVAL / "development.json"), "compact_threshold": compact_threshold,
               "initialization": WEIGHTS_SHA, "compact_checkpoint": compact_sha, "original_checkpoint": START_SHA,
               "torch": str(torch.__version__), "ultralytics": version("ultralytics"), "training": common, "checkpoint": "last.pt",
               "resolutions": RESOLUTIONS, "threshold_grid": THRESHOLDS, "fixed_threshold": CONFIDENCE,
               "match_iou": MATCH_IOU, "gate_against_original": GATE,
               "scope": "Same epochs and hyperparameters as compact arm; more distinct examples and optimizer updates"})
    model = YOLO(str(WEIGHTS))
    model.train(data=str(dataset / "data.yaml"), project=str(output), name="expanded", **common)
    del model
    if args.device == "mps":
        torch.mps.empty_cache()
    expanded = output / "expanded/weights/last.pt"
    development = [row for row in parts["train_and_dev"] if row["split"] == "val"]
    choices, thresholds = {}, {"original": CONFIDENCE, "compact_384": compact_threshold}
    for resolution in RESOLUTIONS:
        name = f"expanded_{resolution}"
        proposals = list(predict(development, dataset, args.device, expanded, resolution))
        selected, grid = calibrate(development, proposals, compact_dev["original"])
        choices[name] = {"selected": selected, "grid": grid}
        thresholds[name] = selected["threshold"]
    write_json(output / "locked.json", {"expanded_checkpoint_sha256": digest_file(expanded),
               "thresholds": thresholds, "calibration": choices})
    print(f"Locked development thresholds: {thresholds}", flush=True)
    strata = {}
    for stratum in AUDIT_NAMES:
        rows = parts[stratum]
        prediction_jobs = {"original": yolo_predictions(rows, dataset, args.device, original),
                           "compact_384": predict(rows, dataset, args.device, compact, 384),
                           **{f"expanded_{size}": predict(rows, dataset, args.device, expanded, size) for size in RESOLUTIONS}}
        predictions, times = {}, {}
        for name, predictor in prediction_jobs.items():
            start = perf_counter()
            predictions[name] = list(predictor)
            times[name] = perf_counter() - start
            if args.device == "mps":
                torch.mps.empty_cache()
            print(f"{stratum} {name}: {times[name]:.1f}s", flush=True)
        write_json(output / f"{stratum}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": predictions})
        strata[stratum] = {"reports": {name: geometry(rows, proposals, thresholds[name]) for name, proposals in predictions.items()},
                           "fixed_030": {name: geometry(rows, proposals, CONFIDENCE) for name, proposals in predictions.items()},
                           "inference_seconds": times}
    original_reports = {name: stratum["reports"]["original"] for name, stratum in strata.items()}
    compact_reports = {name: stratum["reports"]["compact_384"] for name, stratum in strata.items()}
    results = {method: {"vs_original": compare(original_reports, {name: item["reports"][method] for name, item in strata.items()})}
               for method in ("compact_384", *(f"expanded_{size}" for size in RESOLUTIONS))}
    for resolution in RESOLUTIONS:
        method = f"expanded_{resolution}"
        changes = compare(compact_reports, {name: item["reports"][method] for name, item in strata.items()})
        results[method]["deltas_vs_compact"] = changes["deltas"]
    write_json(output / "metrics.json", {"strata": strata, "thresholds": thresholds, "comparisons": results})
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
