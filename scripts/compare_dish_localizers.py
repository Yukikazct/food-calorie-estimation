"""Score fixed dish-box strategies independently of dish name and portion estimation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dishseg_pilot import CONFIDENCE, MATCH_IOU, counts, grounding_predictions, match_boxes, yolo_predictions
from prepare_dishseg_overlap import hard_pairs
from prepare_dishseg_pilot import digest_file, write_json
from run_dishseg_overlap import START, START_SHA
from train_dish_localizers import ARMS, DATA, validate_data


AUDIT = ROOT / "data/processed/dish_localizer_audit_v1"
THRESHOLDS = (.15, .20, .25, .30, .40, .50, .60, .70)
GATE = {"numeric_recall_gain": .08, "numeric_precision_drop": .05,
        "prefixed_recall_drop": .03, "prefixed_precision_drop": .03, "subgroup_support": 20, "subgroup_recall_drop": .03}


def geometry(rows, proposals, threshold=0.):
    found, targets = Counter(), Counter()
    photo_count, prediction_count = 0, 0
    for row, candidates in zip(rows, proposals, strict=True):
        objects = row["objects"]
        detections = [item for item in candidates if item["score"] >= threshold]
        matched = match_boxes(detections, objects)
        indices = range(len(objects))
        groups = {"all": set(indices), "tofu": {index for index in indices if objects[index]["source_label"] == "Vegetarian-Tofu"},
                  "strong_overlap": {index for pair in row.get("hard_pairs", []) for index in pair},
                  "small_area": {index for index in indices if box_area(objects[index]["bbox"]) < .02}}
        for name, subgroup in groups.items():
            found[name] += len(subgroup & matched.keys())
            targets[name] += len(subgroup)
        prediction_count += len(detections)
        photo_count += 1
    return {"photos": photo_count, "localization": counts(found["all"], prediction_count, targets["all"]),
            "unmatched_predictions": prediction_count - found["all"],
            "subgroups": {name: {"correct": found[name], "targets": targets[name],
                                 "recall": found[name] / targets[name] if targets[name] else None}
                          for name in ("tofu", "strong_overlap", "small_area")}}


def box_area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def calibrate(rows, proposals, reference):
    options = [{"threshold": value, "metrics": geometry(rows, proposals, value)} for value in THRESHOLDS]
    minimum_precision = (reference["localization"]["precision"] or 0.) - GATE["prefixed_precision_drop"]
    best = max(options, key=lambda option: ((option["metrics"]["localization"]["precision"] or 0.) >= minimum_precision,
                                            option["metrics"]["localization"]["f1"] or 0., option["threshold"]))
    return best, options


def compare(reference, candidate):
    changes = {}
    for name, old in reference.items():
        new = candidate[name]
        changes[name] = {field: (new["localization"][field] or 0.) - (old["localization"][field] or 0.)
                         for field in ("precision", "recall")}
        changes[name]["subgroups"] = {key: (new["subgroups"][key]["recall"] or 0.) - (old["subgroups"][key]["recall"] or 0.)
                                      for key in ("tofu", "strong_overlap")
                                      if old["subgroups"][key]["targets"] >= GATE["subgroup_support"]}
    numeric, prefix = changes["numeric"], changes["prefixed"]
    passed = (numeric["recall"] >= GATE["numeric_recall_gain"] and numeric["precision"] >= -GATE["numeric_precision_drop"]
              and prefix["precision"] >= -GATE["prefixed_precision_drop"] and prefix["recall"] >= -GATE["prefixed_recall_drop"]
              and all(delta >= -GATE["subgroup_recall_drop"] for stratum in changes.values() for delta in stratum["subgroups"].values()))
    return {"passed": passed, "deltas": changes}


def paired_yolo_predictions(rows, dataset, device, checkpoint):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    for start in range(0, len(rows), 16):
        paths = [str(dataset / row["path"]) for row in rows[start:start + 16]]
        results = model.predict(paths, device=device, imgsz=384, conf=min(THRESHOLDS) - .01, iou=.7,
                                agnostic_nms=True, max_det=12, verbose=False)
        for path, result in zip(paths, results, strict=True):
            if result.path != path:
                raise ValueError("Detector output order differs")
            boxes = result.boxes.cpu()
            yield [{"bbox": box, "score": value} for box, value in zip(boxes.xyxyn.tolist(), boxes.conf.tolist(), strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", default="runs/dish_localizer_train_v1")
    parser.add_argument("--audit", default=str(AUDIT))
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    audit = (ROOT / args.audit).resolve()
    trained = (ROOT / args.trained).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs")
    pilot, data = validate_data()
    training = json.loads((trained / "protocol.json").read_text())
    audit_index = json.loads((audit / "protocol.json").read_text())
    if (training["base_manifest_sha256"] != pilot["manifest_sha256"]
            or audit_index["base_manifest_sha256"] != pilot["manifest_sha256"]
            or training["additional_sha256"] != audit_index["prior_manifests"]["dish_crop_growth_v1/additional.json"]):
        raise ValueError("Training and audit manifests disagree")
    checkpoints = json.loads((trained / "checkpoints.json").read_text())
    weights = {arm: trained / arm / "weights/last.pt" for arm in ARMS}
    if digest_file(START) != START_SHA or any(digest_file(path) != checkpoints[arm] for arm, path in weights.items()):
        raise ValueError("A detector checkpoint changed")
    grounding = ROOT / "models/grounding-dino-tiny"
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import settings

    torch.set_num_threads(5)
    settings.update({name: False for name in ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "hub") if name in settings})
    write_json(output / "protocol.json", {"train_protocol_sha256": digest_file(trained / "protocol.json"),
               "audit_protocol_sha256": digest_file(audit / "protocol.json"), "script_sha256": digest_file(Path(__file__)),
               "weights_sha256": {**checkpoints, "original": START_SHA, "grounding_food": digest_file(grounding / "model.safetensors")},
               "grounding_assets": {entry.name: digest_file(entry) for entry in grounding.iterdir() if entry.is_file()},
               "device": args.device, "match_iou": MATCH_IOU, "fixed_confidence": CONFIDENCE, "thresholds": THRESHOLDS, "gate": GATE,
               "grounding_prompt": "food", "policy_selection": "YOLO arm thresholds chosen on original pilot development photos only"})
    validation = [dict(row, hard_pairs=hard_pairs(row["objects"])) for row in data if row["split"] == "val"]
    reference = geometry(validation, list(yolo_predictions(validation, DATA, args.device, START)))
    choices = {}
    for arm, path in weights.items():
        selected, options = calibrate(validation, list(paired_yolo_predictions(validation, DATA, args.device, path)), reference)
        choices[arm] = {"selected": selected, "grid": options}
    write_json(output / "development.json", {"original": reference, "arms": choices})
    locked = {arm: value["selected"]["threshold"] for arm, value in choices.items()}
    print(f"Locked development thresholds: {locked}", flush=True)
    strata = {}
    for name in ("prefixed", "numeric"):
        manifest = audit / f"{name}.json"
        if digest_file(manifest) != audit_index["strata"][name]["sha256"]:
            raise ValueError(f"Frozen audit manifest changed: {name}")
        rows = json.loads(manifest.read_text())
        if {row["group"] for row in rows} & set(pilot["train_groups"]):
            raise ValueError("Audit overlaps training groups")
        for row in rows:
            if digest_file(audit / row["path"]) != row["sha256"]:
                raise ValueError(f"Frozen audit photo changed: {row['id']}")
            if "hard_pairs" not in row:
                row["hard_pairs"] = hard_pairs(row["objects"])
        predictions, times = {}, {}
        methods = {"original": yolo_predictions(rows, audit, args.device, START),
                   **{arm: paired_yolo_predictions(rows, audit, args.device, path) for arm, path in weights.items()},
                   "grounding_food": grounding_predictions(rows, audit, args.device)}
        for method, iterator in methods.items():
            start = perf_counter()
            predictions[method] = list(iterator)
            times[method] = perf_counter() - start
            if args.device == "mps":
                torch.mps.empty_cache()
            print(f"{name} {method}: {times[method]:.1f}s", flush=True)
        reports = {method: geometry(rows, proposals, locked.get(method, 0.)) for method, proposals in predictions.items()}
        write_json(output / f"{name}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": predictions})
        strata[name] = {"reports": reports, "fixed_yolo_threshold": {arm: geometry(rows, predictions[arm], CONFIDENCE) for arm in ARMS},
                        "inference_seconds": times}
        write_json(output / f"{name}_metrics.json", strata[name])
    reference = {name: result["reports"]["original"] for name, result in strata.items()}
    comparisons = {method: compare(reference, {name: result["reports"][method] for name, result in strata.items()})
                   for method in (*ARMS, "grounding_food")}
    write_json(output / "metrics.json", {"strata": strata, "locked_thresholds": locked, "comparisons": comparisons})
    print(json.dumps(comparisons), flush=True)


if __name__ == "__main__":
    main()
