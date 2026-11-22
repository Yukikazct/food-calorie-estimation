"""Rescore DishSeg24k validation predictions at a fixed confidence and IoU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.detection import FoodDetector, intersection_over_union
from scripts.prepare_dishseg_pilot import digest_file, write_json

CONFIDENCE = .30
MATCH_IOU = .50


def match_boxes(predictions, targets, by_class=False):
    matched = {}
    for index, prediction in sorted(enumerate(predictions), key=lambda item: -item[1]["score"]):
        best = max(((intersection_over_union(prediction["bbox"], target["bbox"]), target_id)
                    for target_id, target in enumerate(targets) if target_id not in matched
                    and (not by_class or prediction["class_id"] == target["class_id"])), default=(0., -1))
        if best[0] >= MATCH_IOU:
            matched[best[1]] = index
    return matched


def counts(matched, predictions, truth):
    return {"matched": matched, "predictions": predictions, "targets": truth,
            "precision": matched / predictions if predictions else None,
            "recall": matched / truth if truth else None,
            "f1": 2 * matched / (predictions + truth) if predictions + truth else None}


def score(rows, labels, by_class):
    totals = Counter()
    true_labels, found_labels, correct_labels = Counter(), Counter(), Counter()
    for row in rows:
        targets, predictions = row["objects"], row["predictions"]
        matches = match_boxes(predictions, targets)
        totals.update(matched=len(matches), predictions=len(predictions), targets=len(targets))
        overlapping = {index for index, target in enumerate(targets) if any(
            other != index and intersection_over_union(target["bbox"], box["bbox"]) > 0
            for other, box in enumerate(targets))}
        totals.update(overlap_matched=len(overlapping & matches.keys()), overlap_targets=len(overlapping))
        if by_class:
            true_labels.update(target["class_id"] for target in targets)
            found_labels.update(prediction["class_id"] for prediction in predictions)
            correct_labels.update(targets[index]["class_id"] for index in match_boxes(predictions, targets, by_class=True))
    report = {"images": len(rows), "localization": counts(totals["matched"], totals["predictions"], totals["targets"]),
              "overlap_box_recall": totals["overlap_matched"] / totals["overlap_targets"] if totals["overlap_targets"] else None,
              "overlap_matched": totals["overlap_matched"], "overlap_targets": totals["overlap_targets"]}
    if by_class:
        named_ids = range(len(labels) - 1)
        report["named_only"] = counts(sum(correct_labels[index] for index in named_ids),
                                      sum(found_labels[index] for index in named_ids), sum(true_labels[index] for index in named_ids))
        report["per_label"] = {label: counts(correct_labels[index], found_labels[index], true_labels[index])
                               for index, label in enumerate(labels)}
    return report


def grounding_predictions(rows, dataset, device):
    from PIL import Image

    detector = FoodDetector(ROOT / "models/grounding-dino-tiny", device)
    for index, row in enumerate(rows, 1):
        with Image.open(dataset / row["path"]) as image:
            regions = detector.detect_with_summary(image, prompts={"food": "food"})["regions"]
        if index % 20 == 0:
            print(f"Grounding {index}/{len(rows)}", flush=True)
        yield [{"bbox": region["bbox"], "score": region["detection_score"]} for region in regions]


def yolo_predictions(rows, dataset, device, checkpoint):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    for start in range(0, len(rows), 16):
        subset = rows[start:start + 16]
        paths = [str(dataset / row["path"]) for row in subset]
        results = model.predict(paths, device=device, imgsz=384, conf=CONFIDENCE, iou=.7, max_det=12, verbose=False)
        for path, result in zip(paths, results, strict=True):
            if str(result.path) != path:
                raise ValueError("Prediction path differs from validation manifest")
            boxes = result.boxes.cpu()
            yield [{"bbox": box, "score": value, "class_id": int(class_id)}
                   for box, value, class_id in zip(boxes.xyxyn.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True)]


def main():
    from train_dishseg_pilot import CONTROLS, DATA, validate_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training-run", default="runs/dishseg_pilot_v1")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    data_protocol, manifest = validate_data()
    rows = [row for row in manifest if row["split"] == "val"]
    labels = data_protocol["labels"]
    if args.baseline_only:
        checkpoints = {"grounding_tiny_food": ROOT / "models/grounding-dino-tiny/model.safetensors"}
    else:
        training = (ROOT / args.training_run).resolve()
        protocol = json.loads((training / "protocol.json").read_text())
        if protocol["manifest_sha256"] != data_protocol["manifest_sha256"]:
            raise ValueError("Training and validation manifests differ")
        checkpoints = {arm: training / arm / "weights/best.pt" for arm in CONTROLS}
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    torch.set_num_threads(3 if args.device == "cpu" else 5)
    write_json(output / "protocol.json", {"manifest_sha256": data_protocol["manifest_sha256"], "split": "val",
               "checkpoints": {arm: digest_file(path) for arm, path in checkpoints.items()},
               "device": args.device, "iou": MATCH_IOU, "confidence": CONFIDENCE, "max_predictions_per_photo": 12,
               "scope": "Overlap means intersecting annotation boxes, not confirmed visual occlusion"})
    reports = {}
    for arm, checkpoint in checkpoints.items():
        print(f"START {arm}", flush=True)
        predictions = (grounding_predictions(rows, DATA, args.device) if args.baseline_only
                       else yolo_predictions(rows, DATA, args.device, checkpoint))
        scored = []
        with (output / f"predictions_{arm}.jsonl").open("x", encoding="utf-8") as stream:
            for row, regions in zip(rows, predictions, strict=True):
                item = {"id": row["id"], "objects": row["objects"], "predictions": regions, "group": row["group"]}
                scored.append(item)
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        reports[arm] = score(scored, labels, by_class=not args.baseline_only)
        reports[arm]["groups"] = {group: score([row for row in scored if row["group"] == group], labels,
                                               by_class=not args.baseline_only) for group in data_protocol["val_groups"]}
        print(arm, reports[arm]["localization"], reports[arm].get("named_only"), flush=True)
    write_json(output / "metrics.json", reports)


if __name__ == "__main__":
    main()
