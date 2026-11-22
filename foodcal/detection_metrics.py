"""Explicit box AP evaluation for reviewed annotations and saved predictions.

101 recall points, IoU .50:.05:.95, per-category greedy one-to-one matching.
This small implementation is not the official COCO API: no crowd/area/maxDet
metrics. Predictions already filtered by a deployment threshold retain that
limitation. Ignore regions neutralize unmatched predictions whose intersection
covers at least half the prediction; they never become background labels.
"""
import math

from .annotations import validate_annotation
from .detection import intersection_over_union


def _box(polygon):
    xs, ys = zip(*polygon)
    return [min(xs), min(ys), max(xs), max(ys)]


def _covered(prediction, ignored):
    a, b = prediction, ignored
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / ((a[2] - a[0]) * (a[3] - a[1])) >= .5


def evaluate_detections(annotations, predictions, classes):
    if not annotations:
        raise ValueError("评估需要完整审核的真实标注")
    records = [validate_annotation(record, classes, require_complete=True) for record in annotations]
    hashes = [record["image"]["sha256"] for record in records]
    if not isinstance(predictions, dict) or len(set(hashes)) != len(hashes) or set(predictions) != set(hashes):
        raise ValueError("预测与标注必须逐图对应，不能漏图、重复或添加其他图片")
    ground_truth, ignored, detections = {}, {}, []
    for record in records:
        sha = record["image"]["sha256"]
        ground_truth[sha] = [region for region in record["regions"] if not region["ignore"]]
        ignored[sha] = [_box(region["polygon"]) for region in record["regions"] if region["ignore"]]
        if not isinstance(predictions[sha], list):
            raise ValueError("预测必须逐图提供列表，包括空检测")
        for index, prediction in enumerate(predictions[sha]):
            box, score, name = prediction.get("bbox"), prediction.get("score"), prediction.get("class_name")
            if (name not in classes or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1
                    or not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError("预测框、类别或分数无效")
            detections.append({"image": sha, "class_name": name, "bbox": box, "score": score, "order": index})
    thresholds = [round(.5 + step * .05, 2) for step in range(10)]
    per_class, totals = {}, {"tp": 0, "fp": 0, "fn": 0, "ignored_predictions": 0}
    occlusion = {level: {"matched": 0, "total": 0} for level in ("none", "partial", "heavy", "unknown")}
    for name in classes:
        gt = {sha: [region for region in rows if region["class_name"] == name] for sha, rows in ground_truth.items()}
        count = sum(map(len, gt.values()))
        ranked = sorted((pred for pred in detections if pred["class_name"] == name),
                        key=lambda pred: (-pred["score"], pred["image"], pred["order"]))
        scores, first = [], None
        for threshold in thresholds:
            used = {sha: set() for sha in hashes}
            tp = fp = neutral = 0
            curve = []
            for pred in ranked:
                sha = pred["image"]
                options = [(intersection_over_union(pred["bbox"], _box(region["polygon"])), i)
                           for i, region in enumerate(gt[sha]) if i not in used[sha]]
                overlap, match = max(options, default=(0, -1))
                if match >= 0 and overlap >= threshold:
                    used[sha].add(match)
                    tp += 1
                elif any(_covered(pred["bbox"], box) for box in ignored[sha]):
                    neutral += 1
                    continue
                else:
                    fp += 1
                curve.append((tp / count if count else 0, tp / (tp + fp)))
            ap = (sum(max((precision for recall, precision in curve if recall >= point / 100), default=0)
                      for point in range(101)) / 101) if count else None
            scores.append(ap)
            if threshold == .5:
                first = {"tp": tp, "fp": fp, "fn": count - tp, "ignored_predictions": neutral,
                         "precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / count if count else None}
                for key in totals:
                    totals[key] += first[key]
                for sha, rows in gt.items():
                    for index, region in enumerate(rows):
                        occlusion[region["occlusion"]]["total"] += 1
                        occlusion[region["occlusion"]]["matched"] += int(index in used[sha])
        per_class[name] = {"ground_truth_count": count, "prediction_count": len(ranked),
                           "ap50": scores[0], "ap50_95": sum(scores) / len(scores) if count else None,
                           "at_iou_50": first}
    present = [row for row in per_class.values() if row["ground_truth_count"]]
    totals["precision"] = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else None
    totals["recall"] = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None
    for row in occlusion.values():
        row["recall"] = row["matched"] / row["total"] if row["total"] else None
    return {"image_count": len(records), "map50": sum(row["ap50"] for row in present) / len(present) if present else None,
            "map50_95": sum(row["ap50_95"] for row in present) / len(present) if present else None,
            "classes_in_map": [name for name, row in per_class.items() if row["ground_truth_count"]],
            "classes_without_ground_truth": [name for name, row in per_class.items() if not row["ground_truth_count"]],
            "per_class": per_class, "at_iou_50": totals, "occlusion_recall_at_iou_50": occlusion,
            "conventions": {"ap": "101-point interpolated precision, macro mean over classes with ground truth",
                            "iou_thresholds": thresholds, "geometry": "axis-aligned bounds of visible polygons, not mask IoU",
                            "ignore": "unmatched detection with >=50% of its area inside an ignore box is neutral",
                            "occlusion": "matched-ground-truth recall only; other strata are not false positives",
                            "limits": "Not official COCO API; no crowd/area metrics; respects saved detector score cutoff and box cap"}}
