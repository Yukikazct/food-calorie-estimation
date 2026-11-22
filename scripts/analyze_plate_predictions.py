"""Summarise a saved synthetic-plate prediction CSV without re-running the model.

The official test plates were evaluated once by scripts/train_plate_multilabel.py.
This script only reads the saved probabilities, so it cannot change model or
threshold selection.  It reports component metrics by the true number of dishes
and lists representative failures.  The plates are synthetic; these are not
real canteen overlap numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodcal.data import load_config
from foodcal.plates import component_metrics


def read_predictions(path, class_names):
    truth, probabilities, plate_ids, predicted = [], [], [], []
    fields = ["p_" + name for name in class_names]
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in ["plate_id", "truth", "prediction"] + fields if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("prediction CSV is missing columns: " + ", ".join(missing))
        for row in reader:
            plate_ids.append(row["plate_id"])
            labels = [name for name in row["truth"].split(";") if name]
            truth.append([class_names.index(name) for name in labels])
            predicted.append([name for name in row["prediction"].split(";") if name])
            probabilities.append([float(row[name]) for name in fields])
    return plate_ids, truth, predicted, np.asarray(probabilities, dtype=np.float64)


def subset_metrics(truth, probabilities, indices, threshold, class_thresholds, class_names):
    selected_truth = [truth[index] for index in indices]
    selected_probs = probabilities[indices]
    return {
        "global": component_metrics(selected_truth, selected_probs, threshold, class_names=class_names),
        "per_class_thresholds": component_metrics(selected_truth, selected_probs,
                                                  class_thresholds=class_thresholds,
                                                  class_names=class_names),
    }


def describe_failures(plate_ids, truth, probabilities, class_names, threshold, limit=12):
    cases = []
    missed = Counter()
    extra = Counter()
    for index, labels in enumerate(truth):
        true_set = set(labels)
        scores = probabilities[index]
        selected = set(np.flatnonzero(scores >= threshold).tolist())
        # The CSV's own prediction is produced with per-class thresholds; recompute
        # the failures from the global threshold used for the headline metric.
        missing = sorted(true_set - selected)
        extra_labels = sorted(selected - true_set)
        for label in missing:
            missed[class_names[label]] += 1
        for label in extra_labels:
            extra[class_names[label]] += 1
        if (missing or extra_labels) and len(cases) < limit:
            top = np.argsort(-scores)[:4]
            cases.append({
                "plate_id": plate_ids[index],
                "truth": [class_names[value] for value in sorted(true_set)],
                "prediction": [class_names[value] for value in sorted(selected)],
                "missing": [class_names[value] for value in missing],
                "extra": [class_names[value] for value in extra_labels],
                "top_probabilities": [{"class_name": class_names[int(value)], "probability": float(scores[value])}
                                      for value in top],
            })
    return cases, missed, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="runs/plate_multilabel_v1/test_predictions.csv")
    parser.add_argument("--metrics", default="runs/plate_multilabel_v1/test_metrics.json")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output", default="runs/plate_multilabel_v1/strata_analysis.json")
    parser.add_argument("--markdown", default="runs/plate_multilabel_v1/strata_analysis.md")
    args = parser.parse_args()
    config = load_config(args.config)
    class_names = list(config["classes"])
    plate_ids, truth, predicted, probabilities = read_predictions(args.predictions, class_names)
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    threshold = float(metrics["global_threshold"])
    class_thresholds = [float(value) for value in metrics["class_thresholds"]]
    counts = sorted({len(labels) for labels in truth})
    strata = {}
    for count in counts:
        indices = np.asarray([index for index, labels in enumerate(truth) if len(labels) == count])
        strata[str(count)] = subset_metrics(truth, probabilities, indices, threshold,
                                            class_thresholds, class_names)
    all_indices = np.arange(len(truth))
    overall = subset_metrics(truth, probabilities, all_indices, threshold, class_thresholds, class_names)
    cases, missed, extra = describe_failures(plate_ids, truth, probabilities, class_names, threshold)
    result = {
        "scope": "Synthetic plates; not real canteen overlap accuracy",
        "source_predictions": args.predictions,
        "source_metrics": args.metrics,
        "global_threshold": threshold,
        "class_thresholds": class_thresholds,
        "plate_count": len(truth),
        "true_plate_size_counts": {str(count): sum(len(labels) == count for labels in truth)
                                   for count in counts},
        "overall": overall,
        "by_true_plate_size": strata,
        "most_missed_classes": missed.most_common(),
        "most_extra_classes": extra.most_common(),
        "failure_examples": cases,
    }
    baseline = metrics.get("single_label_baseline_on_same_plates")
    if baseline and "top1_in_plate" in baseline:
        predicted_count = len(truth)
        true_components = sum(len(labels) for labels in truth)
        baseline_tp = float(baseline["top1_in_plate"]) * predicted_count
        baseline_fp = predicted_count - baseline_tp
        baseline_fn = true_components - baseline_tp
        precision = baseline_tp / (baseline_tp + baseline_fp) if baseline_tp + baseline_fp else 0.0
        recall = baseline_tp / (baseline_tp + baseline_fn) if baseline_tp + baseline_fn else 0.0
        result["single_label_baseline_reference"] = {
            "source": "Aggregate top1_in_plate from test_metrics.json; per-plate baseline probabilities were not saved",
            "derivation": "Each plate contributes exactly one prediction: TP = top1_in_plate * plates, FP = plates - TP, FN = true_components - TP",
            "top1_in_plate": float(baseline["top1_in_plate"]),
            "component_true_positive": baseline_tp,
            "component_false_positive": baseline_fp,
            "component_false_negative": baseline_fn,
            "component_precision": precision,
            "component_recall": recall,
            "component_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "exact_match": 0.0 if all(len(labels) > 1 for labels in truth) else None,
        }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Synthetic mixed-plate failure analysis",
        "",
        "Scope: synthetic plates composed from single-dish Food-101 photographs. "
        "These are not real canteen overlap or occlusion accuracy numbers.",
        "",
        "Global threshold: " + str(threshold) + ". Plate counts: " +
        ", ".join(name + "-dish=" + str(value) for name, value in result["true_plate_size_counts"].items()) + ".",
        "",
        "| True dishes | Plates | Component F1 | Precision | Recall | Exact plate | Mean predicted parts |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for count in counts:
        item = strata[str(count)]["global"]
        lines.append("| " + str(count) + " | " + str(item["sample_count"]) + " | " +
                     f"{item['component_f1']:.4f} | {item['component_precision']:.4f} | "
                     f"{item['component_recall']:.4f} | {item['exact_match']:.4f} | "
                     f"{item['mean_predicted_parts']:.4f} |")
    lines.extend(["", "Most missed classes (global threshold): " +
                  ", ".join(name + " (" + str(value) + ")" for name, value in missed.most_common(6)) + ".",
                  "", "Most extra classes (global threshold): " +
                  ", ".join(name + " (" + str(value) + ")" for name, value in extra.most_common(6)) + ".",
                  "", "## Representative failures", ""])
    for case in cases[:8]:
        lines.append("- " + case["plate_id"] + ": true " + ", ".join(case["truth"]) +
                     "; predicted " + (", ".join(case["prediction"]) or "(none)") +
                     "; missing " + (", ".join(case["missing"]) or "-") +
                     "; extra " + (", ".join(case["extra"]) or "-") + ".")
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "markdown": args.markdown,
                      "strata": {key: value["global"]["component_f1"] for key, value in strata.items()},
                      "overall_f1": overall["global"]["component_f1"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
