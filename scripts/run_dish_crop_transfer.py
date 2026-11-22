"""Measure which dish-name errors remain after improving localization."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch

from compare_dish_localizers import compare as geometry_gate, geometry
from evaluate_dishseg_pilot import MATCH_IOU, grounding_predictions
from prepare_dish_localizer_expansion import OUTPUT
from run_dish_localizer_expansion import AUDIT_NAMES, load_frozen
from train_dish_crop_growth import load_previous
from train_dish_crops import (EPOCHS, ROOT, THRESHOLDS, WEIGHTS, WEIGHTS_SHA, cache_crops, digest_file, evaluate_boxes,
                             fit, frozen_predictions, infer, resolve_device, validate_data, write_json)


CROP_ARM = "frozen_plain"
NAME_GATE = {"f1_gain": .05, "max_precision_drop": .03, "max_extra_false_names": 0}


def remap(rows, labels):
    index = {name: label for label, name in enumerate(labels)}
    other = len(labels) - 1
    return [dict(row, objects=[dict(item, class_id=index.get(item["source_label"], other)) for item in row["objects"]])
            for row in rows]


def attach(rows, predictions, other):
    return [dict(row, predictions=[dict(box, class_id=other) for box in proposal])
            for row, proposal in zip(rows, predictions, strict=True)]


def crop_metrics(rows, scores, labels, threshold):
    return evaluate_boxes(rows, scores, labels, "replace", threshold)


def change(before, after):
    old, new = before["named_all_boxes"], after["named_all_boxes"]
    f1 = (new["f1"] or 0.) - (old["f1"] or 0.)
    precision = (new["precision"] or 0.) - (old["precision"] or 0.)
    false_names = sum(after["other_errors"][key] - before["other_errors"][key] for key in ("named", "named_on_unmatched"))
    return {"f1_gain": f1, "precision_delta": precision, "extra_false_names": false_names,
            "passed": (f1 >= NAME_GATE["f1_gain"] and precision >= -NAME_GATE["max_precision_drop"]
                       and false_names <= NAME_GATE["max_extra_false_names"])}


def calibrate(rows, predictions, labels, baseline):
    options = []
    for threshold in THRESHOLDS:
        report = crop_metrics(rows, predictions, labels, threshold)
        options.append({"threshold": threshold, "report": report, "change": change(baseline, report)})
    best = max(options, key=lambda item: (item["change"]["passed"], item["change"]["precision_delta"] >= -.03,
                                         item["change"]["extra_false_names"] <= 0, item["change"]["f1_gain"], item["threshold"]))
    return best, options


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
    pilot, _ = validate_data()
    labels = pilot["labels"]
    parts = {name: remap(rows, labels) for name, rows in parts.items()}
    training = [row for row in parts["train_and_dev"] if row["split"] == "train"]
    development = [row for row in parts["train_and_dev"] if row["split"] == "val"]
    device = resolve_device(args.device)
    torch.set_num_threads(5)
    compact, (rule, compact_threshold), compact_sha = load_previous(labels, device)
    if rule != "replace" or digest_file(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Compact classifier policy or initialization changed")
    output.mkdir()
    grounding = ROOT / "models/grounding-dino-tiny"
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "script_sha256": digest_file(Path(__file__)), "training_recipe_sha256": digest_file(Path(fit.__code__.co_filename)),
               "labels": labels, "device": str(device), "compact_checkpoint_sha256": compact_sha,
               "compact_threshold": compact_threshold, "initialization_sha256": WEIGHTS_SHA,
               "grounding_assets": {item.name: digest_file(item) for item in sorted(grounding.iterdir()) if item.is_file()},
               "prompt": "food", "epochs": EPOCHS, "arm": CROP_ARM, "threshold_grid": THRESHOLDS,
               "training_photos": len(training), "training_crops": Counter(labels[item["class_id"]]
               for row in training for item in row["objects"]), "match_iou": MATCH_IOU, "gate": NAME_GATE,
               "scope": "Same eight concrete classes; true-box diagnostic does not count as end-to-end performance"})
    crops, classes = cache_crops(training, dataset, "objects")
    expanded, history = fit(crops, classes, labels, CROP_ARM, device)
    del crops, classes
    checkpoint = output / "expanded_crops.pt"
    torch.save({"labels": labels, "weights": expanded.cpu().state_dict()}, checkpoint)
    expanded.to(device)
    if args.device == "mps":
        torch.mps.empty_cache()
    other = len(labels) - 1
    dev_proposals = list(grounding_predictions(development, dataset, args.device))
    dev_rows = attach(development, dev_proposals, other)
    dev_crops, _ = cache_crops(dev_rows, dataset, "predictions")
    baseline = crop_metrics(dev_rows, infer(compact, dev_crops, device), labels, compact_threshold)
    selected, grid = calibrate(dev_rows, infer(expanded, dev_crops, device), labels, baseline)
    write_json(output / "development.json", {"compact": baseline, "selected": selected, "grid": grid,
               "expanded_checkpoint_sha256": digest_file(checkpoint), "loss": history})
    print(f"Locked classifier threshold: {selected['threshold']}", flush=True)
    naming, localization = {}, {}
    for name in AUDIT_NAMES:
        rows = parts[name]
        start = perf_counter()
        grounding_proposals = list(grounding_predictions(rows, dataset, args.device))
        grounding_seconds = perf_counter() - start
        ground = attach(rows, grounding_proposals, other)
        original = frozen_predictions(rows, dataset, device, output)
        oracle = attach(rows, [[dict(item, score=1.) for item in row["objects"]] for row in rows], other)
        reports = {"original_detector": evaluate_boxes(original, None, labels)}
        for kind, boxes in (("original", original), ("grounding", ground), ("oracle", oracle)):
            inputs, _ = cache_crops(boxes, dataset, "predictions")
            first, second = infer(compact, inputs, device), infer(expanded, inputs, device)
            reports[f"{kind}_compact"] = crop_metrics(boxes, first, labels, compact_threshold)
            reports[f"{kind}_expanded"] = crop_metrics(boxes, second, labels, selected["threshold"])
            torch.save({"compact": first, "expanded": second}, output / f"{name}_{kind}_scores.pt")
        gate = change(reports["grounding_compact"], reports["grounding_expanded"])
        naming[name] = {"reports": reports, "classifier_change_on_grounding_boxes": gate}
        localization[name] = {"original": geometry(rows, [row["predictions"] for row in original]),
                              "grounding": geometry(rows, grounding_proposals), "grounding_seconds": grounding_seconds}
        write_json(output / f"{name}_boxes.json", {"ids": [row["id"] for row in rows],
                   "grounding": grounding_proposals, "original": [row["predictions"] for row in original]})
        print(f"{name}: {gate}", flush=True)
    comparison = geometry_gate({name: report["original"] for name, report in localization.items()},
                               {name: report["grounding"] for name, report in localization.items()})
    write_json(output / "metrics.json", {"naming": naming, "localization": localization, "localization_gate": comparison,
               "naming_passed_both": all(item["classifier_change_on_grounding_boxes"]["passed"] for item in naming.values())})
    print(f"Localization gate: {comparison}", flush=True)


if __name__ == "__main__":
    main()
