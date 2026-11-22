"""Score the validation-selected mass model once on the frozen FPB holdout."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from statistics import median

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.context_mass import load_checkpoint
from foodcal.detection import intersection_over_union
from foodcal.runtime import file_sha256
from scripts.train_context_mass import WeighedInstances, metrics, write_json


def overlap_strata(rows):
    by_image = defaultdict(list)
    for index, row in enumerate(rows):
        by_image[row["image_path"]].append(index)

    strata = [None] * len(rows)
    for image_indices in by_image.values():
        for index in image_indices:
            max_iou = max((intersection_over_union(rows[index]["bbox"], rows[other]["bbox"])
                           for other in image_indices if other != index), default=0.)
            group = ("single_box" if len(image_indices) == 1 else
                     "overlapping_boxes" if max_iou > 0 else "nonoverlapping_box_in_multi_box_image")
            strata[index] = (group, max_iou)
    return strata


def training_medians(rows):
    by_class = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            by_class[row["source_class"]].append(row["measured_grams"])
    overall = float(median(value for values in by_class.values() for value in values))
    return overall, {label: float(median(values)) for label, values in by_class.items() if len(values) >= 3}


def summarize(rows, strata, predictions):
    by_group = {"all": list(range(len(rows)))}
    for index, (group, _) in enumerate(strata):
        by_group.setdefault(group, []).append(index)
    report = {}
    for group, indices in by_group.items():
        selected = [rows[index] for index in indices]
        truth = [row["measured_grams"] for row in selected]
        report[group] = {
            "instances": len(selected),
            "images": len({row["image_path"] for row in selected}),
            "capture_groups": len({row["physical_group_id"] for row in selected}),
            "metrics": {name: metrics([values[index] for index in indices], truth, selected)
                        for name, values in predictions.items()},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/context_mass_v2")
    parser.add_argument("--manifest", default="data/processed/fpb_instance_mass_v3/records.jsonl")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    run, manifest = (ROOT / args.run).resolve(), (ROOT / args.manifest).resolve()
    output = run / "evaluation"
    if not run.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Use a training run under runs with no prior evaluation; preserve existing evidence")

    checkpoint = run / "best.pt"
    paths = {"model": ROOT / "foodcal/context_mass.py", "trainer": ROOT / "scripts/train_context_mass.py",
             "evaluator": Path(__file__), "manifest": manifest, "data_protocol": manifest.with_name("protocol.json"),
             "data_verification": manifest.with_name("independent_verification.json"), "checkpoint": checkpoint,
             "training_protocol": run / "protocol.json", "selection": run / "selection.json",
             "baselines": run / "baselines.json"}
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    selection = json.loads(paths["selection"].read_text())
    training = json.loads(paths["training_protocol"].read_text())
    audit = json.loads(paths["data_verification"].read_text())
    if (selection["checkpoint_sha256"] != hashes["checkpoint"] or selection["test_used_for_selection"] is not False
            or selection["deployed"] is not False or selection["validation_gate_passed"] is not True
            or training["manifest_sha256"] != hashes["manifest"]
            or training["data_protocol_sha256"] != hashes["data_protocol"]
            or training["test_used_for_selection"] is not False
            or training["code_sha256"] != {name: hashes[name] for name in ("model", "trainer")}
            or audit["manifest_sha256"] != hashes["manifest"] or audit["passed"] is not True
            or audit["official_test_images_used"] is not False):
        raise ValueError("Frozen validation selection, training implementation or verified data changed")

    torch.set_num_threads(4)
    model, metadata = load_checkpoint(checkpoint, args.device)
    if (metadata["manifest_sha256"] != hashes["manifest"] or metadata["protocol_sha256"] != hashes["training_protocol"]
            or metadata["validation"] != selection["selected"]["validation"]
            or metadata["usage_status"] != "research_not_deployed"):
        raise ValueError("Checkpoint does not match the frozen validation selection")

    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    test_rows = [row for row in rows if row["split"] == "test"]
    if len(test_rows) != audit["split_instances"]["test"] or not test_rows:
        raise ValueError("Missing audited held-out instances")
    overall, by_class = training_medians(rows)
    baseline = json.loads(paths["baselines"].read_text())
    if (overall != baseline["global_train_median"] or by_class != baseline["train_class_medians"]
            or baseline["validation"] != metadata["validation_baselines"]):
        raise ValueError("Baselines do not match the frozen training-only medians")

    output.mkdir()
    write_json(output / "protocol.json", {
        "assets_sha256": hashes, "device": args.device,
        "scope": "Frozen capture-group holdout from upstream FPB train; annotated boxes and measured grams, not detector output",
        "overlap": "Same-image ground-truth boxes with any positive-area intersection; a geometric proxy, not physical occlusion",
        "baseline": "Train-only global median and oracle known-class median (global fallback if fewer than three train instances)",
        "policy": "Report all and overlap strata without fitting, tuning, adjusting validation selection, or deploying",
    })

    predictions = {"frozen_model": [], "global_median": [overall] * len(test_rows),
                   "oracle_known_class_median": [by_class.get(row["source_class"], overall) for row in test_rows]}
    loader = DataLoader(WeighedInstances(test_rows), batch_size=training["feature_batch_size"], shuffle=False)
    with torch.inference_mode():
        for whole, crops, geometry in loader:
            grams = model(whole.to(args.device), crops.to(args.device), geometry.to(args.device))
            predictions["frozen_model"].extend(grams.cpu().tolist())
    strata = overlap_strata(test_rows)
    report = summarize(test_rows, strata, predictions)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("instance_id", "image_path", "capture_group", "source_class", "stratum", "max_box_iou",
                         "measured_grams", *predictions))
        for index, (row, (group, max_iou)) in enumerate(zip(test_rows, strata)):
            writer.writerow((row["instance_id"], row["image_path"], row["physical_group_id"], row["source_class"],
                             group, max_iou, row["measured_grams"], *(values[index] for values in predictions.values())))
    write_json(output / "metrics.json", report)
    print(json.dumps({group: {"instances": values["instances"],
                              "mae_grams": {name: summary["mae_grams"] for name, summary in values["metrics"].items()}}
                      for group, values in report.items()}, indent=2))


if __name__ == "__main__":
    main()
