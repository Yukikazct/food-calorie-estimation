"""Fit paired dish-occlusion controls and score only new real photos after fitting."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from evaluate_dishseg_pilot import CONFIDENCE, MATCH_IOU, match_boxes, score, yolo_predictions
from prepare_dishseg_overlap import ARMS, hard_pairs
from prepare_dishseg_pilot import ROOT, SEED, digest_file, write_json
from train_dishseg_pilot import CONTROLS, DATA, validate_data


PREPARED = ROOT / "data/processed/dishseg_overlap_v1"
START = ROOT / "runs/dishseg_pilot_v1/partial_color/weights/best.pt"
START_SHA = "313d3a63aca2f2094806b4310f5a1683758c207f3ab407f509b1e14158105aac"
MIN_GAIN = .05
MAX_DROP = .03


def validate_prepared(dataset):
    protocol, prior = validate_data()
    index = json.loads((dataset / "protocol.json").read_text())
    pair_path, validation_path = dataset / "pairs.json", dataset / "validation.json"
    if (protocol["manifest_sha256"] != index["base_manifest_sha256"]
            or digest_file(pair_path) != index["pairs_sha256"] or digest_file(validation_path) != index["validation_sha256"]):
        raise ValueError("Prepared manifests changed")
    pairs, valid = json.loads(pair_path.read_text()), json.loads(validation_path.read_text())
    train_ids = {row["id"] for row in prior if row["split"] == "train"}
    for row_id, item in pairs.items():
        if (row_id not in train_ids or item["donor"] not in train_ids
                or not .15 <= item["occluded_fraction"] <= .38
                or len({item["arms"][arm]["box_count"] for arm in ARMS}) != 1):
            raise ValueError(f"Invalid paired intervention: {row_id}")
    for arm in ARMS:
        folder = dataset / arm
        if digest_file(folder / "data.yaml") != index["configs"][arm]:
            raise ValueError("Training config changed")
        file_sets = defaultdict(set)
        for row in prior:
            split, row_id = row["split"], row["id"]
            if split == "val" and row["group"] != "yfd":
                continue
            image = folder / "images" / split / f"{row_id}.jpg"
            label = folder / "labels" / split / f"{row_id}.txt"
            asset = pairs[row_id]["arms"][arm] if row_id in pairs else {
                "image_sha256": row["sha256"], "label_sha256": digest_file(DATA / "labels" / split / label.name)}
            if digest_file(image) != asset["image_sha256"] or digest_file(label) != asset["label_sha256"]:
                raise ValueError(f"Prepared image or labels changed: {image}")
            file_sets[image.parent].add(image)
            file_sets[label.parent].add(label)
        for directory, expected in file_sets.items():
            if set(directory.iterdir()) != expected:
                raise ValueError(f"Unexpected dataset files in {directory}")
    names = {row["source_name"] for row in prior}
    dhashes = [int(row["dhash"], 16) for row in prior]
    for row in valid:
        dhash = int(row["dhash"], 16)
        if (row["source_name"] in names or row["group"] not in protocol["val_groups"]
                or any((dhash ^ other).bit_count() <= 5 for other in dhashes)
                or digest_file(dataset / row["path"]) != row["sha256"]
                or [list(pair) for pair in hard_pairs(row["objects"])] != row["hard_pairs"]):
            raise ValueError(f"Validation duplicate or inconsistent: {row['id']}")
        names.add(row["source_name"])
        dhashes.append(dhash)
    return index, valid


def metrics(rows, labels):
    report = score(rows, labels, by_class=True)
    found = total = 0
    for row in rows:
        targets = {index for pair in row["hard_pairs"] for index in pair}
        if targets:
            found += len(targets & match_boxes(row["predictions"], row["objects"]).keys())
            total += len(targets)
    report.update(hard_matched=found, hard_total=total, hard_recall=found / total if total else None)
    return report


def gate(reports):
    candidate = reports["overlap"]
    comparisons = {}
    for name in ("prior", "nonoverlap"):
        reference = reports[name]
        comparisons[name] = {
            "hard_recall_gain": candidate["hard_recall"] - reference["hard_recall"],
            "precision_gain": candidate["localization"]["precision"] - reference["localization"]["precision"],
            "named_f1_gain": candidate["named_only"]["f1"] - reference["named_only"]["f1"]}
    passed = candidate["hard_total"] >= 30 and all(values["hard_recall_gain"] >= MIN_GAIN
        and values["precision_gain"] >= -MAX_DROP and values["named_f1_gain"] >= -MAX_DROP for values in comparisons.values())
    return {"passed": passed, "comparisons": comparisons, "deployed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/dishseg_overlap_v1")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs")
    protocol, rows = validate_prepared(PREPARED)
    prior_training = json.loads((START.parents[2] / "protocol.json").read_text())
    if digest_file(START) != START_SHA or prior_training["manifest_sha256"] != protocol["base_manifest_sha256"]:
        raise ValueError("Prior checkpoint source changed")
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    integrations = ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "neptune", "raytune", "hub")
    settings.update({name: False for name in integrations if name in settings})
    torch.set_num_threads(5)
    common = {**prior_training["common"], **CONTROLS["partial_color"], "epochs": 4, "patience": 4, "lr0": .00035,
              "val": False, "seed": SEED, "device": args.device}
    write_json(output / "protocol.json", {"prepared_protocol_sha256": digest_file(PREPARED / "protocol.json"),
               "starting_weights_sha256": START_SHA, "runner_sha256": digest_file(Path(__file__)), "common": common,
               "arms": ARMS, "checkpoint_selection": "fixed epoch 4 last.pt; no selection on fresh validation",
               "iou": MATCH_IOU, "confidence": CONFIDENCE,
               "gate": {"meaningful_boxes_min": 30, "recall_gain_min_vs_each": MIN_GAIN,
                        "precision_or_named_f1_drop_max": MAX_DROP}})
    checkpoints = {"prior": START}
    for arm in ARMS:
        print(f"TRAIN {arm}", flush=True)
        model = YOLO(str(START))
        model.train(data=str(PREPARED / arm / "data.yaml"), project=str(output), name=arm, **common)
        checkpoints[arm] = output / arm / "weights/last.pt"
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    write_json(output / "checkpoints.json", {arm: digest_file(path) for arm, path in checkpoints.items()})
    results = {}
    for arm, checkpoint in checkpoints.items():
        print(f"EVALUATE {arm}", flush=True)
        scored = []
        predictions = yolo_predictions(rows, PREPARED, args.device, checkpoint)
        with (output / f"predictions_{arm}.jsonl").open("x", encoding="utf-8") as stream:
            for row, regions in zip(rows, predictions, strict=True):
                item = {**row, "predictions": regions}
                scored.append(item)
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        results[arm] = metrics(scored, protocol["labels"])
        results[arm]["groups"] = {group: metrics([row for row in scored if row["group"] == group], protocol["labels"])
                                  for group in sorted(protocol["real_validation_groups"])}
    write_json(output / "metrics.json", {"arms": results, "gate": gate(results)})


if __name__ == "__main__":
    main()
