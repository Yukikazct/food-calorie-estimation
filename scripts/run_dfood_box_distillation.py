"""Distill local Qwen geometry; compare with identical-photo real annotation supervision."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_open_dish_localization import generate_open
from compare_dish_localizers import geometry
from evaluate_dishseg_pilot import MATCH_IOU, match_boxes
from foodcal.open_food import OpenFoodRecognizer
from prepare_dfood_box_distillation import DATASET
from prepare_dish_localizer_expansion import OUTPUT, UniquePhotos
from prepare_dishseg_pilot import ROOT, SEED, digest_file, stable_key, write_json
from run_dish_localizer_expansion import COMPACT, load_frozen, predict
from train_dish_localizers import label_text


EXPANDED = ROOT / "runs/dish_localizer_expansion_v1"
START = EXPANDED / "expanded/weights/last.pt"
FINAL = ROOT / "data/processed/dish_localizer_final_audit_v1"
REPLAY = ROOT / "data/processed/dfood_tj_seg_localization_v1"
ARMS = ("old_only", "teacher_boxes", "real_boxes")
THRESHOLD = .40
GATE = {"fresh_recall_gain": .05, "fresh_precision_drop": .02, "old_f1_drop": .03}


def load_rows(dataset, manifest, expected):
    if digest_file(manifest) != expected:
        raise ValueError(f"Changed manifest: {manifest}")
    rows = json.loads(manifest.read_text())
    images = (row for group in rows.values() for row in group) if isinstance(rows, dict) else iter(rows)
    for row in images:
        if "path" in row and digest_file(dataset / row["path"]) != row["sha256"]:
            raise ValueError(f"Changed photo: {row['id']}")
    return rows


def paired_subset(rows, predictions):
    if [row["id"] for row in rows] != [row["id"] for row in predictions]:
        raise ValueError("Teacher outputs and training images do not align")
    kept, pseudo, rejected = [], {}, []
    for row, record in zip(rows, predictions, strict=True):
        boxes = record["predictions"]
        if record["error"] or not boxes:
            rejected.append(row["id"])
            continue
        for item in boxes:
            left, top, right, bottom = item["bbox"]
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("Teacher coordinates were not normalized by the existing parser")
        kept.append(row)
        pseudo[row["id"]] = [{"bbox": value["bbox"]} for value in boxes]
    return kept, pseudo, rejected


def write_training_layout(dataset, rows, validation):
    dataset.mkdir(parents=True)
    records = {}
    for split, entries in (("train", rows), ("val", validation)):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)
        records[split] = []
        for index, (base, row, labels) in enumerate(entries):
            name = f"{index:05d}"
            image = dataset / "images" / split / f"{name}.jpg"
            label = dataset / "labels" / split / f"{name}.txt"
            image.hardlink_to(base / row["path"])
            with label.open("x") as stream:
                stream.write(label_text(labels, True))
            records[split].append({"order": index, "source_name": row["source_name"], "source_sha256": row["source_sha256"],
                                   "image_sha256": row["sha256"], "label_sha256": digest_file(label), "boxes": len(labels)})
    write_json(dataset / "manifest.json", records)
    write_json(dataset / "data.yaml", {"path": str(dataset), "train": "images/train", "val": "images/val", "names": ["food"]})


def per_photo(rows, proposals, threshold):
    results = []
    for row, candidates in zip(rows, proposals, strict=True):
        chosen = [item for item in candidates if item["score"] >= threshold]
        results.append((len(match_boxes(chosen, row["objects"])), len(chosen), len(row["objects"])))
    return np.asarray(results, dtype=int).reshape(-1, 3)


def paired_f1_delta(before, after):
    if len(before) != len(after) or not len(before):
        raise ValueError("Paired estimates require the same nonempty set of photographs")

    def f1(totals):
        matches, predicted, truth = np.moveaxis(totals, -1, 0)
        return 2 * matches / (predicted + truth)

    samples = np.random.default_rng(SEED).integers(0, len(before), size=(3000, len(before)))
    deltas = f1(after[samples].sum(axis=1)) - f1(before[samples].sum(axis=1))
    return {"delta": float(f1(after.sum(axis=0)) - f1(before.sum(axis=0))),
            "percentile_95": np.quantile(deltas, [.025, .975]).tolist()}


def average_precision(rows, proposals):
    decisions, truth = [], 0
    for row, boxes in zip(rows, proposals, strict=True):
        matched = set(match_boxes(boxes, row["objects"]).values())
        decisions.extend((box["score"], index in matched) for index, box in enumerate(boxes))
        truth += len(row["objects"])
    if not decisions:
        return 0.0
    ordered = sorted(decisions, key=lambda entry: -entry[0])
    positives = np.cumsum([success for _, success in ordered])
    precision = positives / np.arange(1, len(positives) + 1)
    return float(np.mean([np.max(precision[positives / truth >= recall], initial=0) for recall in np.linspace(0, 1, 101)]))


def evaluate(rows, predictions, thresholds):
    sections = {"all": list(range(len(rows)))}
    sections.update({name: [index for index, row in enumerate(rows) if (len(row["objects"]) == 1) == single]
                     for name, single in (("single", True), ("multiple", False))})
    reports = {}
    for section, indices in sections.items():
        if not indices:
            continue
        selected = [rows[index] for index in indices]
        proposals = {name: [items[index] for index in indices] for name, items in predictions.items()}
        reports[section] = {name: geometry(selected, boxes, thresholds[name]) for name, boxes in proposals.items()}
        for name, boxes in proposals.items():
            if name != "web_teacher":
                reports[section][name]["ap50"] = average_precision(selected, boxes)
        changes = {}
        for name in ("old_only", "frozen", "real_boxes"):
            changes[name] = paired_f1_delta(per_photo(selected, proposals[name], thresholds[name]),
                                           per_photo(selected, proposals["teacher_boxes"], thresholds["teacher_boxes"]))
        reports[section]["paired_teacher_f1_delta"] = changes
    return reports


def decision(reports):
    fresh = reports["fresh"]["all"]
    candidate = fresh["teacher_boxes"]["localization"]
    supported = candidate["precision"] is not None and all(
        candidate["recall"] >= fresh[base]["localization"]["recall"] + GATE["fresh_recall_gain"]
        and candidate["precision"] >= (fresh[base]["localization"]["precision"] or 0.) - GATE["fresh_precision_drop"]
        and fresh["paired_teacher_f1_delta"][base]["percentile_95"][0] > 0
        for base in ("frozen", "old_only"))
    guardrail = all((reports[name]["all"]["teacher_boxes"]["localization"]["f1"] or 0.) >=
                    (reports[name]["all"]["frozen"]["localization"]["f1"] or 0.) - GATE["old_f1_drop"]
                    for name in ("dishseg_prefixed", "dishseg_numeric"))
    multiple = reports["fresh"]["multiple"]
    preserved_multiple = multiple["teacher_boxes"]["localization"]["recall"] >= multiple["frozen"]["localization"]["recall"]
    return {"passes_research_gate": bool(supported and guardrail and preserved_multiple), "fresh_gain": bool(supported),
            "old_source_guardrail": guardrail, "multi_recall_preserved": preserved_multiple, "deployed": False}


def run(dataset, output, device):
    data_protocol = json.loads((dataset / "protocol.json").read_text())
    parts = {role: load_rows(dataset, dataset / f"{role}.json", expected) for role, expected in data_protocol["manifests"].items()}
    old = load_frozen(OUTPUT)["train_and_dev"]
    locked = json.loads((EXPANDED / "locked.json").read_text())
    if digest_file(START) != locked["expanded_checkpoint_sha256"]:
        raise ValueError("Source detector weights changed")
    options = json.loads((COMPACT / "protocol.json").read_text())["common"]
    options.update(device=device, epochs=6, lr0=.0003, lrf=.20, nbs=options["batch"], warmup_epochs=0., val=False)
    recognizer = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    torch.set_num_threads(5)
    settings.update({key: False for key in ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "hub") if key in settings})
    thresholds = {**dict.fromkeys(("frozen", *ARMS), THRESHOLD), "web_teacher": 0.}
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "old_dataset_sha256": digest_file(OUTPUT / "protocol.json"), "student_start_sha256": digest_file(START),
               "training": options, "checkpoint": "last.pt", "common_thresholds": thresholds,
               "old_detector_locked_threshold": locked["thresholds"]["expanded_384"], "match_iou": MATCH_IOU,
               "torch": str(torch.__version__), "ultralytics": version("ultralytics"), "teacher": recognizer.metadata,
               "sources_sha256": {str(path.relative_to(ROOT)): digest_file(path) for path in (Path(__file__),
                   ROOT / "foodcal/open_food.py", ROOT / "scripts/audit_open_dish_localization.py")},
               "gate": GATE, "scope": "Research; class-free hard box distillation, no dish-name, soft confidence or mass targets",
               "policy": "Teacher gets only training images; empty/invalid outputs excluded from both mixed arms. No DFood annotations choose pseudo boxes."})
    directory = output / "teacher_train"
    directory.mkdir()
    exported = generate_open(directory, dataset, {"training": parts["training"]}, recognizer)
    mixed, pseudo, rejected = paired_subset(parts["training"], exported)
    if len(mixed) < 32:
        raise ValueError("Too few teacher-labeled photos for a matched experiment")
    references = UniquePhotos([*parts["reserved"], *parts["held_out"], *parts["training"]])
    eligible = [row for row in sorted(old, key=lambda row: stable_key(row["source_name"])) if row["split"] == "train"
                and references.add(row["source_name"], row["source_sha256"], int(row["dhash"], 16))]
    count = len(mixed)
    common = [(OUTPUT, row, row["objects"]) for row in eligible[:2 * count]]
    replace = [(OUTPUT, row, row["objects"]) for row in eligible[2 * count:3 * count]]
    validation = [(OUTPUT, row, row["objects"]) for row in old if row["split"] == "val"][:40]
    if len(common) != 2 * count or len(replace) != count or not validation:
        raise ValueError("Cannot form equal-sized controls")
    write_json(output / "teacher_quality_on_train.json", {"all": geometry(parts["training"], [item["predictions"] for item in exported]),
               "kept_instance_counts": dict(Counter(len(row["objects"]) for row in mixed)), "excluded": rejected,
               "scope": "Post-selection audit, not used to choose individual labels"})
    runs = {"old_only": replace, "teacher_boxes": [(dataset, row, pseudo[row["id"]]) for row in mixed],
            "real_boxes": [(dataset, row, row["objects"]) for row in mixed]}
    layouts = dataset / output.name
    for name, replacement in runs.items():
        write_training_layout(layouts / name, common + replacement, validation)
    write_json(output / "training_data.json", {"shared": len(common), "replaced": count, "validation": len(validation),
               "teacher_predictions_sha256": digest_file(directory / "open_predictions.jsonl"),
               "arms": {name: digest_file(layouts / name / "manifest.json") for name in runs}})
    for name in ARMS:
        print(f"Training {name}: {3 * count} photos", flush=True)
        model = YOLO(str(START))
        model.train(data=str(layouts / name / "data.yaml"), project=str(output), name=name, **options)
        del model
        if device == "mps":
            torch.mps.empty_cache()
    weights = {"frozen": START, **{name: output / name / "weights/last.pt" for name in ARMS}}
    write_json(output / "checkpoints.json", {name: digest_file(path) for name, path in weights.items()})
    final_protocol = json.loads((FINAL / "protocol.json").read_text())["strata"]
    old_checks = {f"dishseg_{name}": (FINAL, load_rows(FINAL, FINAL / f"{name}.json", item["sha256"]))
                  for name, item in final_protocol.items()}
    replay_protocol = json.loads((REPLAY / "protocol.json").read_text())
    prior = load_rows(REPLAY, REPLAY / "manifest.json", replay_protocol["manifest_sha256"])
    audits = {"fresh": (dataset, parts["held_out"]), "prior_external": (REPLAY, sum(prior.values(), [])), **old_checks}
    teacher_dir = output / "teacher_fresh"
    teacher_dir.mkdir()
    fresh_teacher = generate_open(teacher_dir, dataset, {"fresh": parts["held_out"]}, recognizer)
    del recognizer
    reports = {}
    for group, (folder, rows) in audits.items():
        begin = perf_counter()
        proposals = {name: list(predict(rows, folder, device, path, options["imgsz"])) for name, path in weights.items()}
        if group == "fresh":
            proposals["web_teacher"] = [record["predictions"] for record in fresh_teacher]
        reports[group] = evaluate(rows, proposals, thresholds)
        write_json(output / f"{group}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": proposals})
        print(group, {name: item["localization"] for name, item in reports[group]["all"].items() if "localization" in item},
              f"{perf_counter() - begin:.1f}s", flush=True)
    write_json(output / "metrics.json", {"reports": reports, "decision": decision(reports), "thresholds": thresholds})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dfood_box_distill_v1")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs")
    run(args.dataset.resolve(), output, args.device)
