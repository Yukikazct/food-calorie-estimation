"""Compare two fixed budgets for replacing noisy Qwen boxes with released training labels."""
import argparse
import json
import os
from pathlib import Path

from audit_external_dfood_localization import dishseg_history
from compare_dish_localizers import geometry
from prepare_dfood_box_distillation import DATASET, PROCESSED, RAW, checked_index, read_external
from prepare_dish_localizer_expansion import UniquePhotos
from prepare_dishseg_pilot import ROOT, digest_file, stable_key, write_json
from run_dfood_box_distillation import START, paired_f1_delta, per_photo
from run_dish_localizer_expansion import predict


PARENT = ROOT / "runs/dfood_box_distill_v1"
SAMPLE = PROCESSED / "dfood_tj_seg_review_holdout_v1/sample.json"
POLICIES = ("seeded_review", "crowded_review")
SKIP, SAMPLE_SIZE, BUDGET = 264, 72, 36


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    if digest_file(path) != expected:
        raise ValueError(f"Input digest mismatch: {path}")


def train(output, dataset):
    protocol = read(PARENT / "protocol.json")
    inputs = read(PARENT / "training_data.json")
    verify(START, protocol["student_start_sha256"])
    verify(DATASET / "protocol.json", protocol["dataset_sha256"])
    teacher_file = PARENT / "teacher_train/open_predictions.jsonl"
    verify(teacher_file, inputs["teacher_predictions_sha256"])
    predictions = [json.loads(line) for line in teacher_file.read_text().splitlines()]
    verify(DATASET / "training.json", read(DATASET / "protocol.json")["manifests"]["training"])
    rows = read(DATASET / "training.json")
    if [r["id"] for r in rows] != [p["id"] for p in predictions] or any(p["error"] or not p["predictions"] for p in predictions):
        raise ValueError("Expected complete, aligned teacher labels")
    ranked = sorted(predictions, key=lambda p: stable_key(p["id"]))
    review = {"seeded_review": ranked[:BUDGET],
              "crowded_review": sorted(ranked, key=lambda p: -len(p["predictions"]))[:BUDGET]}
    selected = {name: [row["id"] for row in values] for name, values in review.items()}
    options = protocol["training"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", {"parent_protocol": digest_file(PARENT / "protocol.json"), "training": options,
               "teacher_sha256": digest_file(teacher_file), "selected_training_ids": selected, "script_sha256": digest_file(Path(__file__)),
               "holdout_slice": [SKIP, SAMPLE_SIZE], "threshold": protocol["common_thresholds"]["teacher_boxes"],
               "primary": "Multi-instance recall, same fixed threshold; also report precision, strong-overlap recall and paired F1.",
               "selection": "One quarter of the training photos; seeded hash or largest teacher box count with seeded tie breaks. Replace all boxes on each selected photo with published instance boxes."})
    layouts = DATASET / PARENT.name
    manifests = {}
    for name in ("real_boxes", "teacher_boxes"):
        path = layouts / name / "manifest.json"
        verify(path, inputs["arms"][name])
        manifests[name] = read(path)
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    torch.set_num_threads(5)
    settings.update({key: False for key in ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "hub") if key in settings})
    for name in POLICIES:
        chosen = set(selected[name])
        base = dataset / name
        material = {}
        for split in ("train", "val"):
            material[split] = []
            (base / "images" / split).mkdir(parents=True)
            (base / "labels" / split).mkdir(parents=True)
            for i, (pseudo, real) in enumerate(zip(manifests["teacher_boxes"][split], manifests["real_boxes"][split], strict=True)):
                if any(pseudo[key] != real[key] for key in ("source_name", "image_sha256", "source_sha256", "order")):
                    raise ValueError("Unpaired image or order")
                external = split == "train" and i >= inputs["shared"]
                row = rows[i - inputs["shared"]] if external else None
                if row and row["source_sha256"] != pseudo["source_sha256"]:
                    raise ValueError("Training photo order changed")
                arm = "real_boxes" if row and row["id"] in chosen else "teacher_boxes"
                record = manifests[arm][split][i]
                material[split].append(dict(record, label_source=arm))
                for folder, suffix, key in (("images", "jpg", "image_sha256"), ("labels", "txt", "label_sha256")):
                    relative = Path(folder) / split / f"{i:05d}.{suffix}"
                    source = layouts / arm / relative
                    verify(source, record[key])
                    (base / relative).hardlink_to(source)
        write_json(base / "manifest.json", material)
        write_json(base / "data.yaml", {"path": str(base), "train": "images/train", "val": "images/val", "names": ["food"]})
        model = YOLO(str(START))
        model.train(data=str(base / "data.yaml"), project=str(output), name=name, **options)
        del model
        if options["device"] == "mps":
            torch.mps.empty_cache()
    write_json(output / "checkpoints.json", {name: digest_file(output / name / "weights/last.pt") for name in POLICIES})


def audit(output, dataset):
    protocol = read(output / "protocol.json")
    verify(PARENT / "protocol.json", protocol["parent_protocol"])
    data_protocol = read(DATASET / "protocol.json")
    verify(DATASET / "protocol.json", read(PARENT / "protocol.json")["dataset_sha256"])
    history = dishseg_history()
    seen = set()
    for role, expected in data_protocol["manifests"].items():
        path = DATASET / f"{role}.json"
        verify(path, expected)
        rows = read(path)
        history.extend(rows)
        seen.update(row["id"] for row in rows)
    checked_index(SAMPLE, SKIP, SAMPLE_SIZE, seen)
    prior = read(PARENT / "checkpoints.json")
    weights = {arm: PARENT / arm / "weights/last.pt" for arm in ("teacher_boxes", "real_boxes")}
    weights.update({arm: output / arm / "weights/last.pt" for arm in POLICIES})
    expected = {**prior, **read(output / "checkpoints.json")}
    for name, path in weights.items():
        verify(path, expected[name])
    rejected = []
    (dataset / "images/held_out").mkdir(parents=True)
    rows = list(read_external(RAW, SAMPLE, "held_out", dataset, UniquePhotos(history), rejected))
    write_json(dataset / "held_out.json", rows)
    write_json(dataset / "audit_source.json", {"sample_sha256": digest_file(SAMPLE), "rejected": rejected,
               "manifest_sha256": digest_file(dataset / "held_out.json")})
    predictions = {}
    options = protocol["training"]
    for name, path in weights.items():
        predictions[name] = list(predict(rows, dataset, options["device"], path, options["imgsz"]))
    write_json(output / "predictions.json", {"ids": [row["id"] for row in rows], "methods": predictions})
    report = {}
    threshold = protocol["threshold"]
    for group in ("all", "single", "multiple"):
        ids = [i for i, row in enumerate(rows) if group == "all" or (len(row["objects"]) == 1) == (group == "single")]
        if not ids:
            continue
        subset = [rows[i] for i in ids]
        scores = {}
        report[group] = {}
        for name, boxes in predictions.items():
            proposals = [boxes[i] for i in ids]
            report[group][name] = geometry(subset, proposals, threshold)
            scores[name] = per_photo(subset, proposals, threshold)
        report[group]["crowded_minus_seeded_f1"] = paired_f1_delta(scores["seeded_review"], scores["crowded_review"])
    write_json(output / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "audit"))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dfood_box_review_v1")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / "runs":
        parser.error("Choose a run directory directly under runs/")
    (train if args.phase == "train" else audit)(output, PROCESSED / output.name)
