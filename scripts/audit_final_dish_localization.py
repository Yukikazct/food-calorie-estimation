"""Recheck frozen contour and web models on new photos, without threshold tuning."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from time import perf_counter

from audit_open_dish_localization import generate_open
from compare_dish_localizers import GATE, compare, geometry
from evaluate_dishseg_pilot import MATCH_IOU, grounding_predictions, yolo_predictions
from foodcal.open_food import OpenFoodRecognizer
from prepare_dish_localizer_expansion import (BLIND_BYTES, BLIND_OFFSETS, OUTPUT, TRAIN_OFFSETS, UniquePhotos,
                                            collect_history, select, verified_ranges)
from prepare_dishseg_pilot import ANNOTATIONS_SHA, RANGE_BYTES, ROOT, SOURCE, digest_file, stable_key, write_json
from run_dish_localizer_expansion import AUDIT_NAMES, load_frozen
from run_dish_mask_localizer import infer_regions
from run_dishseg_overlap import START, START_SHA
from train_dish_localizers import validate_data


OFFSETS = (436207616, 1509949440, 1778384896, 2852126720, 3388997632, 4194304000, 4999610368, 6610227200, 7683964928)
SAMPLE = 72
SEG_RUN = ROOT / "runs/dish_localizer_masks_verified_v1"
SEG_WEIGHTS = ROOT / "runs/dish_localizer_masks_v1/segmentation/weights/last.pt"


def prepare(output):
    used_intervals = [(offset, RANGE_BYTES) for offset in TRAIN_OFFSETS] + [(offset, BLIND_BYTES) for offset in BLIND_OFFSETS]
    if any(start < offset + size and offset < start + BLIND_BYTES for start in OFFSETS for offset, size in used_intervals):
        raise ValueError("New source bytes overlap earlier experiment ranges")
    pilot, base = validate_data()
    history, earlier = collect_history(pilot, base)
    for rows in load_frozen(OUTPUT).values():
        history.extend(rows)
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source annotations changed")
    data = json.loads(annotation_path.read_text())
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if {item["file_name"] for item in data["images"]} != official_train or official_train & official_test:
        raise ValueError("Official split changed")
    annotations = defaultdict(list)
    for annotation in data["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    names = {item["id"]: item["name"] for item in data["categories"]}
    archives = list(verified_ranges(OFFSETS, BLIND_BYTES))
    output.mkdir()
    for name in AUDIT_NAMES:
        (output / name).mkdir()
    candidates = select(output, pilot, data["images"], annotations, names, UniquePhotos(history), archives, AUDIT_NAMES)
    summaries = {}
    for name in AUDIT_NAMES:
        if len(candidates[name]) < SAMPLE:
            raise ValueError(f"Not enough novel photos: {name}")
        rows = sorted(candidates[name], key=lambda row: stable_key(row["source_name"]))[:SAMPLE]
        write_json(output / f"{name}.json", rows)
        summaries[name] = {"eligible": len(candidates[name]), "selected": len(rows), "sha256": digest_file(output / f"{name}.json")}
    write_json(output / "protocol.json", {"expansion_protocol_sha256": digest_file(OUTPUT / "protocol.json"),
               "pilot_sha256": pilot["manifest_sha256"], "prior_manifests": earlier, "annotation_sha256": ANNOTATIONS_SHA,
               "ranges": [item for _, item in archives], "strata": summaries, "script_sha256": digest_file(Path(__file__)),
               "selection": "Stable seeded filename hashes, before any new inference; official train only"})
    print(summaries, flush=True)


def score(dataset, output):
    index = json.loads((dataset / "protocol.json").read_text())
    parts = {}
    for name in AUDIT_NAMES:
        manifest = dataset / f"{name}.json"
        if digest_file(manifest) != index["strata"][name]["sha256"]:
            raise ValueError(f"Changed audit manifest: {name}")
        parts[name] = json.loads(manifest.read_text())
        if any(digest_file(dataset / row["path"]) != row["sha256"] for row in parts[name]):
            raise ValueError(f"Changed audit photo: {name}")
    locked = json.loads((SEG_RUN / "locked.json").read_text())
    seg_cut = locked["selected"]["threshold"]
    if digest_file(SEG_WEIGHTS) != locked["checkpoint_sha256"] or digest_file(START) != START_SHA:
        raise ValueError("A frozen model changed")
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(5)
    grounding = ROOT / "models/grounding-dino-tiny"
    recognizer = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "script_sha256": digest_file(Path(__file__)), "mask_protocol_sha256": digest_file(SEG_RUN / "locked.json"),
               "mask_checkpoint_sha256": locked["checkpoint_sha256"], "mask_threshold": seg_cut, "original_checkpoint_sha256": START_SHA,
               "grounding_assets": {item.name: digest_file(item) for item in grounding.iterdir() if item.is_file()},
               "grounding_prompt": "food", "open": recognizer.metadata, "open_script_sha256": digest_file(ROOT / "foodcal/open_food.py"),
               "match_iou": MATCH_IOU, "gate_vs_original_and_web": GATE})
    records = generate_open(output, dataset, parts, recognizer)
    del recognizer
    model = YOLO(str(SEG_WEIGHTS))
    results = {}
    for name in AUDIT_NAMES:
        rows = parts[name]
        vlm = [record for record in records if record["stratum"] == name]
        if [record["id"] for record in vlm] != [row["id"] for row in rows]:
            raise ValueError("Open predictions no longer align")
        jobs = {"original": yolo_predictions(rows, dataset, "mps", START),
                "mask_model": (boxes for boxes, _ in infer_regions(rows, dataset, model, "mps", False)),
                "grounding": grounding_predictions(rows, dataset, "mps")}
        predictions, seconds = {"web_open": [record["predictions"] for record in vlm]}, {"web_open": sum(record["seconds"] for record in vlm)}
        for method, job in jobs.items():
            start = perf_counter()
            predictions[method] = list(job)
            seconds[method] = perf_counter() - start
            torch.mps.empty_cache()
        results[name] = {"reports": {method: geometry(rows, proposals, seg_cut if method == "mask_model" else 0.)
                                     for method, proposals in predictions.items()},
                         "seconds": seconds, "open_errors": [row["id"] for row in vlm if row["error"]]}
        write_json(output / f"{name}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": predictions})
        print(name, results[name], flush=True)
    reference = lambda method: {name: item["reports"][method] for name, item in results.items()}
    write_json(output / "metrics.json", {"strata": results, "mask_threshold": seg_cut,
               "mask_vs_original": compare(reference("original"), reference("mask_model")),
               "mask_vs_web": compare(reference("web_open"), reference("mask_model")),
               "grounding_vs_web": compare(reference("web_open"), reference("grounding"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, output = args.data_output.resolve(), args.output.resolve()
    if dataset.exists() or output.exists() or not dataset.is_relative_to(ROOT / "data/processed") or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use new directories under data/processed and runs")
    prepare(dataset)
    score(dataset, output)
