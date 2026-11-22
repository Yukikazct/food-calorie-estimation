"""Fixed validation pilot: SAHI-style inference on mixed plates and real FPB boxes."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps
import torch

from foodcal.detection import FoodDetector, PROMPTS, intersection_over_union
from foodcal.plates import read_specs
from foodcal.runtime import file_sha256
from scripts.detect_food_sliced import (CONSENSUS_IOU, EDGE_MARGIN, METHODS, SINGLE_VIEW_SCORE,
                                        TILE_FRACTION, TILE_SCORE, detect)
from scripts.train_context_mass import write_json

PLATES = ROOT / "runs/plate_benchmark_v1"
FOOD101 = ROOT / "data/processed/food101_10/manifest.csv"
FPB = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
MODEL = ROOT / "models/grounding-dino-tiny"
REAL_PROMPTS = {"food": "food"}


def order_key(value):
    return sha256(f"sliced_food_pilot_v1:{value}".encode()).hexdigest()


def synthetic_cases():
    specs = read_specs(PLATES / "specs/val.csv")
    plate_protocol = json.loads((PLATES / "protocol.json").read_text())
    if file_sha256(FOOD101) != plate_protocol["manifest_sha256"] or plate_protocol["classes"] != list(PROMPTS):
        raise ValueError("Food-101 plate sources changed")
    with FOOD101.open(newline="", encoding="utf-8") as stream:
        sources = {row["sample_id"]: row for row in csv.DictReader(stream)
                   if row["split"] == "val" and row["source_split"] == "train"}
    cases, used = [], set()
    for layout in ("blobs", "split"):
        matching = [spec for spec in specs if spec["layout"] == layout]
        chosen = 0
        for spec in sorted(matching, key=lambda row: order_key(row["plate_id"])):
            if spec["split"] != "val" or not spec["plate_id"].startswith("val_"):
                raise ValueError("Unexpected test or training plate")
            rows = [sources[sample_id] for sample_id in spec["sample_ids"]]
            labels = [list(PROMPTS)[index] for index in spec["labels"]]
            if [row["class_name"] for row in rows] != labels:
                raise ValueError("Plate labels disagree with frozen validation source")
            hashes = {row["sha256"] for row in rows}
            if used & hashes or len(hashes) != len(rows):
                continue
            used.update(hashes)
            path = PLATES / "images/val" / f"{spec['plate_id']}.jpg"
            cases.append({"id": spec["plate_id"], "cohort": f"synthetic_{layout}", "path": str(path.relative_to(ROOT)),
                          "sha256": file_sha256(path), "source_sha256": sorted(hashes), "labels": labels})
            chosen += 1
            if chosen == 12:
                break
        if chosen != 12:
            raise ValueError("Insufficient disjoint validation plates")
    for label in PROMPTS:
        row = min((row for row in sources.values() if row["class_name"] == label and row["sha256"] not in used),
                  key=lambda row: order_key(row["sample_id"]))
        path = (FOOD101.parent / row["image_path"]).resolve()
        cases.append({"id": row["sample_id"], "cohort": "single_source_control", "path": str(path.relative_to(ROOT)),
                      "sha256": row["sha256"], "source_sha256": [row["sha256"]], "labels": [label]})
        used.add(row["sha256"])
    return cases


def real_cases():
    audit = json.loads(FPB.with_name("independent_verification.json").read_text())
    if audit["passed"] is not True or audit["manifest_sha256"] != file_sha256(FPB):
        raise ValueError("Unverified real validation boxes")
    images = defaultdict(list)
    with FPB.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "val":
                images[row["image_path"]].append(row)
    groups = defaultdict(list)
    for rows in images.values():
        if len(rows) > 1:
            groups[rows[0]["physical_group_id"]].append(rows)
    cases = []
    for group, options in sorted(groups.items()):
        rows = min(options, key=lambda rows: order_key(rows[0]["image_path"]))
        boxes = [row["bbox"] for row in rows]
        cases.append({"id": group, "cohort": "fpb_real_multi_box", "path": rows[0]["image_path"],
                      "sha256": rows[0]["image_sha256"], "size": [rows[0]["width"], rows[0]["height"]],
                      "boxes": boxes, "overlap_flags": [any(index != other and intersection_over_union(box, target) > 0
                                                           for other, target in enumerate(boxes))
                                                       for index, box in enumerate(boxes)]})
    return cases


def matched_boxes(predictions, targets, threshold=.5):
    used = set()
    for region in sorted(predictions, key=lambda row: -row["detection_score"]):
        overlap, index = max(((intersection_over_union(region["bbox"], target), index)
                              for index, target in enumerate(targets) if index not in used), default=(0., -1))
        if overlap >= threshold:
            used.add(index)
    return used


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.


def score(cases):
    cohorts = {case["cohort"] for case in cases}
    report = {}
    for cohort in sorted(cohorts | {"synthetic_all"}):
        rows = [case for case in cases if case["cohort"] == cohort
                or cohort == "synthetic_all" and case["cohort"].startswith("synthetic_")]
        if not rows:
            continue
        report[cohort] = {}
        for method in METHODS:
            true = extra = missing = exact = overlap_found = overlap_total = 0
            timings = []
            for row in rows:
                prediction = row["predictions"][method]
                regions = prediction["regions"]
                timings.append(prediction["seconds"])
                if "boxes" in row:
                    matched = matched_boxes(regions, row["boxes"])
                    true += len(matched)
                    extra += len(regions) - len(matched)
                    missing += len(row["boxes"]) - len(matched)
                    overlap_total += sum(row["overlap_flags"])
                    overlap_found += sum(row["overlap_flags"][index] for index in matched)
                    exact += len(matched) == len(regions) == len(row["boxes"])
                else:
                    target = set(row["labels"])
                    chosen = {region["detected_class"] for region in regions}
                    true += len(target & chosen)
                    extra += len(chosen - target)
                    missing += len(target - chosen)
                    exact += target == chosen
            values = {"images": len(rows), "matched": true, "extra": extra, "missed": missing,
                      "precision": ratio(true, true + extra), "recall": ratio(true, true + missing),
                      "f1": ratio(2 * true, 2 * true + extra + missing), "exact": exact, "median_seconds": median(timings)}
            if "boxes" in rows[0]:
                values.update(overlap_box_total=overlap_total, overlap_box_matched=overlap_found,
                              overlap_recall=ratio(overlap_found, overlap_total))
            report[cohort][method] = values
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/food_slicing_v1")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    cases = synthetic_cases() + real_cases()
    for case in cases:
        if not case["sha256"] or file_sha256(ROOT / case["path"]) != case["sha256"]:
            raise ValueError("Frozen image bytes do not match: " + case["id"])
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {
        "device": args.device, "methods": METHODS, "cases": cases, "test_opened": False,
        "scope": "Synthetic source labels only; separate FPB class-agnostic real-box proxy, not real canteen accuracy",
        "food101_prompts": PROMPTS, "real_prompts": REAL_PROMPTS, "tile_fraction": TILE_FRACTION,
        "tile_score": TILE_SCORE, "single_view_score": SINGLE_VIEW_SCORE, "edge_margin": EDGE_MARGIN,
        "consensus_iou": CONSENSUS_IOU, "benchmark_box_match_iou": .5,
        "selection": "12/12 synthetic layouts via hash without overlapping source hashes; 1 disjoint single per class, 1 hashed RGB image per FPB multi-box validation capture group",
        "gate": "Real overlap recall must improve and neither real precision nor mixed source-category F1 can fall more than 0.03",
        "assets_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in [Path(__file__),
                           ROOT / "scripts/detect_food_sliced.py", ROOT / "foodcal/detection.py", FOOD101, FPB,
                           PLATES / "specs/val.csv", *sorted(MODEL.glob("*.json")), MODEL / "model.safetensors"]},
    })
    torch.set_num_threads(5)
    detector = FoodDetector(MODEL, args.device)
    for index, case in enumerate(cases):
        with Image.open(ROOT / case["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if "size" in case and list(image.size) != case["size"]:
            raise ValueError("Real image orientation no longer agrees with its boxes")
        prompts = REAL_PROMPTS if "boxes" in case else PROMPTS
        if index in (0, 34):
            detect(detector, image, prompts)
        result = {**case, **detect(detector, image, prompts)}
        with (output / "predictions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"{index + 1}/{len(cases)} {case['id']}", flush=True)
    with (output / "predictions.jsonl").open(encoding="utf-8") as stream:
        report = score([json.loads(line) for line in stream])
    real, synthetic = report["fpb_real_multi_box"], report["synthetic_all"]
    gate = {method: (real[method]["overlap_recall"] > real["whole_image"]["overlap_recall"]
                     and real[method]["precision"] >= real["whole_image"]["precision"] - .03
                     and synthetic[method]["f1"] >= synthetic["whole_image"]["f1"] - .03)
            for method in METHODS[1:]}
    write_json(output / "metrics.json", {"cohorts": report, "gate_passed": gate, "deployed": False})
    print(json.dumps({"real": real, "synthetic": synthetic, "gate_passed": gate}, indent=2))


if __name__ == "__main__":
    main()
