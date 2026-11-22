"""Replay released FPB S and M weights with identical thresholds and weighed targets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from foodcal.fpb import load_reviewed_source_checkpoint, postprocess, preprocess, sha256_file
from foodcal.instance_mass import box_iou
from fetch_dfood_portion_images import RAW, ROOT
from prepare_chinese_portions import DATASET
from train_chinese_portion_menu import STUDY

FILES = {
    "S": ROOT / "runs/per_dish_weight_candidates_v2/YOLOv12S.pt",
    "M": ROOT / "runs/chinese_portion_sources_v1/YOLOv12M.pt.part",
}
SAMPLES = ROOT / "runs/per_dish_weight_candidates_v2/fpb_samples_v1/manifest.json"


def detect(model, photo, device):
    with Image.open(photo) as image, torch.inference_mode():
        tensor, geometry = preprocess(image)
        prediction = model(tensor.to(device))
        return postprocess(prediction, model.names, geometry)


def match_instances(truth, predicted, width, height):
    pairs = []
    for i, item in enumerate(truth):
        x1, y1, x2, y2 = item["bbox_pixels_xyxy"]
        box = [x1 / width, y1 / height, x2 / width, y2 / height]
        for j, guess in enumerate(predicted):
            iou = box_iou(box, guess["bbox"])
            if iou >= .5 and guess["source_class_id"] == item["source_class_id"] and guess["mass_valid"]:
                pairs.append((iou, i, j))
    matched, used = {}, set()
    for iou, i, j in sorted(pairs, reverse=True):
        if i not in matched and j not in used:
            matched[i] = {"iou": iou, "truth_grams": truth[i]["measured_grams"],
                          "model_grams": predicted[j]["grams_estimate"]}
            used.add(j)
    return matched


def replay(model, device):
    samples = json.loads(SAMPLES.read_text())["samples"]
    rows = []
    for sample in samples:
        paths = {}
        for receipt in sample["receipts"]:
            path = ROOT / receipt["local_path"]
            if sha256_file(path) != receipt["sha256"]:
                raise ValueError("Changed upstream replay file")
            paths[receipt["kind"]] = path
        guesses = detect(model, paths["image"], device)
        truth = sample["food_instances"]
        matches = match_instances(truth, guesses, sample["image_width"], sample["image_height"])
        rows.append({"photo": sample["sample_id"], "truths": len(truth), "detected": len(guesses), "matches": matches})
    return rows


def rice(model, device):
    # Strict common label between the two source dictionaries; no box truth in DFood-TJ.
    if model.names[107] != "rice" or json.loads((DATASET / "menu.json").read_text())[0]["name"] != "米饭":
        raise ValueError("Released rice class mapping changed")
    development = set(json.loads((STUDY / "splits.json").read_text())["development"])
    rows = []
    for row in json.loads((DATASET / "photos.json").read_text()):
        if row["id"] not in development:
            continue
        guesses = detect(model, RAW / "photos" / (row["id"] + ".png"), device)
        grams = [g["grams_estimate"] for g in guesses if g["source_class_id"] == 107 and g["mass_valid"]]
        actual = sum(t["grams"] for t in row["portions"] if t["food_id"] == 0)
        rows.append({"photo": row["id"], "group": row["patient_group"], "truth_grams": actual,
                     "model_grams": sum(grams), "rice_boxes": len(grams)})
    return rows


def mass_error(pairs):
    return float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None


def metrics(rows, study):
    if study == "replay":
        matches = [m for r in rows for m in r["matches"].values()]
        return {"photos": len(rows), "actual_instances": sum(r["truths"] for r in rows), "matched": len(matches),
                "false_detections": sum(r["detected"] for r in rows) - len(matches),
                "matched_mae": mass_error([(m["truth_grams"], m["model_grams"]) for m in matches])}
    counts = Counter((r["truth_grams"] > 0, r["rice_boxes"] > 0) for r in rows)
    positive = [(r["truth_grams"], r["model_grams"]) for r in rows if r["truth_grams"] > 0]
    return {"photos": len(rows), "true_positive": counts[True, True], "false_positive": counts[False, True],
            "missed": counts[True, False], "true_negative": counts[False, False],
            "positive_mae_treating_misses_as_zero": mass_error(positive),
            "matched_only_mae": mass_error([(a, b) for a, b in positive if b > 0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("replay", "rice"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {"study": args.study, "device": args.device, "confidence": .25, "nms_iou": .45, "arms": {}}
    dest = ROOT / "runs/chinese_portion_study_v1" / ("fpb_" + args.study + ".json")
    if dest.exists():
        parser.error("Result already exists")
    for variant, file in FILES.items():
        model, ck = load_reviewed_source_checkpoint(file, variant=variant)
        del ck
        rows = (replay if args.study == "replay" else rice)(model.to(args.device), args.device)
        report["arms"][variant] = {"sha256": sha256_file(file), "results": metrics(rows, args.study), "rows": rows}
        print(variant, report["arms"][variant]["results"], flush=True)
    with dest.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
