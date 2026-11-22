"""Cross-source check of production rice weight hints against weighed DFood-TJ portions."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.instance_mass import associate_masses

SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
PHOTOS = ROOT / "data/processed/chinese_portions_v2/photos.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
RAW = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stable_key(identifier):
    return sha256(("foodcal-open-rice-v1/" + identifier).encode()).hexdigest()


def planned():
    photos = {p["id"]: p for p in read(PHOTOS)}
    meals = read(MEALS)
    sample = []
    for role in ("calibration", "held_out"):
        groups = defaultdict(list)
        for image in read(SPLITS)[role]:
            groups[meals[image]].append(photos[image])
        positive, negative = [], []
        for meal, rows in groups.items():
            by_rice = [r for r in rows if any(p["food_id"] == 0 for p in r["portions"])]
            row = min(by_rice or rows, key=lambda r: stable_key(r["id"]))
            servings = [p["grams"] for p in row["portions"] if p["food_id"] == 0]
            item = {"role": role, "image": row["id"], "participant": row["patient_group"],
                    "meal": meal, "rice_grams": sum(servings), "image_sha256": digest(RAW / (row["id"] + ".png"))}
            (positive if servings else negative).append(item)
        controls = sorted(negative, key=lambda r: stable_key(r["meal"]))[:len(positive)]
        sample.extend(sorted(positive + controls, key=lambda r: stable_key(r["image"])))
    return {"source": "https://doi.org/10.57760/sciencedb.28012", "photos_sha256": digest(PHOTOS),
            "splits_sha256": digest(SPLITS), "meal_map_sha256": digest(MEALS),
            "population": "One preselected view per meal. All meals with labelled plain rice, and at most as many hash-ranked rice-negative meals. Same participant-disjoint calibration and held-out partitions as the frozen DFood-TJ study. Case-control sampling; not a prevalence estimate.",
            "matching": "Deployed FPB and Qwen3-VL weights, original score/IoU/exact-name rules; skip Qwen only if no positive FPB rice exists. A predicted single rice serving per image is compared with all weighed plain rice on that plate. No rice-level true boxes; not a localization evaluation. Count all missing, ambiguous, and negative-control matches.",
            "interval": "80th percentile absolute error (ceil(0.8*(n+1))-th residual, clipped to n). Only consider a DFood-TJ source-labelled descriptive interval with >=20 matched calibration meals and >=4 participants, and >=10 matched held-out meals and >=4 participants on held-out. Report held-out coverage. Do not change point estimates or publish a restaurant-photo prediction interval.",
            "sample": sample}


def measurements(item, scale, recognizer):
    from PIL import Image
    path = RAW / (item["image"] + ".png")
    if digest(path) != item["image_sha256"]:
        raise ValueError("Source image changed")
    with Image.open(path) as image:
        weights = scale.predict(image)
        boxes = [r for r in weights["regions"] if r["source_class"] == "rice" and r["grams_estimate"] is not None]
        names, matched = [], []
        if boxes:
            foods = recognizer.predict(image)["foods"]
            names = [r["name_zh"] for r in foods]
            matched = [r["grams_estimate"] for r in associate_masses(foods, weights) if r and r["source_class"] == "rice"]
        return {**item, "fpb_rice_detections": len(boxes), "open_names": names,
                "matched_rice_grams": matched}


def summarize(rows, radius=None):
    positives = [r for r in rows if r["rice_grams"] > 0]
    controls = [r for r in rows if r["rice_grams"] == 0]
    paired = [r for r in positives if len(r["matched_rice_grams"]) == 1]
    errors = [abs(r["matched_rice_grams"][0] - r["rice_grams"]) for r in paired]
    groups = defaultdict(list)
    for row, error in zip(paired, errors, strict=True):
        groups[row["participant"]].append(error)
    return {"positive_meals": len(positives), "positive_participants": len({r["participant"] for r in positives}),
            "positive_fpb_rice_meals": sum(bool(r["fpb_rice_detections"]) for r in positives),
            "positive_no_ui_match": sum(not r["matched_rice_grams"] for r in positives),
            "positive_ambiguous_ui_matches": sum(len(r["matched_rice_grams"]) > 1 for r in positives),
            "paired_meals": len(errors), "paired_participants": len(groups),
            "mae_grams": mean(errors) if errors else None,
            "participant_balanced_mae_grams": mean(mean(e) for e in groups.values()) if groups else None,
            "paired_signed_error_grams": mean(r["matched_rice_grams"][0] - r["rice_grams"] for r in paired) if paired else None,
            "negative_meals": len(controls), "negative_fpb_rice_meals": sum(bool(r["fpb_rice_detections"]) for r in controls),
            "negative_ui_rice_meals": sum(bool(r["matched_rice_grams"]) for r in controls),
            "observed_within_calibration_radius": sum(e <= radius for e in errors) if radius is not None else None}


def run(output):
    import math
    import torch
    from foodcal.fpb import FPBFoodWeightEstimator
    from foodcal.open_food import OpenFoodRecognizer
    plan = planned()
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists() and read(protocol) != plan:
        raise ValueError("Locked input/protocol changed")
    if not protocol.exists():
        protocol.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    torch.set_num_threads(4)
    scale, recognizer = FPBFoodWeightEstimator(), OpenFoodRecognizer()
    journal = output / "predictions.jsonl"
    saved = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    if len(saved) > len(plan["sample"]) or any(any(row.get(k) != v for k,v in item.items())
            for row,item in zip(saved,plan["sample"])):
        raise ValueError("Prediction journal does not match the locked inputs")
    with journal.open("a") as stream:
        for index, item in enumerate(plan["sample"][len(saved):], len(saved) + 1):
            result = measurements(item, scale, recognizer)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            saved.append(result)
            if index % 10 == 0:
                print(f"{index}/{len(plan['sample'])}", flush=True)
    calibration = [r for r in saved if r["role"] == "calibration"]
    final = [r for r in saved if r["role"] == "held_out"]
    residuals = sorted(abs(r["matched_rice_grams"][0] - r["rice_grams"]) for r in calibration
                       if r["rice_grams"] and len(r["matched_rice_grams"]) == 1)
    cal = summarize(calibration)
    radius = None
    if len(residuals) >= 20 and cal["paired_participants"] >= 4:
        radius = residuals[min(len(residuals), math.ceil(.8*(len(residuals)+1))) - 1]
    held_out = summarize(final, radius)
    result = {"fpb_model": scale.metadata, "open_model": recognizer.metadata, "calibration": cal, "held_out": held_out,
              "calibration_radius_grams": radius, "empirical_interval_support": radius is not None and
              held_out["paired_meals"] >= 10 and held_out["paired_participants"] >= 4,
              "protocol_sha256": digest(protocol), "predictions_sha256": digest(journal)}
    (output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k:result[k] for k in ("calibration", "held_out", "empirical_interval_support")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/open_rice_weighed_v1")
    run(parser.parse_args().output)
