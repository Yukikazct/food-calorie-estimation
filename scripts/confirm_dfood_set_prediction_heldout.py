"""Freeze and run both previously selected DFood models on historical held-role photos."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/dfood_set_prediction_heldout_v1"
SET = ROOT / "runs/dfood_set_prediction_v1"
BASE = ROOT / "runs/dfood_region_bag_cli_v1"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
ARCHIVED = ROOT / "runs/chinese_portion_study_v1/features"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
COMPONENTS = ROOT / "runs/dfood_plate_fragment_audit_v1/source_components.json"
MENU = ROOT / "data/processed/chinese_portions_v2/menu.json"
SEED = 20261126
RESAMPLES = 4000


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_new(path, value):
    with path.open("x") as dest:
        json.dump(value, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    ids = read(SET / "held_role_identity.json")
    people_meals = read(MEALS)
    parts = {p: component for component, photos in read(COMPONENTS).items() for p in photos}
    rows = []
    for photo in ids["eligible_original_ids"]:
        with np.load(ARCHIVED / (photo + ".npz"), allow_pickle=False) as fp:
            fingerprint = str(fp["source_sha"])
        meal = people_meals[photo]
        rows.append(dict(photo=photo, person=meal.split("-")[0], meal=meal, component=parts[photo],
                         path=str((PHOTOS / (photo + ".png")).relative_to(ROOT)), image_sha256=fingerprint))
    remaining = ids["eligible_excluding_market_ids"]
    if not (len(rows) == len({r["meal"] for r in rows}) == len({r["component"] for r in rows}) == 98
            and len(set(remaining)) == len(remaining) == 69 and set(remaining) <= {r["photo"] for r in rows}):
        raise ValueError("Identity screen or historical cohort changed")
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "images_only.json", rows)
    write_new(OUT / "without_market_ids.json", remaining)
    inputs = [SET / x for x in ("held_role_identity.json", "model.json", "head.safetensors", "selection.json",
              "protocol.json", "both_locked.json", "rgb/verification.json", "rgb/direct_scale_score.json")]
    inputs.extend([BASE / f for f in ("head.safetensors", "references.npz", "model.json", "menu.json")])
    scripts = Path(__file__).parent
    inputs.extend([scripts / name for name in ("infer_dfood_set_prediction.py", "study_dfood_set_prediction.py",
                  "infer_dfood_region_bags.py", "replay_dfood_augmented_menu.py", "audit_dfood_held_role_identity.py")])
    inputs.extend([MEALS, COMPONENTS, MENU, Path(__file__), OUT / "images_only.json", OUT / "without_market_ids.json"])
    old = read(BASE / "model.json")
    new = read(SET / "model.json")
    if old["confidence_threshold"] != .55 or new["settings"] != ["four_hidden_exemplars", 56, .5, .5]:
        raise ValueError("Prior model choices changed")
    record = {
        "utc": utc(), "design":"One-time paired raw-RGB confirmation on historical DFood-TJ held-role participants. "
            "No original pixels, answer rows or predictions of these 98 have been opened by this experiment at freeze. "
            "Prior project studies have used this historical role, so it is not a fresh external test.",
        "product_decision":"Before held-role PNG or answers are opened, the project lead selects equal-probability WSDDN + "
            "four_hidden_exemplars for the next optional web research entry on the basis of four train-person folds, "
            "89 development meals, 69 separate calibration meals, and direct original RGB replay of 158. Neither "
            "threshold, weights, deployment decision nor model choice will be changed by this confirmation.",
        "cohorts":{"primary":"All 98 specified rows (12 people, distinct meals and foreground components); empty forecasts count.",
                   "secondary":"69 of the 98 excluding any meal, foreground component or raw dHash≤5 neighbor of the historical 36 market cases."},
        "inference":"One whole PNG per case EXIF-corrected RGB. No dish list, number of dishes, true grams, or scale readout input. "
            "Frozen square YOLO plate regions and masked DINO features; shared person-balanced same-dish nine-neighbor "
            "training gallery. Keep every score at or above its frozen threshold; no known plate yields empty candidates for both arms. "
            "Finish both forecasts for all 98, then lock byte SHA-256 before accessing measured rows.",
        "models":{"incumbent":{"head":"WSDDN region bag","threshold":.55,"head_sha256":new["base_sha256"]},
                  "set_prediction":{"head":"four_hidden_exemplars","epochs":56,"wsddn_share":.5,"set_share":.5,
                                    "threshold":.5,"head_sha256":new["head_sha256"]},"both_gallery_sha256":new["gallery_sha256"]},
        "primary_endpoint":"Sum of absolute gram differences over the union of true and reported food IDs in each meal, "
            "using zero for absent items, divided by the total number of true dish portions over all 98 meals. Contrast new minus incumbent.",
        "secondary_endpoints":["Confirmed-name gram and kcal MAE (common IDs only)", "inclusive dish kcal MAE, same union / true portion denominator",
            "whole-meal absolute kcal and gram difference, averaged over all meals", "exact-ID hits, misses, extra, precision, recall, F1, complete menus",
            "Separate missed, extra and matched absolute grams", "All metrics on the predeclared 69-meal subset"],
        "reference":"Official DFood-TJ V3 item weights summed per matching food ID within each photo; checked against "
            "the processed table and the original truth_raw workbook. Energy = grams * official dish kcal per 100 g / 100, "
            "with the same density for forecasts and measured portions. Energy reference is derived, not calorimetry.",
        "uncertainty":{"unit":"Anonymized person; paired draws for both models, aggregate ratio over the sampled people with replacement.",
                       "draws":RESAMPLES,"rng":"NumPy default_rng","seed":SEED,"ci":"2.5, 97.5 percentiles of new minus incumbent; "
                           "inclusive g and kcal, whole-meal kcal/grams, precision, recall, F1, complete-menu rate and matched g/kcal. Descriptive secondary intervals."},
        "sha256":{str(p.relative_to(ROOT)):digest(p) for p in inputs},
    }
    write_new(OUT / "protocol.json", record)
    write_new(OUT / "freeze_lock.json", {"utc":utc(),"protocol_sha256":digest(OUT / "protocol.json")})
    print("frozen", len(rows), len(remaining), digest(OUT / "images_only.json"), flush=True)


def check_protocol():
    protocol = read(OUT / "protocol.json")
    if digest(OUT / "protocol.json") != read(OUT / "freeze_lock.json")["protocol_sha256"]:
        raise ValueError("Protocol lock changed")
    for name, expected in protocol["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen input or script changed: {name}")
    return protocol


def predict():
    from PIL import Image, ImageOps
    import cv2
    import torch
    from infer_dfood_set_prediction import PlateFeatures
    from replay_dfood_augmented_menu import proposals
    from study_dfood_set_prediction import estimate

    check_protocol()
    rows = read(OUT / "images_only.json")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    log = OUT / "predictions.jsonl"
    if (OUT / "prediction_lock.json").exists():
        if digest(log) != read(OUT / "prediction_lock.json")["prediction_sha256"]:
            raise ValueError("Sealed forecasts changed")
        print("Predictions already sealed", flush=True)
        return
    already = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    if [(r["photo"],r["image_sha256"]) for r in rows[:len(already)]] != [(r["photo"],r["image_sha256"]) for r in already]:
        raise ValueError("Incomplete prediction journal does not match its registered inputs")
    extractor = PlateFeatures()
    with log.open("a") as stream:
        for index, row in enumerate(rows[len(already):], start=len(already)+1):
            path = ROOT / row["path"]
            if digest(path) != row["image_sha256"]:
                raise ValueError(f"Original image has changed: {path}")
            with Image.open(path) as loaded:
                image = ImageOps.exif_transpose(loaded).convert("RGB")
            features = extractor.extract(image)
            result = {"photo":row["photo"], "image_sha256":row["image_sha256"], "located":features is not None,
                      "automatic_regions":0, "incumbent":[], "set_prediction":[]}
            if features is not None:
                _, regions, visible, whole = features
                codes, grams, old, new, threshold = estimate(SET, regions, visible, whole)
                result.update(automatic_regions=int(visible.sum()), incumbent=proposals(codes, grams[0], old[0], .55),
                              set_prediction=proposals(codes, grams[0], new[0], threshold))
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if index in (1,len(rows)) or index % 10 == 0:
                print("original RGB photographs", index, "/", len(rows), flush=True)
    write_new(OUT / "prediction_lock.json", {"utc":utc(), "protocol_sha256":digest(OUT / "protocol.json"),
              "prediction_sha256":digest(log), "images_sha256":digest(OUT / "images_only.json"),
              "rows":len(rows),"arms":["incumbent","set_prediction"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze","predict"])
    args = cli.parse_args()
    {"freeze":freeze,"predict":predict}[args.action]()
