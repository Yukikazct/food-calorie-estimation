"""Replay an image-domain warning for the closed DFood mixed-plate menu."""

import argparse
from pathlib import Path

import numpy as np

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, totals
from prepare_named_rgb_mass import ROOT, digest, read, write_new
from study_dfood_candidate_ranges import CAL_FEATURE, DEV_FEATURE, GALLERY, MENU


RUNS = ROOT / "runs"
OUTPUT = RUNS / "dfood_plate_domain_v1"
DFOOD = RUNS / "dfood_dish_reporting_v1/evaluation"
COMMERCIAL = RUNS / "dfood_local_rerank_v1/commercial_shadow"
MIN_TRAIN_RETAIN = .98
NEIGHBORS = 5


def gallery():
    with np.load(GALLERY, allow_pickle=False) as bank:
        return bank["vec"].astype(np.float32), bank["people"]


def similarities(vector, bank, people, exclude=()):
    """Mean of the closest five distinct, eligible participants."""
    dots = bank @ vector.astype(np.float32)
    chosen = []
    seen = set(exclude)
    for index in np.argsort(-dots, kind="stable"):
        person = people[index]
        if person in seen:
            continue
        seen.add(person)
        chosen.append(float(dots[index]))
        if len(chosen) == NEIGHBORS:
            return float(np.mean(chosen))
    raise ValueError("Too few distinct reference participants")


def select(output):
    from replay_dfood_photo_to_meal import CAL, read_inputs

    train, _, _, _, descriptors, folds = read_inputs()
    bank, people = gallery()
    if len(train) != 418 or len(set(people)) != 55 or len(folds) != 4:
        raise ValueError("Unexpected frozen training cohort")
    if [r["group"] for r in train] != people.tolist() or not np.array_equal(descriptors[:len(train)].astype(np.float16), bank.astype(np.float16)):
        raise ValueError("Model gallery and training-fold descriptor order differ")

    records = []
    for fold in folds:
        excluded = {r["group"] for r in train if r["validation_group"] in fold}
        records.extend(
            {"photo": row["photo"], "score": similarities(bank[i], bank, people, excluded)}
            for i, row in enumerate(train) if row["group"] in excluded
        )
    if len({r["photo"] for r in records}) != len(records) or len(records) != len(train):
        raise ValueError("Train-fold query membership changed")
    ordered = sorted(row["score"] for row in records)
    floor = ordered[int((1 - MIN_TRAIN_RETAIN) * len(ordered))]
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "selection.json", {
        "scope": "Train-only DFood distance diagnostic. Tests whether whole-plate appearance looks similar to the reference domain.",
        "method": f"Mean of the best {NEIGHBORS} dot products from distinct galleries. Entire query fold excluded for training thresholds.",
        "minimum_training_retention": MIN_TRAIN_RETAIN,
        "minimum_retention_in_each_historical_cohort": .95,
        "gallery_sha256": digest(GALLERY),
        "training_receipt_sha256": digest(CAL / "protocol.json"),
        "code_sha256": digest(Path(__file__)),
        "threshold": floor, "training_scores": records,
        "train_retained": sum(row["score"] >= floor for row in records),
    })


def predict(output):
    import cv2
    from PIL import Image, ImageOps
    import torch

    from benchmark_commercial_meal_photos import inputs
    from infer_dfood_set_prediction import PlateFeatures

    selected = read(output / "selection.json")
    if digest(GALLERY) != selected["gallery_sha256"] or digest(Path(__file__)) != selected["code_sha256"]:
        raise ValueError("Selection inputs changed")
    floor = selected["threshold"]
    training, people = gallery()
    path = DFOOD / "predictions.json"
    if digest(path) != read(DFOOD / "prediction_lock.json")["predictions_sha256"]:
        raise ValueError("Historical predictions changed")
    fixed = read(path)
    manifest = inputs()
    previous_commercial = read(COMMERCIAL / "predictions.json")
    if digest(COMMERCIAL / "predictions.json") != read(COMMERCIAL / "prediction_lock.json")["sha256"]["predictions.json"]:
        raise ValueError("Commercial baseline predictions changed")

    rows = []
    with np.load(DEV_FEATURE, allow_pickle=False) as vectors:
        development = {r["photo"]: vectors[r["photo"]].astype(np.float32)
                       for r in fixed if r["role"] == "development"}
    with np.load(CAL_FEATURE, allow_pickle=False) as vectors:
        calibration = dict(zip(vectors["photos"], vectors["whole"], strict=True))
    refs = {"development": development, "calibration": calibration}
    for row in fixed:
        score = similarities(refs[row["role"]][row["photo"]], training, people) if row["located"] else None
        rows.append({
            "role": row["role"], "photo": row["photo"], "person": row["person"],
            "score": score, "pass": score is not None and score >= floor,
            "baseline": row["proposals"]["baseline"], "located": row["located"],
        })

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = PlateFeatures()
    for row, previous in zip(manifest, previous_commercial, strict=True):
        image_path = ROOT / row["path"]
        if digest(image_path) != row["sha256"] or (row["photo"], row["sha256"]) != (previous["photo"], previous["sha256"]):
            raise ValueError("Commercial image changed")
        with Image.open(image_path) as raw:
            output_features = model.extract(ImageOps.exif_transpose(raw).convert("RGB"))
        score = similarities(output_features[-1][0].numpy(), training, people) if output_features is not None else None
        rows.append({
            "role": "commercial", "photo": row["photo"], "score": score,
            "pass": score is not None and score >= floor,
            "baseline_kcal": previous["methods"]["dfood_baseline"]["meal_kcal"],
        })
    write_new(output / "predictions.json", rows)
    write_new(output / "prediction_lock.json", {
        "selection_sha256": digest(output / "selection.json"),
        "predictions_sha256": digest(output / "predictions.json"),
        "features": {path.name: digest(path) for path in (DEV_FEATURE, CAL_FEATURE)},
    })


def score(output):
    from prepare_dfood_single_dish_views import allowed_table_rows
    from score_dfood_photo_menus import compare

    lock = read(output / "prediction_lock.json")
    for name in ("selection", "predictions"):
        if digest(output / f"{name}.json") != lock[f"{name}_sha256"]:
            raise ValueError("The prediction or its selection changed")
    rows = read(output / "predictions.json")
    ids = {r["photo"] for r in rows if r["role"] in COHORTS}
    truth = {r["id"]: r for r in allowed_table_rows(ids)}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    result = {}
    for role, (meals, _, portions) in COHORTS.items():
        records = [r for r in rows if r["role"] == role]
        arms = {"baseline": [], "guard": []}
        for row in records:
            reference = truth[row["photo"]]
            if reference["patient_group"] != row["person"]:
                raise ValueError("Reference and prediction participants differ")
            actual = {r["food_id"]: r["grams"] for r in reference["portions"]}
            for method, menu in (("baseline", row["baseline"]), ("guard", row["baseline"] if row["pass"] else [])):
                arms[method].append(menu_errors(menu, actual, density, row["person"]) | {"located": row["located"]})
        retained = sum(r["pass"] for r in records)
        summaries = {name: totals(data) for name, data in arms.items()}
        if (len(records), summaries["baseline"]["portions"]) != (meals, portions):
            raise ValueError("DFood denominators changed")
        result[role] = {
            "retained": retained, "meals": meals,
            "passes_coverage_guard": retained / meals >= .95,
            "metrics": summaries, "paired_people_95": compare(arms["baseline"], arms["guard"]),
        }

    # Published reference definitions only enter after locking. The paper's
    # volume-labelled items are treated as a separate group, never as zero food.
    source = COMMERCIAL / "paired_photos.json"
    if digest(source) != read(COMMERCIAL / "score_lock.json")["sha256"][source.name]:
        raise ValueError("Published comparison index changed")
    published = {r["photo"]: r for r in read(source)}
    all_photos = [r for r in rows if r["role"] == "commercial"]
    if {r["photo"] for r in all_photos} != published.keys():
        raise ValueError("Commercial photo membership changed")
    subgroups = {
        "all": all_photos,
        "volume_labeled": [r for r in all_photos if published[r["photo"]]["serving_unit"] == "mL"],
    }
    result["commercial"] = {}
    for name, group in subgroups.items():
        available = [r for r in group if r["baseline_kcal"] is not None]
        passed = [r for r in available if r["pass"]]
        comparable = [r for r in passed if published[r["photo"]]["reference_kcal"] is not None]
        result["commercial"][name] = {
            "photos": len(group), "baseline_guesses": len(available), "guard_guesses": len(passed),
            "guesses_removed": [{"case": published[r["photo"]]["case"], **r} for r in available if not r["pass"]],
            "common_reference_photos": len(comparable),
            "common_mae_kcal": float(np.mean([abs(r["baseline_kcal"]-published[r["photo"]]["reference_kcal"])
                                           for r in comparable])) if comparable else None,
        }
    write_new(output / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.phase](args.output)
