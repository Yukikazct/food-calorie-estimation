"""Test dish-specific area-to-gram slopes with shrinkage on DFood training people."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from study_dfood_adapted_mask_portions import RUN as SOURCE, settings
from study_dfood_nonrice_mask_portions import (
    MENU_LOCK, ROOT, candidate_rows, digest, features, fit_menu, grouped_meals,
    metric, paired_interval, read, tabulate, write_new,
)

OUT = ROOT / "runs/dfood_dish_area_calibration_v1"
ARMS = ("linear", "saturating")
PENALTIES = (1., 4., 16.)


def fit(records, arm, penalty):
    available = defaultdict(list)
    for r in records:
        if r["assigned"] is not None:
            available[r["food_id"]].append(r)
    centers = {}
    data = []
    for food_id, rows in available.items():
        if len(rows) < 12 or len({r["person"] for r in rows}) < 4:
            continue
        x = np.asarray([r["assigned"][0] for r in rows])
        center = np.median(x)
        spread = max(.12, np.quantile(x, .75) - np.quantile(x, .25))
        centers[food_id] = float(center), float(spread)
        for r in rows:
            value = feature(r["assigned"][0], center, spread, arm)
            target = np.log(r["grams"] / r["menu_prior"])
            data.append((food_id, r["person"], value, target))
    if not centers:
        return {}

    count = Counter(person for _, person, _, _ in data)
    keys = sorted(centers)
    index = {food_id: i for i, food_id in enumerate(keys)}
    dish = np.asarray([index[food_id] for food_id, _, _, _ in data])
    x = np.asarray([value for _, _, value, _ in data])
    y = np.asarray([value for _, _, _, value in data])
    weights = np.asarray([1 / count[person] for _, person, _, _ in data])
    weights *= len(data) / weights.sum()
    slopes = np.zeros(len(keys))
    shared = 0.
    for _ in range(12):
        residual = y - x * slopes[dish]
        robust = weights * np.minimum(1., .20 / np.maximum(1e-8, np.abs(residual)))
        numerator = np.bincount(dish, weights=robust * x * y, minlength=len(keys))
        denominator = np.bincount(dish, weights=robust * x * x, minlength=len(keys))
        slopes = np.maximum(0., (numerator + penalty * shared) / (denominator + penalty))
        shared = slopes.sum() / (len(keys) + 8.)
    return {key: (*centers[key], float(slopes[index[key]])) for key in keys}


def feature(log_area, center, spread, arm):
    standardized = (log_area - center) / spread
    return np.clip(standardized, -2., 2.) if arm == "linear" else np.tanh(standardized)


def predict(rows, model, arm):
    output = []
    for row in rows:
        correction = 0.
        covered = row["assigned"] is not None and row["food_id"] in model
        if covered:
            center, spread, slope = model[row["food_id"]]
            correction = slope * feature(row["assigned"][0], center, spread, arm)
        grams = row["menu_prior"] * np.exp(np.clip(correction, -np.log(1.6), np.log(1.6)))
        output.append(row | {"candidate": float(grams), "covered": covered})
    return output


def run(cohorts, source):
    adopted = SOURCE / "adapted_candidates.jsonl"
    if digest(adopted) != read(SOURCE / "adapted/result.json")["candidate_receipt_sha256"]:
        raise ValueError("The geometry was changed")
    geometry = features(candidate_rows(adopted, source), source)
    menu_arm = read(MENU_LOCK)["selected"]
    train, dev = (grouped_meals(cohorts[role]) for role in ("train", "development"))
    people = sorted({r["person"] for r in train})
    arms = [(arm, penalty) for arm in ARMS for penalty in PENALTIES]
    validation = {key: [] for key in arms}
    for fold in range(5):
        held = set(people[fold::5])
        training = [r for r in train if r["person"] not in held]
        internal = [r for r in train if r["person"] in held]
        menu = fit_menu(training, menu_arm)
        fit_rows, eval_rows = (tabulate(phase, geometry, menu) for phase in (training, internal))
        for arm, penalty in arms:
            validation[arm, penalty].extend(predict(eval_rows, fit(fit_rows, arm, penalty), arm))
    measures = {key: metric(rows, "candidate") for key, rows in validation.items()}
    best = min(arms, key=lambda key: (measures[key]["person_mae"], measures[key]["mae"], key))
    arm, penalty = best
    menu = fit_menu(train, menu_arm)
    model = fit(tabulate(train, geometry, menu), arm, penalty)
    rows = predict(tabulate(dev, geometry, menu), model, arm)
    prior = {(r["photo"], r["food_id"]): r["assigned_area"] for r in read(SOURCE / "adapted/predictions.json")}
    if set(prior) != {(r["photo"], r["food_id"]) for r in rows}:
        raise ValueError("Changed supported portions against the shared-slope study")
    rows = [row | {"shared_area": prior[row["photo"], row["food_id"]]} for row in rows]
    controls = ("dish_median", "menu_prior", "shared_area")
    metrics = {key: metric(rows, key) for key in (*controls, "candidate")}
    intervals = {key: paired_interval(rows, "candidate", key) for key in controls}
    visual = [row for row in rows if row["covered"]]
    passed = len(visual) >= .65 * len(rows) and len({r["person"] for r in visual}) >= 8 \
        and len({r["meal"] for r in visual}) >= 40 and all(
            intervals[key][1] < 0. and all(metrics["candidate"][measure] <= .95 * metrics[key][measure]
                                         for measure in ("mae", "person_mae")) for key in controls)
    write_new(OUT / "predictions.json", rows)
    report = {"selected": list(best), "training_cv": {f"{a}/{p}": m for (a, p), m in measures.items()},
              "model": model, "metrics": metrics, "intervals": intervals, "visual_support": len(visual),
              "passed": passed, "prediction_sha256": digest(OUT / "predictions.json")}
    write_new(OUT / "result.json", report)
    print(best, len(rows), len(visual), passed, {k: round(m["mae"], 4) for k, m in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "develop"))
    args = parser.parse_args()
    cohorts, source = settings()
    protocol = {
        "question": "Does a per-dish positive area-to-gram slope improve over a shared positive slope, "
                    "borrowing the within-class area calibration idea from FLIC?",
        "scope": "Use the adapted region locator unchanged. The gram train subset excludes all native "
                 "mask training and validation people. Reused development with source menu names given.",
        "fit": "For each dish with at least 12 regions and four train people, center and scale by "
               "training dish median and IQR. Predict a log correction of the same menu prior from area only. "
               "Compare bounded linear to tanh area, with participant-balanced robust positive slopes, shrinkage "
               "toward a shared slope and shrinkage of that slope toward zero. Only five fixed train-participant "
               "folds select the arm and penalty by participant-equal then portion MAE. Missing area retains the prior.",
        "arms": list(ARMS), "penalties": list(PENALTIES), "gate": "At least 65% visual support, 40 meals, 8 people, "
                "5% improvement in both MAEs and negative participant-cluster upper bound over every control.",
        "sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__), SOURCE / "protocol.json", SOURCE / "adapted/result.json", SOURCE / "adapted/predictions.json",
            SOURCE / "adapted_candidates.jsonl", MENU_LOCK)},
    }
    if args.phase == "freeze":
        OUT.mkdir()
        write_new(OUT / "protocol.json", protocol)
    else:
        if read(OUT / "protocol.json") != protocol or (OUT / "result.json").exists():
            raise ValueError("The per-dish area protocol changed or already ran")
        run(cohorts, source)


if __name__ == "__main__":
    main()
