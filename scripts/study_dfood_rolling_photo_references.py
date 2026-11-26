"""Test photo-based selection among strictly earlier measured same-dish servings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from study_dfood_reference_photo_delta import (
    FEATURES, HISTORY, ROOT, digest, load_cohorts, load_inputs, protocol as validated_protocol, read, write_new,
)

OUT = ROOT / "runs/dfood_rolling_photo_references_v2"
HALF_LIVES = (2., 8., float("inf"))
MENU_PENALTIES = (0., 2.)
VISUAL_TEMPERATURES = (.08, .2)
SHARES = (0., .2)
METHODS = ("population_median", "first_reference", "latest_reference", "all_earlier_median",
           "time_and_menu", "time_menu_and_photo")


def protocol(cohorts):
    source = validated_protocol(cohorts)
    return {
        "question": "At the same availability of verified earlier measurements, can the current RGB "
                    "image identify better references to improve a same-person named-dish gram estimate?",
        "scope": "Only the pre-audited DFood-TJ train/development of positive measured dishes. Re-use "
                 "the agreed participant, meal and foreground separation. No calibration or held-out roles. "
                 "Known menu items are supplied for all methods. Past serving grams must actually "
                 "have been weighed. No current grams or complimentary side weight enters a prediction.",
        "availability": "Chronological replay. At prediction, only use the earlier measured records of "
                        "the same food from the same participant. Exact shared foreground components, "
                        "exact source bytes and dHash <=5 block an image pair. No unavailable first "
                        "reference is substituted by a future reference. Primary report is the "
                        "two-or-more-record cohort with at least two valid visual pairs; all eligible "
                        "records additionally appear with fallbacks. Verified source metadata are "
                        "used for chronology and disjointness. Current dish labels are input assumptions.",
        "features": "Fixed relative ordinal gap and Jaccard overlap of named meal items, optionally "
                    "cosine similarities of unit DINOv2-S CLS features from scale-screen-excluding "
                    "elliptical plate crops. Same earlier weights in every method; visual similarity "
                    "only reweights references. Center available similarities in each query so "
                    "missing similarities receive a neutral weight. Use the weighted median in grams, optionally mix "
                    "up to 20% of a population median from fitting participants.",
        "controls": "Other-person training same-dish median and first, most recent, or median "
                    "of all earlier same-person measurements. Time-and-menu is selected "
                    "from the same allowed temporal/menu weights without photo similarity.",
        "selection": "Select the small grid minimizing equally weighted participant MAE across training "
                     "in a simulation using population medians that exclude the query participant. "
                     "Feature encoders are unchanged. Primary dev cohort is prespecified.",
        "threshold": "Require at least 30 primary meals and eight participants. The visual arm must "
                     "reduce both MAEs by >=5% against all three personal controls and time/menu, "
                     "with upper 95% endpoint below zero for item MAE versus the time/menu control.",
        "grid": {"half_lives": [2., 8., "infinity"], "menu_penalties": list(MENU_PENALTIES),
                 "visual_temperatures": list(VISUAL_TEMPERATURES), "population_shares": list(SHARES)},
        "source_sha256": source["input_sha256"] | {
            str((HISTORY / "cohort_train.jsonl").relative_to(ROOT)): digest(HISTORY / "cohort_train.jsonl"),
            str((HISTORY / "cohort_development.jsonl").relative_to(ROOT)): digest(HISTORY / "cohort_development.jsonl"),
            str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
        },
        "feature_sha256": source["photo_feature_sha256"],
    }


def medians(rows):
    by_food = defaultdict(list)
    for row in rows:
        by_food[row["food_id"]].append(row)
    return {food: median(r["grams"] for r in group) for food, group in by_food.items()
            if len(group) >= 8 and len({r["person"] for r in group}) >= 3}


def pairs_for(rows, populations, inputs):
    menus, vectors, identities, blocked, _ = inputs
    stocks = defaultdict(list)
    cases = []
    for row in sorted(rows, key=lambda item: (item["person"], item["ordinal"], item["food_id"])):
        key, person, food = row["id"], row["person"], row["food_id"]
        stock = stocks[person, food]
        population = populations[person].get(food)
        refs = [item for item in stock if row["component"] != item["component"]]
        if population is not None and refs:
            comparison, cosine, valid = [], [], []
            current_menu = menus[key].astype(bool)
            for prior in refs:
                earlier_id = prior["id"]
                prior_menu = menus[earlier_id].astype(bool)
                comparison.append(float((current_menu & prior_menu).sum() / (current_menu | prior_menu).sum()))
                known = all(photo in vectors and photo not in blocked for photo in (key, earlier_id))
                if known:
                    before_sha, before_dhash = identities[earlier_id]
                    after_sha, after_dhash = identities[key]
                    known = before_sha != after_sha and (before_dhash ^ after_dhash).bit_count() > 5
                cosine.append(float(np.clip(vectors[key] @ vectors[earlier_id], -1., 1.)) if known else 0.)
                valid.append(known)
            gaps = np.asarray([row["ordinal"] - r["ordinal"] for r in refs], dtype=float)
            if (gaps <= 0).any():
                raise ValueError("Predictions may only use earlier measured records")
            cases.append({
                "photo": key, "person": person, "meal": row["meal"], "ordinal": row["ordinal"], "food_id": food,
                "grams": row["grams"], "population_median": population, "history": [r["grams"] for r in refs],
                "ref_ids": [r["id"] for r in refs], "ref_ordinals": [r["ordinal"] for r in refs],
                "gaps": gaps, "known_menu_overlap": np.asarray(comparison), "photo_cosine": np.asarray(cosine),
                "visual_mask": np.asarray(valid, dtype=bool),
            })
        stock.append(row)
    return cases


def weighted_median(values, weights):
    indices = np.argsort(values, kind="stable")
    ordered = np.cumsum(weights[indices])
    half = ordered[-1] * .5
    index = int(np.searchsorted(ordered, half, side="left"))
    if ordered[index] == half and index < len(indices) - 1:
        return float((values[indices[index]] + values[indices[index + 1]]) / 2.)
    return float(values[indices[index]])


def predict(case, settings):
    half_life, menu_penalty, temperature, share = settings
    amounts = np.asarray(case["history"])
    weights = np.exp2(-(case["gaps"] - min(case["gaps"])) / half_life)
    weights *= np.exp(-menu_penalty * (1. - case["known_menu_overlap"]))
    if temperature and case["visual_mask"].sum() >= 2:
        known = case["visual_mask"]
        similarities = case["photo_cosine"][known]
        weights[known] *= np.exp((similarities - similarities.mean()) / temperature)
    return (1. - share) * weighted_median(amounts, weights) + share * case["population_median"]


def stats(rows, arm):
    by_person = defaultdict(list)
    for row in rows:
        by_person[row["person"]].append(abs(row[arm] - row["grams"]))
    errors = [error for values in by_person.values() for error in values]
    return {"mae_g": mean(errors), "participant_mae_g": mean(map(mean, by_person.values())),
            "p90_g": float(np.quantile(errors, .90)), "portions": len(errors),
            "meals": len({row["meal"] for row in rows}), "participants": len(by_person)}


def select(rows, temperatures):
    scores = {}
    for half_life in HALF_LIVES:
        for menu in MENU_PENALTIES:
            for temperature in temperatures:
                for share in SHARES:
                    config = (half_life, menu, temperature, share)
                    scores[config] = stats([dict(row, predicted=predict(row, config)) for row in rows], "predicted")
    choice = min(scores, key=lambda config: (scores[config]["participant_mae_g"], scores[config]["mae_g"], config))
    return choice, scores


def diff(rows, ref):
    errors = defaultdict(list)
    for row in rows:
        errors[row["person"]].append(abs(row["time_menu_and_photo"] - row["grams"]) - abs(row[ref] - row["grams"]))
    count = np.array([len(values) for _, values in sorted(errors.items())])
    total = np.array([sum(values) for _, values in sorted(errors.items())])
    samples = np.random.default_rng(20261125).integers(0, len(errors), (5000, len(errors)))
    pooled = total[samples].sum(1) / count[samples].sum(1)
    equal = (total / count)[samples].mean(1)
    return {"portion_delta_95": np.quantile(pooled, [.025, .975]).tolist(),
            "person_delta_95": np.quantile(equal, [.025, .975]).tolist()}


def evaluate(cohorts, locked, output):
    source = {"photo_feature_sha256": locked["feature_sha256"]}
    inputs = load_inputs(cohorts, source)
    training, development = (cohorts[name] for name in ("train", "development"))
    people = {row["person"] for row in training}
    priors = {person: medians([row for row in training if row["person"] != person]) for person in people}
    fit_cases = pairs_for(training, priors, inputs)
    primary_fit = [case for case in fit_cases if case["visual_mask"].sum() >= 2]
    time_cfg, time_grid = select(primary_fit, (0.,))
    vision_cfg, vision_grid = select(primary_fit, VISUAL_TEMPERATURES)
    population = medians(training)
    target_cases = pairs_for(development, {row["person"]: population for row in development}, inputs)
    rows = []
    for case in target_cases:
        stamp = {key: value for key, value in case.items() if not isinstance(value, np.ndarray)}
        stamp.update(n_visual_references=int(case["visual_mask"].sum()),
                     valid_visual_references=case["visual_mask"].tolist(), photo_cosine=case["photo_cosine"].tolist(),
                     first_reference=case["history"][0], latest_reference=case["history"][-1],
                     all_earlier_median=median(case["history"]), time_and_menu=predict(case, time_cfg),
                     time_menu_and_photo=(predict(case, vision_cfg)
                                          if case["visual_mask"].sum() >= 2 else predict(case, time_cfg)))
        rows.append(stamp)
    primary = [row for row in rows if row["n_visual_references"] >= 2]
    report = {name: {arm: stats(items, arm) for arm in METHODS} for name, items in
              (("primary", primary), ("all_with_earlier_weight", rows))}
    refs = ("first_reference", "latest_reference", "all_earlier_median", "time_and_menu")
    candidate = report["primary"]["time_menu_and_photo"]
    differences = {name: diff(primary, name) for name in refs}
    good = (candidate["meals"] >= 30 and candidate["participants"] >= 8
            and differences["time_and_menu"]["portion_delta_95"][1] < 0.
            and all(candidate[k] <= .95 * report["primary"][arm][k]
                    for arm in refs for k in ("mae_g", "participant_mae_g")))
    write_new(output / "predictions.json", rows)
    report.update({"training_grid": {"time": {str(k): v for k, v in time_grid.items()},
                                     "vision": {str(k): v for k, v in vision_grid.items()}},
                   "selected": {"time": str(time_cfg), "vision": str(vision_cfg)},
                   "primary_differences": differences, "gate_passed": bool(good), "deployed": False,
                   "holdout_opened": False, "source_rows": len(development),
                   "protocol_sha256": digest(output / "protocol.json"),
                   "predictions_sha256": digest(output / "predictions.json")})
    write_new(output / "result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "training_grid"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cohorts = load_cohorts()
    current = protocol(cohorts)
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=False)
        write_new(args.output / "protocol.json", current)
    else:
        if read(args.output / "protocol.json") != current:
            raise ValueError("Frozen study or source changed")
        evaluate(cohorts, current, args.output)
