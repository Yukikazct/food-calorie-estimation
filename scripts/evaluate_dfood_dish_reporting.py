"""Replay a training-selected DFood-TJ reporting rule before opening weighed answers."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.dfood_reporting import BASE_THRESHOLD, THRESHOLDS, reporting_mask
from score_dfood_photo_menus import compare, summarize
from study_dfood_candidate_ranges import CAL_FEATURE, CAL_WORK, DEV_FEATURE, DEV_WORK, GALLERY, MENU, SET, digest, put, read, utc

RUN = ROOT / "runs/dfood_dish_reporting_v1"
DEFAULT_OUTPUT = RUN / "evaluation"
COHORTS = {"development": (89, 13, 360), "calibration": (69, 10, 271)}
RULES = ("baseline", "uniform", "one_extra")
BASELINE = {"rule": "baseline", "threshold": BASE_THRESHOLD}


def load_selection(training):
    selection_path = training / "selection.json"
    lock = read(training / "selection_lock.json")
    if digest(selection_path) != lock["selection_sha256"]:
        raise ValueError("Training selection has changed since it was sealed")
    selection = read(selection_path)
    best_by_rule = selection["best_by_rule"]
    if set(best_by_rule) != set(RULES) or best_by_rule["baseline"] != BASELINE:
        raise ValueError("Expected one fixed choice per prespecified strategy")
    for rule, choice in best_by_rule.items():
        if choice["rule"] != rule or choice["threshold"] not in THRESHOLDS:
            raise ValueError(f"Invalid frozen rule for {rule}: {choice}")
    selected = selection["selected"]
    if selected != best_by_rule.get(selected["rule"]):
        raise ValueError("Primary selection must be the frozen choice for its strategy")
    choices = {"baseline": BASELINE}
    for rule in RULES[1:]:
        changed = [r for r in selection["grid"] if r["rule"] == rule and r["threshold"] < BASE_THRESHOLD]
        if {r["threshold"] for r in changed} != set(THRESHOLDS) - {BASE_THRESHOLD}:
            raise ValueError(f"Frozen training grid is incomplete for {rule}")
        candidate = min(changed, key=lambda r: (r["inclusive_g_per_portion"], -r["threshold"]))
        choices[rule] = {"rule": rule, "threshold": candidate["threshold"]}
    if selected != choices[selected["rule"]]:
        raise ValueError("The primary selection cannot be replaced by a diagnostic rule")
    return choices, selected


def ordered_proposals(codes, scores, weights, support, setting):
    mask = reporting_mask(scores, weights, support, codes, setting["rule"], setting["threshold"])
    ranked = np.argsort(-scores, kind="stable")
    return [
        {"food_id": int(codes[j]), "estimated_g": float(weights[j]), "score": float(scores[j]),
         "reference_people": int(support[j])}
        for j in ranked if mask[j]
    ]


def menu_identity(proposals):
    return [(item["food_id"], item["estimated_g"]) for item in proposals]


def freeze_predictions(output, training):
    import torch
    from replay_dfood_augmented_menu import cached_views
    from study_dfood_region_bags import data
    from study_dfood_set_prediction import estimate

    choices, selected = load_selection(training)
    if not CAL_FEATURE.is_file():
        raise ValueError("The frozen calibration descriptors are required")
    paths = [
        Path(__file__).resolve(), ROOT / "foodcal/dfood_reporting.py",
        training / "selection.json", training / "selection_lock.json",
        DEV_WORK, CAL_WORK, DEV_FEATURE, CAL_FEATURE, GALLERY, MENU,
        SET / "model.json", SET / "both_locked.json", SET / "rgb/verification.json",
        *(SET / role / "predictions.json" for role in COHORTS),
    ]
    output.mkdir(parents=True, exist_ok=False)
    put(output / "protocol.json", {
        "utc": utc(), "selected_on_training": selected, "strategies": choices,
        "scope": "Existing DFood-TJ development and historical calibration cohorts. No final role. "
                 "Use frozen descriptors extracted from original RGB meals, frozen name heads and the existing nine-peer mass recipe. "
                 "Scores, candidate decisions and weights for both roles are sealed together before weighed answers are opened. "
                 "All automatic suggestions count; no user replies, target grams, or scoring feedback enter predictions. "
                 "Source kcal use the same DFood-TJ recipe density for prediction and scale reference.",
        "diagnostics": "Replay the best non-identity threshold below 0.50 for each alternative, using only the "
                       "frozen training grid and minimizing inclusive grams per portion, ties to the higher threshold. "
                       "This gives distinct arms even when the primary training choice is to leave the menu unchanged.",
        "gate": "Only the overall training-selected rule qualifies. Both cohorts must have strictly fewer missed dishes "
                "and no increase in inclusive grams per true portion or whole-meal kcal MAE. "
                "Other locked strategies remain descriptive and cannot replace it.",
        "bootstrap": "Paired participant-cluster resampling, 4000 draws, seed 20261126, separately by cohort.",
        "sha256": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest(path) for path in paths},
    })
    torch.set_num_threads(2)
    train, dev, _, _, _, _, tensors, _ = data()
    calibration, regions, masks, whole = cached_views()
    cohorts = {
        "development": (dev, tuple(t[len(train):] for t in tensors[:3])),
        "calibration": (calibration, (regions, masks, whole)),
    }
    training_people = {r["group"] for r in train}
    with np.load(GALLERY, allow_pickle=False) as gallery:
        gallery_codes, gallery_people, gallery_weights = gallery["codes"], gallery["people"], gallery["grams"]
    if set(gallery_people) != training_people:
        raise ValueError("Frozen reference gallery and fitting participants differ")
    # For a given dish, the number of distinct positive donors is query-independent.
    # The ranking changes which nine are used, while support is capped at nine.
    support = np.array([
        min(9, len(set(gallery_people[gallery_weights[:, j] > 0])))
        for j in range(len(gallery_codes))
    ])
    baseline_lock = read(SET / "both_locked.json")
    rgb_receipt = read(SET / "rgb/verification.json")
    all_predictions = []
    for role, (rows, features) in cohorts.items():
        expected_meals, expected_people, _ = COHORTS[role]
        people = {r["group"] for r in rows}
        if (len(rows) != expected_meals or len(people) != expected_people or people & training_people
                or len({r["meal"] for r in rows}) != expected_meals):
            raise ValueError(f"Unexpected samples or fitting participants in {role}")
        historical_path = SET / role / "predictions.json"
        if digest(historical_path) != baseline_lock[role] or rgb_receipt[role]["exact_ordered_name_grams"] != expected_meals:
            raise ValueError(f"Historical baseline or original RGB receipt changed for {role}")
        previous = read(historical_path)
        codes, weights, _, scores, threshold = estimate(SET, *features)
        if not np.array_equal(codes, gallery_codes) or threshold != BASE_THRESHOLD:
            raise ValueError("Fixed inference model or dish labels changed")
        for i, (row, historical) in enumerate(zip(rows, previous, strict=True)):
            photo, person, meal = row["photo"], row["group"], row["meal"]
            if (photo, person, meal) != (historical["photo"], historical["person"], historical["meal"]):
                raise ValueError(f"Unexpected prediction identity for {role}/{photo}")
            if digest(ROOT / row["path"]) != row["image_sha256"]:
                raise ValueError(f"Original RGB image changed for {role}/{photo}")
            located = row.get("plate_bbox", True) is not None
            proposals = {
                rule: ordered_proposals(codes, scores[i], weights[i], support, choices[rule]) if located else []
                for rule in RULES
            }
            historical_proposals = historical["suggestions"]["set_prediction"]
            if menu_identity(proposals["baseline"]) != menu_identity(historical_proposals):
                raise ValueError(f"Historical name order or grams failed to reproduce for {role}/{photo}")
            all_predictions.append({
                "role": role, "photo": photo, "person": person, "meal": meal,
                "image_path": row["path"], "image_sha256": row["image_sha256"],
                "located": located, "proposals": proposals,
            })
    expected_total = sum(meals for meals, _, _ in COHORTS.values())
    if len({r["photo"] for r in all_predictions}) != expected_total:
        raise ValueError("The two historical cohorts must contain unique photos")
    put(output / "predictions.json", all_predictions)
    put(output / "prediction_lock.json", {
        "utc": utc(), "meals": expected_total, "protocol_sha256": digest(output / "protocol.json"),
        "predictions_sha256": digest(output / "predictions.json"),
    })
    print(f"Sealed automatic predictions for {expected_total} meals before opening weighed answers", flush=True)


def menu_errors(proposals, actual, density, person):
    predicted = dict(menu_identity(proposals))
    if len(predicted) != len(proposals) or any(not np.isfinite(v) or v <= 0 for v in predicted.values()):
        raise ValueError("Each proposed dish needs a unique positive weight")
    true_names, predicted_names = set(actual), set(predicted)
    hits = true_names & predicted_names
    missing, extra = true_names - predicted_names, predicted_names - true_names
    delta = {code: predicted.get(code, 0) - actual.get(code, 0) for code in sorted(true_names | predicted_names)}
    actual_kcal = sum(actual[code] * density[code] for code in sorted(actual))
    predicted_kcal = sum(predicted[code] * density[code] for code in sorted(predicted))
    return {
        "person": person, "portions": len(actual), "proposals": len(predicted), "matched": len(hits),
        "exact": not missing and not extra, "missed": sorted(missing), "extra": sorted(extra),
        "matched_error_g": sum(abs(delta[code]) for code in sorted(hits)),
        "missed_g": sum(actual[code] for code in sorted(missing)),
        "extra_g": sum(predicted[code] for code in sorted(extra)),
        "all_grams": sum(map(abs, delta.values())),
        "all_kcal": sum(abs(err) * density[code] for code, err in delta.items()),
        "meal_error_g": abs(sum(delta.values())), "meal_error_kcal": abs(predicted_kcal - actual_kcal),
        "predicted_kcal": predicted_kcal,
    }


def totals(records):
    return {
        **summarize(records),
        "missed": sum(len(r["missed"]) for r in records),
        "extra": sum(len(r["extra"]) for r in records),
        "missed_g": sum(r["missed_g"] for r in records),
        "extra_g": sum(r["extra_g"] for r in records),
        "unlocated": sum(not r["located"] for r in records),
    }


def useful_photos(records, selected_rule, density, names):
    def describe(row):
        baseline, challenger = row["errors"]["baseline"], row["errors"][selected_rule]
        before = dict(menu_identity(row["proposals"]["baseline"]))
        after = dict(menu_identity(row["proposals"][selected_rule]))
        return {
            "photo": row["photo"], "image_path": row["image_path"], "person": row["person"],
            "actual_kcal": row["actual_kcal"], "actual_dishes": row["actual_dishes"],
            "baseline_predicted_kcal": baseline["predicted_kcal"], "selected_predicted_kcal": challenger["predicted_kcal"],
            "delta_meal_error_kcal": challenger["meal_error_kcal"] - baseline["meal_error_kcal"],
            "changes": [
                {"food_id": c, "name": names[c], "estimated_g": after[c], "estimated_kcal": after[c] * density[c],
                 "measured_g": row["actual_dishes"].get(c)}
                for c in sorted(after.keys() - before.keys())
            ],
        }

    ordered = sorted(
        (describe(row) for row in records),
        key=lambda r: (r["delta_meal_error_kcal"], r["photo"]),
    )
    return {
        "improved": [row for row in ordered if row["delta_meal_error_kcal"] < 0][:3],
        "worsened": [row for row in reversed(ordered) if row["delta_meal_error_kcal"] > 0][:3],
    }


def score_predictions(output):
    protocol = read(output / "protocol.json")
    lock = read(output / "prediction_lock.json")
    if (digest(output / "protocol.json") != lock["protocol_sha256"]
            or digest(output / "predictions.json") != lock["predictions_sha256"]):
        raise ValueError("Predictions and protocol must be sealed before reading weighed answers")
    for path, expected_hash in protocol["sha256"].items():
        if digest(ROOT / path) != expected_hash:
            raise ValueError(f"Frozen experiment input changed: {path}")
    rows = read(output / "predictions.json")
    expected_total = sum(meals for meals, _, _ in COHORTS.values())
    ids = {r["photo"] for r in rows}
    if len(rows) != expected_total or len(ids) != expected_total or lock["meals"] != expected_total:
        raise ValueError("Scoring requires both complete cohorts")
    if Counter(r["role"] for r in rows) != Counter({role: shape[0] for role, shape in COHORTS.items()}):
        raise ValueError("Unexpected evaluation roles")

    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    truths = {r["id"]: r for r in allowed_table_rows(ids)}
    if set(truths) != ids:
        raise ValueError("Missing original weighed labels")
    menu = read(MENU)
    names = {r["id"]: r["name"] for r in menu}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in menu}
    selected = protocol["selected_on_training"]
    selected_rule = selected["rule"]
    report = {"selected": selected, "strategies": protocol["strategies"], "cohorts": {}}
    details = []
    for role, (meal_count, people_count, portion_count) in COHORTS.items():
        case_rows = [r for r in rows if r["role"] == role]
        case_details = []
        matrix = {rule: [] for rule in RULES}
        for row in case_rows:
            measured = truths[row["photo"]]
            if row["person"] != measured["patient_group"] or set(row["proposals"]) != set(RULES):
                raise ValueError(f"Scoring identities changed for {role}/{row['photo']}")
            actual = {r["food_id"]: r["grams"] for r in measured["portions"]}
            if len(actual) != len(measured["portions"]) or any(not np.isfinite(v) or v <= 0 for v in actual.values()):
                raise ValueError("Measured portions must be unique and have positive grams")
            errors = {}
            for rule, proposals in row["proposals"].items():
                per_meal = menu_errors(proposals, actual, density, row["person"]) | {"located": row["located"]}
                errors[rule] = per_meal
                matrix[rule].append(per_meal)
            case_details.append({
                **row, "actual_dishes": actual, "actual_kcal": sum(actual[c] * density[c] for c in sorted(actual)),
                "errors": errors,
            })
        metrics = {rule: totals(records) for rule, records in matrix.items()}
        historic_file = SET / role / "metrics.json"
        historic = read(historic_file)["metrics"]["set_prediction"]
        baseline = metrics["baseline"]
        if (baseline["meals"], len({r["person"] for r in case_rows}), baseline["portions"]) != (meal_count, people_count, portion_count):
            raise ValueError(f"Weighed denominator changed for {role}")
        if any(not np.isclose(baseline[key], value, atol=1e-9, rtol=1e-12) for key, value in historic.items()):
            raise ValueError(f"Historical baseline metrics did not reproduce for {role}")
        gram = "all_dish_error_g_per_true_portion"
        kcal = "meal_total_mae_kcal"
        strategy_gates = {
            rule: {
                "fewer_missed": metric["missed"] < baseline["missed"],
                "no_increase_inclusive_g": metric[gram] <= baseline[gram],
                "no_increase_meal_kcal": metric[kcal] <= baseline[kcal],
            }
            for rule, metric in metrics.items()
        }
        gate = strategy_gates[selected_rule]
        report["cohorts"][role] = {
            "people": people_count, "metrics": metrics,
            "paired_people_bootstrap_95": {rule: compare(matrix["baseline"], matrix[rule]) for rule in RULES[1:]},
            "gate": gate, "eligible": all(gate.values()), "strategy_gates": strategy_gates,
            "photo_examples_by_strategy": {rule: useful_photos(case_details, rule, density, names) for rule in RULES[1:]},
        }
        details.extend(case_details)
    report["eligible"] = all(role["eligible"] for role in report["cohorts"].values())
    put(output / "per_meal.json", details)
    put(output / "metrics.json", report)
    put(output / "score_lock.json", {
        "utc": utc(), "prediction_lock_sha256": digest(output / "prediction_lock.json"),
        "weighed_source_sha256": digest(CHECKED_TABLE), "metrics_sha256": digest(output / "metrics.json"),
        "per_meal_sha256": digest(output / "per_meal.json"),
    })
    for role, data in report["cohorts"].items():
        for rule, metric in data["metrics"].items():
            print(
                f"{role} {rule}: {metric['matched']} hits, {metric['missed']} misses, {metric['extra']} extras, "
                f"{metric['all_dish_error_g_per_true_portion']:.2f} g/portion, {metric['meal_total_mae_kcal']:.2f} kcal/meal"
            )
    print(f"Overall training selection {selected}: PC release eligible = {report['eligible']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--training", type=Path, default=RUN / "training")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.action == "predict":
        freeze_predictions(args.output.resolve(), args.training.resolve())
    else:
        score_predictions(args.output.resolve())


if __name__ == "__main__":
    main()
