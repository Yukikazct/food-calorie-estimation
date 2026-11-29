"""Seal paired DFood forecasts before scoring either arm against the weighed answers."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from confirm_dfood_set_prediction_heldout import MENU, RESAMPLES, ROOT, SEED, digest, utc
from score_dfood_set_prediction_heldout import (
    COLUMNS, COUNT_COLUMNS, evaluate_photo, quantities,
)


ARMS = ("baseline", "energy_weighted")
PHASES = {
    "development": {"development": (89, 13, 360), "calibration": (69, 10, 271)},
    "heldout": {"heldout": (98, 12, 376)},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def expected_counts(phase, expected):
    roles = PHASES[phase]
    if expected is None:
        return roles
    if set(expected) != set(roles):
        raise ValueError(f"Expected cohort roles: {', '.join(roles)}")
    for role, counts in expected.items():
        meals, people, portions = counts
        if (type(meals) is not int or type(people) is not int or not 1 <= people <= meals
                or (portions is not None and (type(portions) is not int or portions < meals))):
            raise ValueError(f"Invalid meal, participant or portion counts for {role}")
    return expected


def candidate_map(items):
    candidates = {}
    for item in items:
        food_id, grams = item["food_id"], item["estimated_g"]
        if (type(food_id) is not int or food_id < 0 or food_id in candidates
                or type(grams) not in (int, float) or not math.isfinite(grams) or grams <= 0):
            raise ValueError("Every candidate must have a unique nonnegative food ID and finite positive grams")
        candidates[food_id] = grams
    return candidates


def validate_forecasts(rows, counts, *, check_images):
    cases = defaultdict(list)
    for key in ("photo", "meal", "image_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in paired predictions")
    for row in rows:
        role = row["role"]
        if role not in counts or not all(isinstance(row[k], str) and row[k]
                                        for k in ("photo", "meal", "person", "image_path", "image_sha256")):
            raise ValueError("Invalid photo identity or role")
        cases[role].append(row)
        if check_images and digest(ROOT / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"Frozen RGB image changed for {row['photo']}")
        arms = row["proposals"]
        if set(arms) != set(ARMS):
            raise ValueError(f"Paired forecasts must include {ARMS}")
        baseline, weighted = (candidate_map(arms[arm]) for arm in ARMS)
        if any(baseline[k] != weighted[k] for k in baseline.keys() & weighted.keys()):
            raise ValueError("Both arms must use identical estimates for common food IDs")
        if row.get("located") is False and (baseline or weighted):
            raise ValueError("An unlocated plate cannot have any candidates")
    participants = set()
    components = set()
    for role, (meals, people, _) in counts.items():
        case_people = {r["person"] for r in cases[role]}
        case_components = {r["component"] for r in cases[role] if r.get("component")}
        if len(cases[role]) != meals or len(case_people) != people:
            raise ValueError(f"Frozen meal or participant denominator changed for {role}")
        if participants & case_people or components & case_components:
            raise ValueError(f"Participants or source components cross cohort roles for {role}")
        participants.update(case_people)
        components.update(case_components)
    return cases


def load_sealed(output, phase, development=None):
    protocol_path = output / "protocol.json"
    receipt_path = output / "prediction_lock.json"
    forecasts_path = output / "predictions.json"
    protocol = read(protocol_path)
    receipt = read(receipt_path)
    if (protocol.get("phase") != phase or receipt["protocol_sha256"] != digest(protocol_path)
            or receipt["predictions_sha256"] != digest(forecasts_path)
            or protocol["scorer_sha256"] != digest(Path(__file__))):
        raise ValueError("Prediction and scoring protocol must match the original lock")
    if phase == "heldout":
        gate = require_development_gate(development, protocol["provenance"])
        if protocol["development_score_lock_sha256"] != gate:
            raise ValueError("The development decision has changed since heldout prediction")
        development_protocol = read(development / "protocol.json")
        if protocol["menu_sha256"] != development_protocol["menu_sha256"]:
            raise ValueError("Heldout scoring must use the development nutrition densities")
    rows = read(forecasts_path)
    cases = validate_forecasts(rows, expected_counts(phase, protocol["expected"]), check_images=False)
    return protocol, rows, cases


def require_development_gate(development, provenance=None):
    if development is None:
        raise ValueError("Heldout scoring requires the sealed development and calibration decision")
    development = Path(development)
    protocol, _, _ = load_sealed(development, "development")
    lock_path = development / "score_lock.json"
    lock = read(lock_path)
    metrics = development / "metrics.json"
    if (lock["prediction_lock_sha256"] != digest(development / "prediction_lock.json")
            or lock["metrics_sha256"] != digest(metrics)):
        raise ValueError("Development decision changed after scoring")
    if provenance is not None and protocol["provenance"] != provenance:
        raise ValueError("Heldout model provenance differs from the screened development comparison")
    report = read(metrics)
    if not report["eligible"] or any(not report["cohorts"][role]["eligible"] for role in PHASES["development"]):
        raise ValueError("Both development and calibration must pass before opening the heldout cohort")
    return digest(lock_path)


def seal_predictions(output, rows, provenance, *, phase="development", development=None,
                     expected=None, truth=None, menu=None):
    output = Path(output)
    development = Path(development) if development is not None else None
    if expected is not None and truth is None:
        raise ValueError("Non-historical cohorts require an explicit weighed reference source")
    counts = expected_counts(phase, expected)
    cases = validate_forecasts(rows, counts, check_images=True)
    gate = require_development_gate(development, provenance) if phase == "heldout" else None
    menu = (Path(menu) if menu is not None else MENU).resolve()
    if truth is None and menu != MENU.resolve():
        raise ValueError("Historical references require the original menu")
    menu_sha256 = digest(menu)
    if phase == "heldout":
        development_protocol, development_rows, _ = load_sealed(development, "development")
        if menu_sha256 != development_protocol["menu_sha256"]:
            raise ValueError("Heldout candidates must use the screened nutrition table")
        for key in ("photo", "person", "meal", "image_sha256", "component"):
            previous = {r[key] for r in development_rows if r.get(key)}
            if any(row.get(key) in previous for row in cases["heldout"]):
                raise ValueError(f"Development and heldout cohorts share {key}")
    protocol = {
        "phase": phase, "utc": utc(), "expected": counts, "provenance": provenance,
        "truth": str(Path(truth).resolve()) if truth is not None else None,
        "menu": str(menu), "menu_sha256": menu_sha256, "scorer_sha256": digest(Path(__file__)),
        "development_score_lock_sha256": gate,
        "gate": "Weighted meal kcal MAE must decrease and inclusive grams per true portion must not increase.",
        "bootstrap": {"draws": RESAMPLES, "seed": SEED, "resampling_unit": "participant",
                      "difference": "energy_weighted - baseline"},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", protocol)
    write_new(output / "predictions.json", rows)
    write_new(output / "prediction_lock.json", {
        "utc": utc(), "protocol_sha256": digest(output / "protocol.json"),
        "predictions_sha256": digest(output / "predictions.json"),
    })


def weighed_references(protocol, forecasts, menu):
    if protocol["truth"] is None:
        from audit_dfood_tj import TRUTH_SHA256
        from score_dfood_set_prediction_heldout import ground_truth

        measured, density = ground_truth(forecasts)
        return measured, density, TRUTH_SHA256

    truth = Path(protocol["truth"])
    truth_sha256 = digest(truth)
    rows = read(truth)
    if truth_sha256 != digest(truth):
        raise ValueError("Weighed references changed while loading")
    reference = {r["id"]: r for r in rows}
    if len(reference) != len(rows) or reference.keys() != {r["photo"] for r in forecasts}:
        raise ValueError("Every forecast must have exactly one weighed reference")
    measured = {}
    for row in forecasts:
        photo = row["photo"]
        record = reference[photo]
        if row["person"] != record["patient_group"] or not record["portions"]:
            raise ValueError(f"Weighed reference belongs to the wrong participant or is empty for {photo}")
        measured[photo] = candidate_map(
            {"food_id": r["food_id"], "estimated_g": r["grams"]} for r in record["portions"]
        )
    return measured, {r["id"]: r["kcal_per_100g"] / 100 for r in menu}, truth_sha256


def summarize_cohort(rows):
    """Aggregate errors and resample the same participant clusters in both arms."""
    people = sorted({r["person"] for r in rows})
    person_index = {person: i for i, person in enumerate(people)}
    indices = np.random.default_rng(SEED).integers(0, len(people), size=(RESAMPLES, len(people)))
    stats = {}
    draws = {}
    for arm in ARMS:
        grouped = np.zeros((len(people), len(COLUMNS)))
        for row in rows:
            grouped[person_index[row["person"]]] += [row["errors"][arm][key] for key in COLUMNS]
        totals = grouped.sum(axis=0)
        point = {key: int(n) if key in COUNT_COLUMNS else float(n) for key, n in zip(COLUMNS, totals, strict=True)}
        ratios = {key: float(n) if np.isfinite(n) else None for key, n in quantities(totals).items()}
        stats[arm] = point | ratios
        draws[arm] = quantities(grouped[indices].sum(axis=1))
    baseline, weighted = ARMS
    intervals = {}
    for metric in draws[baseline]:
        diffs = draws[weighted][metric] - draws[baseline][metric]
        finite = diffs[np.isfinite(diffs)]
        a, b = stats[baseline][metric], stats[weighted][metric]
        intervals[metric] = {
            "difference": b - a if a is not None and b is not None else None,
            "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else None,
            "valid_draws": int(finite.size),
        }
    gate = {
        "lower_meal_mae_kcal": stats[weighted]["meal_mae_kcal"] < stats[baseline]["meal_mae_kcal"],
        "no_increase_inclusive_g": stats[weighted]["inclusive_g"] <= stats[baseline]["inclusive_g"],
    }
    return {"people": len(people), "metrics": stats, "paired_weighted_minus_baseline_95": intervals,
            "gate": gate, "eligible": all(gate.values())}


def representative_photos(rows, names):
    examples = {"recovered_dish": [], "new_false_positive": [], "both_failed": []}
    for row in rows:
        weighed = row["weighed"]
        previous, revised = (candidate_map(row["proposals"][arm]) for arm in ARMS)
        recovered = (revised.keys() - previous.keys()) & weighed.keys()
        added_false = revised.keys() - previous.keys() - weighed.keys()
        both_failed = set()
        if not any(row["errors"][arm]["complete"] for arm in ARMS):
            both_failed = (weighed.keys() - (previous.keys() & revised.keys())) | (
                (previous.keys() | revised.keys()) - weighed.keys()
            )
        before, after = (row["errors"][arm]["meal_abs_kcal"] for arm in ARMS)
        case = {"photo": row["photo"], "image_path": row["image_path"], "role": row["role"],
                "meal_abs_kcal_before": before, "meal_abs_kcal_after": after}
        for kind, dishes in zip(examples, (recovered, added_false, both_failed), strict=True):
            if dishes:
                examples[kind].append(case | {"dishes": [{"id": food, "name": names[food]} for food in sorted(dishes)]})

    def delta(case):
        return case["meal_abs_kcal_after"] - case["meal_abs_kcal_before"]

    return {
        "recovered_dish": sorted(examples["recovered_dish"], key=lambda c: (delta(c), c["photo"]))[:3],
        "new_false_positive": sorted(examples["new_false_positive"], key=lambda c: (-delta(c), c["photo"]))[:3],
        "both_failed": sorted(examples["both_failed"], key=lambda c: (-min(c["meal_abs_kcal_before"],
                                                                       c["meal_abs_kcal_after"]), c["photo"]))[:3],
    }


def score_predictions(output, *, phase="development", development=None):
    output = Path(output)
    development = Path(development) if development is not None else None
    protocol, forecasts, cases = load_sealed(output, phase, development)
    for row in forecasts:
        if digest(ROOT / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"Frozen RGB image changed for {row['photo']}")
    menu_path = Path(protocol["menu"])
    if digest(menu_path) != protocol["menu_sha256"]:
        raise ValueError("Nutrition table changed after predictions were sealed")
    menu = read(menu_path)
    entries = {entry["id"]: entry["name"] for entry in menu}
    if len(entries) != len(menu):
        raise ValueError("Invalid duplicate ID in the nutrition table")
    measured, density, truth_sha256 = weighed_references(protocol, forecasts, menu)
    if any(not math.isfinite(v) or not 0 < v <= 10 for v in density.values()):
        raise ValueError("Invalid kcal per gram in the nutrition table")
    report = {"phase": phase, "reference": "Official weighed grams times fixed recipe density",
              "cohorts": {}}
    per_meal = []
    for role, rows in cases.items():
        scored = []
        for row in rows:
            weighed = measured[row["photo"]]
            errors = {}
            for arm in ARMS:
                proposals = row["proposals"][arm]
                missing_densities = (weighed.keys() | candidate_map(proposals).keys()) - density.keys()
                if missing_densities:
                    raise ValueError(f"Missing recipe density for IDs {sorted(missing_densities)}")
                errors[arm] = evaluate_photo(weighed, proposals, density)
            scored.append(row | {"weighed": weighed, "errors": errors})
        expected_portions = protocol["expected"][role][2]
        if expected_portions is not None and sum(len(r["weighed"]) for r in scored) != expected_portions:
            raise ValueError(f"Weighed denominator changed for {role}")
        report["cohorts"][role] = summarize_cohort(scored)
        per_meal.extend(scored)
    report["eligible"] = all(result["eligible"] for result in report["cohorts"].values())
    report["examples"] = representative_photos(per_meal, entries)
    identities = ("role", "photo", "person", "meal")
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*identities, "arm", *COLUMNS])
        table.writeheader()
        for row in per_meal:
            for arm in ARMS:
                table.writerow({k: row[k] for k in identities} | {"arm": arm} | row["errors"][arm])
    write_new(output / "per_meal.json", per_meal)
    write_new(output / "metrics.json", report)
    write_new(output / "score_lock.json", {
        "utc": utc(), "prediction_lock_sha256": digest(output / "prediction_lock.json"),
        "truth_sha256": truth_sha256, "metrics_sha256": digest(output / "metrics.json"),
        "per_meal_sha256": digest(output / "per_meal.json"),
        "per_meal_csv_sha256": digest(output / "per_meal.csv"),
    })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory of sealed forecasts")
    parser.add_argument("--phase", choices=PHASES, default="development")
    parser.add_argument("--development", type=Path, help="Sealed development review for a heldout comparison")
    args = parser.parse_args()
    print(json.dumps(score_predictions(args.output, phase=args.phase, development=args.development),
                     ensure_ascii=False, indent=2, allow_nan=False))
