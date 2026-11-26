"""Score sealed photo-only dish names and weights against all measured dishes in a meal."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from prepare_named_rgb_mass import HISTORY, MENU, digest, read, write_new


def references():
    source = HISTORY / "cohort_development.jsonl"
    if digest(source) != read(HISTORY / "cohort_receipt.json")["role_artifact_hashes"][source.name]:
        raise ValueError("Development scale records changed")
    meals = defaultdict(dict)
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row["food_id"] in meals[row["id"]]:
            raise ValueError("Duplicate weighed dish within a meal")
        meals[row["id"]][row["food_id"]] = row["grams"]
    return {p: values for p, values in meals.items() if 3 <= len(values) <= 5}, source


def summarize(rows):
    n = sum(r["portions"] for r in rows)
    hits = sum(r["matched"] for r in rows)
    guesses = sum(r["proposals"] for r in rows)
    return {"meals": len(rows), "portions": n, "proposed": guesses, "matched": hits,
            "precision": hits / guesses if guesses else None, "recall": hits / n,
            "f1": 2 * hits / (n + guesses), "exact_menus": sum(r["exact"] for r in rows),
            "matched_mae_g": sum(r["matched_error_g"] for r in rows) / hits if hits else None,
            "all_dish_error_g_per_true_portion": sum(r["all_grams"] for r in rows) / n,
            "all_dish_error_kcal_per_true_portion": sum(r["all_kcal"] for r in rows) / n,
            "meal_total_mae_g": sum(r["meal_error_g"] for r in rows) / len(rows),
            "meal_total_mae_kcal": sum(r["meal_error_kcal"] for r in rows) / len(rows)}


def compare(incumbent, challenger):
    people = sorted({r["person"] for r in incumbent})
    def grouped(rows):
        return np.array([[sum(r[key] for r in rows if r["person"] == group)
                          for key in ("portions", "all_grams", "all_kcal", "meal_error_kcal")]
                         + [sum(r["person"] == group for r in rows)] for group in people])
    indices = np.random.default_rng(20261126).integers(0, len(people), size=(4000, len(people)))
    a, b = [grouped(rows)[indices].sum(axis=1) for rows in (incumbent, challenger)]
    output = {}
    for name, num, den in [("g_per_portion", 1, 0), ("kcal_per_portion", 2, 0), ("kcal_per_meal", 3, 4)]:
        output[name] = np.quantile(b[:, num]/b[:, den] - a[:, num]/a[:, den], [.025, .975]).tolist()
    return output


def main(directory):
    path = directory / "predictions.json"
    if digest(path) != read(directory / "prediction_receipt.json")["sha256"]:
        raise ValueError("Predict first and seal the output")
    rows = read(path)
    truth, source = references()
    densities = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    if len(rows) != len(truth) or {r["photo"] for r in rows} != truth.keys():
        raise ValueError("Denominator differs from the original 89 meals")
    arms = list(rows[0]["suggestions"])
    records = defaultdict(list)
    for row in rows:
        if set(row["suggestions"]) != set(arms):
            raise ValueError("Missing comparison arm")
        actual = truth[row["photo"]]
        for arm, guesses in row["suggestions"].items():
            pred = {g["food_id"]: g["estimated_g"] for g in guesses}
            if len(pred) != len(guesses) or any(not (v and np.isfinite(v) and v > 0) for v in pred.values()):
                raise ValueError("Each proposed dish needs a unique positive mass")
            common = actual.keys() & pred.keys()
            delta = {c: pred.get(c, 0.) - actual.get(c, 0.) for c in actual.keys() | pred.keys()}
            records[arm].append({"photo": row["photo"], "person": row["person"], "portions": len(actual),
                "proposals": len(pred), "matched": len(common), "exact": pred.keys() == actual.keys(),
                "matched_error_g": sum(abs(delta[c]) for c in common), "all_grams": sum(map(abs,delta.values())),
                "all_kcal": sum(abs(error)*densities[c] for c,error in delta.items()),
                "meal_error_g": abs(sum(delta.values())),
                "meal_error_kcal": abs(sum(error*densities[c] for c,error in delta.items()))})
    report = {arm: summarize(r) for arm, r in records.items()}
    write_new(directory / "meal_errors.json", records)
    write_new(directory / "metrics.json", {"metrics": report, "reference_arm": arms[0],
        "paired_people_bootstrap_95": {arm: compare(records[arms[0]], records[arm]) for arm in arms[1:]},
        "predictions_sha256": digest(path), "truth_sha256": digest(source), "densities_sha256": digest(MENU)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
