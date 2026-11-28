"""Separate DFood menu and gram errors on the frozen development and calibration trays."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, menu_identity, totals
from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows
from replay_dfood_augmented_menu import cached_views
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import MENU, SET, digest, put, read


SOURCE = ROOT / "runs/dfood_dish_reporting_v1/evaluation"
OUT = ROOT / "runs/dfood_error_budget_v1"
ARMS = ("baseline", "oracle_matched_grams", "oracle_known_dish_names")


def proposal(dish, grams):
    return {"food_id": int(dish), "estimated_g": float(grams)}


def report(output):
    import torch
    from study_dfood_region_bags import data
    from study_dfood_set_prediction import estimate

    source = SOURCE / "predictions.json"
    if digest(source) != read(SOURCE / "prediction_lock.json")["predictions_sha256"]:
        raise ValueError("Frozen menu reports changed")
    frozen = {(r["role"], r["photo"]): r for r in read(source)}
    torch.set_num_threads(2)
    train, dev, _, _, _, _, tensors, _ = data()
    calibration, regions, masks, whole = cached_views()
    cohorts = {"development": (dev, tuple(v[len(train):] for v in tensors[:3])),
               "calibration": (calibration, (regions, masks, whole))}
    fitting_people = {r["group"] for r in train}
    estimates = {}
    output.mkdir(parents=True, exist_ok=False)
    # Freeze the full-menu estimate vector for every tray, including all unreported names.
    for role, (rows, features) in cohorts.items():
        if any(r["group"] in fitting_people for r in rows):
            raise ValueError("A holdout participant occurs in training")
        codes, grams, _, scores, threshold = estimate(SET, *features)
        for i, row in enumerate(rows):
            locked = frozen[(role, row["photo"])]
            image = ROOT / locked["image_path"]
            if (row["group"] != locked["person"] or digest(image) != locked["image_sha256"]):
                raise ValueError("Frozen source photo changed")
            baseline = [proposal(codes[j], grams[i, j]) for j in np.argsort(-scores[i], kind="stable")
                        if scores[i, j] >= threshold and grams[i, j] > 0] if locked["located"] else []
            if menu_identity(baseline) != menu_identity(locked["proposals"]["baseline"]):
                raise ValueError("Frozen baseline order or grams differ")
            estimates[row["photo"]] = {
                "role": role, "person": row["group"], "located": locked["located"], "baseline": baseline,
                "same_dish_grams": {int(code): float(g) for code, g in zip(codes, grams[i], strict=True)
                                    if locked["located"] and np.isfinite(g) and g > 0},
            }
    put(output / "predictions.json", estimates)
    put(output / "prediction_lock.json", {
        "predictions_sha256": digest(output / "predictions.json"), "baseline_sha256": digest(source),
        "model_sha256": digest(SET / "model.json"),
    })
    truth = {r["id"]: r for r in allowed_table_rows(set(estimates))}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    results = {}
    for role, (n, people, portion_count) in COHORTS.items():
        scores = defaultdict(list)
        unestimated_names = 0
        parts = defaultdict(float)
        for photo, controls in estimates.items():
            if controls["role"] != role:
                continue
            record = truth[photo]
            if controls["person"] != record["patient_group"]:
                raise ValueError("Frozen weighing belongs to a different participant")
            actual = {r["food_id"]: r["grams"] for r in record["portions"]}
            proposed = dict(menu_identity(controls["baseline"]))
            known = controls["same_dish_grams"]
            hits = proposed.keys() & actual.keys()
            extra, missed = proposed.keys() - actual.keys(), actual.keys() - proposed.keys()
            arms = {
                "baseline": controls["baseline"],
                "oracle_matched_grams": [proposal(c, actual[c] if c in hits else g) for c, g in proposed.items()],
                "oracle_known_dish_names": [proposal(c, known[c]) for c in actual if c in known],
            }
            unestimated_names += len(actual.keys() - known.keys())
            for arm in ARMS:
                scores[arm].append(menu_errors(arms[arm], actual, density, controls["person"])
                                   | {"located": controls["located"]})
            pieces = (("matched", [(c, abs(actual[c] - proposed[c])) for c in hits]),
                      ("missed", [(c, actual[c]) for c in missed]),
                      ("extra", [(c, proposed[c]) for c in extra]))
            for name, contributions in pieces:
                parts[f"{name}_g"] += sum(g for _, g in contributions)
                parts[f"{name}_kcal"] += sum(density[c] * g for c, g in contributions)
        base = scores["baseline"]
        if (len(base), len({r["person"] for r in base}), sum(r["portions"] for r in base)) != (n, people, portion_count):
            raise ValueError("Frozen cohort size changed")
        summary = {arm: totals(scores[arm]) for arm in ARMS}
        for measure, key in (("g", "all_dish_error_g_per_true_portion"), ("kcal", "all_dish_error_kcal_per_true_portion")):
            total = sum(parts[f"{name}_{measure}"] for name in ("matched", "missed", "extra"))
            if abs(total / portion_count - summary["baseline"][key]) > 1e-9:
                raise ValueError("Attribution and total error disagree")
            parts[f"name_error_share_{measure}"] = (total - parts[f"matched_{measure}"]) / total
        results[role] = {
            "source_recipes": summary, "absolute_error_budget": dict(parts), "correct_names_without_reference": unestimated_names,
            "oracle_minus_baseline_paired_95": {arm: compare(scores["baseline"], scores[arm]) for arm in ARMS[1:]},
        }
    put(output / "metrics.json", {
        "purpose": "Diagnostic only. Perfect weights on matched names and supplied exact dish names are distinct "
                   "counterfactuals. False positive weights and missed items stay as observed in the first arm. "
                   "In the second arm, all weights come from existing photo-based same-dish lookup with unchanged "
                   "recipe densities. Unsupported items count as missed. No final or commercial data is scored.",
        "reference_sha256": digest(CHECKED_TABLE), "cohorts": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    report(parser.parse_args().output)
