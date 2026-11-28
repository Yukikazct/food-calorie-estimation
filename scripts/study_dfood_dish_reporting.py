"""Select a fixed reporting rule using only the existing DFood training folds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.dfood_reporting import BASE_THRESHOLD, THRESHOLDS, reporting_mask
from prepare_named_rgb_mass import MENU, digest, read, write_new
from replay_dfood_photo_to_meal import CAL
from study_dfood_region_bags import data, run_fold
from study_dfood_set_prediction import AUXILIARY, OUTPUT as PARENT, SINGLE, train_head, utc
from study_dfood_singleton_supervision import single_data


OUT = ROOT / "runs/dfood_dish_reporting_v1/training"
RULE_ORDER = {"baseline": 0, "one_extra": 1, "uniform": 2}
ARMS = (("baseline", BASE_THRESHOLD),) + tuple(
    (rule, threshold)
    for rule in ("uniform", "one_extra")
    for threshold in THRESHOLDS
)


def make_protocol(output):
    scripts = ROOT / "scripts"
    dependencies = (
        Path(__file__), ROOT / "foodcal/dfood_reporting.py", MENU,
        scripts / "study_dfood_set_prediction.py", scripts / "study_dfood_region_bags.py",
        scripts / "study_dfood_singleton_supervision.py",
        scripts / "replay_dfood_photo_to_meal.py",
        PARENT / "selection.json", CAL / "protocol.json", CAL / "train.json",
        CAL / "feature_receipt.json", AUXILIARY / "train_pairs.json", SINGLE / "crop_receipt.json",
    )
    protocol = {
        "utc": utc(),
        "fit_scope": "Four existing out-of-participant training folds; only 418 training meals supply labels.",
        "image_models": {"region_epoch": 36, "set_epoch": 56, "set_head": "four_hidden_exemplars", "set_share": .5},
        "portions": "A median of at most nine different fitting people for the same dish, ranked by their nearest plate.",
        "baseline_threshold": BASE_THRESHOLD,
        "rules": [{"rule": rule, "threshold": threshold} for rule, threshold in ARMS],
        "selection": "Minimize absolute grams across all true and reported names per true portion. Ties favor "
                     "higher threshold, then baseline, one_extra, uniform. Development, calibration and final results never choose the rule.",
        "miss_diagnostics": "Rank and count each baseline miss by distance from the threshold and by same-dish reference support. "
                            "The above-floor recovery counts inspect true labels and are only descriptive upper bounds.",
        "file_sha256": {str(p.relative_to(ROOT)): digest(p) for p in dependencies},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", protocol)


def references(grams, whole, people, fitting, queries):
    ranks = fitting[np.argsort(-(whole[queries] @ whole[fitting].T), axis=1, kind="stable")]
    weights = np.zeros((len(queries), grams.shape[1]), np.float32)
    support = np.zeros(grams.shape[1], dtype=int)
    for j in range(grams.shape[1]):
        measured = grams[:, j] > 0
        support[j] = len(set(people[fitting[measured[fitting]]]))
        if not support[j]:
            continue
        for i, ordered in enumerate(ranks):
            matched = ordered[measured[ordered]]
            _, first = np.unique(people[matched], return_index=True)
            weights[i, j] = np.median(grams[matched[np.sort(first)[:9]], j])
    return weights, support


def metrics(totals):
    portions = totals["actual"]
    meals = totals["meals"]
    if not portions or not meals:
        raise ValueError("Cannot score a training selection without true meals and portions")
    return {
        **totals,
        "inclusive_g_per_portion": totals["absolute_grams"] / portions,
        "inclusive_kcal_per_portion": totals["absolute_dish_kcal"] / portions,
        "meal_g_mae": totals["absolute_meal_grams"] / meals,
        "meal_kcal_mae": totals["absolute_meal_kcal"] / meals,
    }


def update_total(totals, chosen, grams, truth, density):
    actual = truth > 0
    error = chosen * grams - truth
    kcal = error * density
    totals["meals"] += 1
    totals["actual"] += int(actual.sum())
    totals["reported"] += int(chosen.sum())
    totals["hit"] += int((actual & chosen).sum())
    totals["missed"] += int((actual & ~chosen).sum())
    totals["extra"] += int((~actual & chosen).sum())
    totals["exact_menu"] += int(np.array_equal(chosen, actual))
    totals["absolute_grams"] += float(np.abs(error).sum())
    totals["absolute_dish_kcal"] += float(np.abs(kcal).sum())
    totals["absolute_meal_grams"] += float(abs(error.sum()))
    totals["absolute_meal_kcal"] += float(abs(kcal.sum()))


def describe_misses(rows, codes, menu):
    dish_names = {int(r["id"]): r["name"] for r in menu}
    def burden(selected):
        return {
            "portions": len(selected),
            "grams": sum(row["grams"] for row in selected),
            "kcal": sum(row["kcal"] for row in selected),
        }

    bins = {
        "below_grid_floor": [row for row in rows if row["score"] < min(THRESHOLDS)],
        "in_grid_fewer_than_nine_people": [
            row for row in rows if row["score"] >= min(THRESHOLDS) and row["reference_people"] < 9
        ],
        "in_grid_nine_people": [
            row for row in rows if row["score"] >= min(THRESHOLDS) and row["reference_people"] >= 9
        ],
    }
    potential = []
    for threshold in THRESHOLDS:
        uniform = [row for row in rows if row["score"] >= threshold and row["reference_people"] > 0]
        capped = {}
        for row in uniform:
            if row["reference_people"] < 9:
                continue
            # Given correct names, recover the portion with the greatest missing energy.
            if row["photo"] not in capped or row["kcal"] > capped[row["photo"]]["kcal"]:
                capped[row["photo"]] = row
        potential.append({
            "threshold": threshold,
            "uniform_recoverable_label_oracle": burden(uniform),
            "one_extra_upper_bound_at_most_one_real_dish_per_meal": burden(list(capped.values())),
        })
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["food_id"]].append(row)
    dishes = [{"food_id": code, "name": dish_names[code], **burden(grouped[code])} for code in sorted(grouped)]
    dishes.sort(key=lambda row: (-row["kcal"], -row["grams"], row["food_id"]))
    return {
        "score_floor": min(THRESHOLDS),
        "all_misses": burden(rows),
        "by_score_and_support": {key: burden(value) for key, value in bins.items()},
        "threshold_upper_bounds": potential,
        "by_dish_decreasing_missing_kcal": dishes,
        "model_dish_codes": codes.tolist(),
        "misses_decreasing_kcal": sorted(rows, key=lambda row: (-row["kcal"], row["photo"], row["food_id"])),
    }


def study(output):
    make_protocol(output)
    torch.set_num_threads(2)
    train, _, codes, grams, whole, folds, tensors, native = data()
    people = np.asarray([row["group"] for row in train])
    if (len(train), len(set(people)), len(folds)) != (418, 55, 4):
        raise ValueError("Expected exactly 418 training meals, 55 people and four training folds")
    parent = read(PARENT / "selection.json")
    if parent["selected"] != ["four_hidden_exemplars", 56, .5, BASE_THRESHOLD] or parent["folds"] != folds:
        raise ValueError("Parent head or participant fold configuration changed")
    extra = (*single_data(codes), read(AUXILIARY / "train_pairs.json"))
    codes = np.asarray(codes)
    menu = read(MENU)
    density_by_code = {r["id"]: r["kcal_per_100g"] / 100 for r in menu}
    density = np.asarray([density_by_code[c] for c in codes])
    totals = {arm: defaultdict(float) for arm in ARMS}
    fold_records, rows, misses = [], [], []
    seen: set[int] = set()
    for number, held in enumerate(folds, 1):
        evaluate = np.asarray([r["validation_group"] in held for r in train])
        fitting, queries = np.flatnonzero(~evaluate), np.flatnonzero(evaluate)
        if set(people[fitting]) & set(people[queries]) or seen.intersection(queries):
            raise ValueError("Fitting/evaluation participants overlap or a photo was evaluated twice")
        seen.update(queries.tolist())
        region_scores = run_fold(train, fitting, queries, tensors, native, True, [36])[36]
        set_scores, _ = train_head("four_hidden_exemplars", train, fitting, queries, tensors, native, extra, [56])
        scores = (region_scores + set_scores[56]) / 2
        weights, support = references(grams, whole, people, fitting, queries)
        for i, idx in enumerate(queries):
            truth = grams[idx]
            row = train[idx]
            rows.append({
                "fold": number, "photo": row["photo"], "participant": row["group"],
                "scores": scores[i].tolist(), "estimates_g": weights[i].tolist(),
                "truth_g": truth.tolist(),
            })
            masks = {arm: reporting_mask(scores[i], weights[i], support, codes, *arm) for arm in ARMS}
            for arm, mask in masks.items():
                update_total(totals[arm], mask, weights[i], truth, density)
            baseline_misses = (truth > 0) & ~masks[("baseline", BASE_THRESHOLD)]
            ranks = np.empty(len(codes), dtype=int)
            ranks[np.argsort(-scores[i], kind="stable")] = np.arange(1, len(codes) + 1)
            for j in np.flatnonzero(baseline_misses):
                misses.append({
                    "photo": row["photo"], "participant": row["group"], "food_id": int(codes[j]),
                    "score": float(scores[i, j]), "rank": int(ranks[j]),
                    "reference_people": int(support[j]), "grams": float(truth[j]),
                    "kcal": float(truth[j] * density[j]),
                })
        fold_records.append({
            "fold": number, "fitting_people": len(set(people[fitting])),
            "query_people": sorted(set(people[queries])), "queries": len(queries),
            "reference_people_by_code": support.tolist(),
        })
        print(f"Scored training fold {number}/{len(folds)} ({len(queries)} meals)", flush=True)

    if len(seen) != len(train):
        raise ValueError("A training meal did not receive an out-of-fold result")
    baseline = totals[("baseline", BASE_THRESHOLD)]
    original = next(row["counts"] for row in parent["grid"] if row["parameters"] == parent["selected"])
    observed = [baseline[key] for key in ("absolute_grams", "actual", "hit", "reported")]
    if not np.allclose(observed, original, atol=1e-5, rtol=0):
        raise ValueError(f"Existing baseline did not reproduce: observed {observed}, expected {original}")
    ranked = sorted(ARMS, key=lambda arm: (totals[arm]["absolute_grams"], -arm[1], RULE_ORDER[arm[0]]))
    rule, threshold = ranked[0]
    best_by_rule = {}
    for method in ("baseline", "uniform", "one_extra"):
        next_rule, next_threshold = next(arm for arm in ranked if arm[0] == method)
        best_by_rule[method] = {"rule": next_rule, "threshold": next_threshold}
    selection = {
        "utc": utc(), "selected": {"rule": rule, "threshold": threshold},
        "best_by_rule": best_by_rule,
        "verified_baseline_counts": observed, "folds": fold_records,
        "grid": [{"rule": arm[0], "threshold": arm[1], **metrics(totals[arm])} for arm in ranked],
    }
    write_new(output / "selection.json", selection)
    write_new(output / "miss_analysis.json", describe_misses(misses, codes, menu))
    with (output / "fold_predictions.jsonl").open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    write_new(output / "selection_lock.json", {
        "utc": utc(), "protocol_sha256": digest(output / "protocol.json"),
        "selection_sha256": digest(output / "selection.json"),
        "miss_analysis_sha256": digest(output / "miss_analysis.json"),
        "fold_predictions_sha256": digest(output / "fold_predictions.jsonl"),
    })
    print("Selected from training folds:", selection["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="new training output directory")
    study(parser.parse_args().output)
