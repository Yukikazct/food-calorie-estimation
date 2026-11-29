"""Decompose previously scored DFood forecasts by dish and serving size."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from score_dfood_energy_loss import ARMS, RESAMPLES, SEED, candidate_map, digest, load_sealed, read, write_new


GRAM_BANDS = ("under_50", "50_to_under_100", "100_to_under_150", "at_least_150")
PORTION_FIELDS = (
    "measured", "reported", "matched", "missed", "extra", "matched_abs_g", "matched_abs_kcal",
    "matched_signed_kcal", "missed_g", "missed_kcal", "extra_g", "extra_kcal",
)


def scored_source(directory, development):
    paths = {name: directory / name for name in (
        "protocol.json", "prediction_lock.json", "score_lock.json", "per_meal.json", "metrics.json",
    )}
    phase = read(paths["protocol.json"])["phase"]
    protocol, predictions, _ = load_sealed(directory, phase, development)
    lock = read(paths["score_lock.json"])
    for file_name, key in (("prediction_lock.json", "prediction_lock_sha256"),
                           ("per_meal.json", "per_meal_sha256"), ("metrics.json", "metrics_sha256")):
        if digest(paths[file_name]) != lock[key]:
            raise ValueError(f"Scoring lock failed for {paths[file_name]}")
    menu_path = Path(protocol["menu"])
    if digest(menu_path) != protocol["menu_sha256"]:
        raise ValueError("Recipe densities changed after scoring")
    rows = read(paths["per_meal.json"])
    if len(rows) != len(predictions) or any(
        {key: value for key, value in row.items() if key not in ("errors", "weighed")} != forecast
        for row, forecast in zip(rows, predictions, strict=True)
    ):
        raise ValueError("Scored records do not match the sealed predictions")
    menu = {entry["id"]: entry for entry in read(menu_path)}
    return rows, menu, read(paths["metrics.json"])["cohorts"], {
        "score_lock_sha256": digest(paths["score_lock.json"]),
        "truth_sha256": lock["truth_sha256"], "menu_sha256": protocol["menu_sha256"],
        "phase": phase, "provenance": protocol["provenance"],
    }


def band(grams):
    return GRAM_BANDS[sum(grams >= cutoff for cutoff in (50, 100, 150))]


def portion(measured, predicted, kcal_per_g):
    if measured is None:
        return Counter(reported=1, extra=1, extra_g=predicted, extra_kcal=predicted * kcal_per_g)
    if predicted is None:
        return Counter(measured=1, missed=1, missed_g=measured, missed_kcal=measured * kcal_per_g)
    diff = predicted - measured
    return Counter(measured=1, reported=1, matched=1, matched_abs_g=abs(diff),
                   matched_abs_kcal=abs(diff) * kcal_per_g, matched_signed_kcal=diff * kcal_per_g)


def fraction(value, denominator):
    return value / denominator if denominator else None


def portion_summary(counts):
    return {key: counts[key] for key in PORTION_FIELDS} | {
        "missed_rate_of_measured": fraction(counts["missed"], counts["measured"]),
        "extra_rate_of_reported": fraction(counts["extra"], counts["reported"]),
        "matched_mae_g": fraction(counts["matched_abs_g"], counts["matched"]),
    }


def summarize(rows, menu, official, arm, supported_codes=None):
    counts = Counter()
    dishes = defaultdict(Counter)
    weighed_sizes = {size: Counter() for size in GRAM_BANDS}
    extra_sizes = {size: Counter() for size in GRAM_BANDS}
    people = defaultdict(lambda: np.zeros(4))
    meal_abs_total = signed_total = 0.
    for row in rows:
        measured = {int(code): grams for code, grams in row["weighed"].items()}
        predicted = candidate_map(row["proposals"][arm])
        meal = Counter()
        for code in measured.keys() | predicted.keys():
            actual, estimate = measured.get(code), predicted.get(code)
            loss = portion(actual, estimate, menu[code]["kcal_per_100g"] / 100)
            meal.update(loss)
            dishes[code].update(loss)
            if actual is None:
                extra_sizes[band(estimate)].update(loss)
            else:
                weighed_sizes[band(actual)].update(loss)
        counts.update(meal)
        signed = meal["matched_signed_kcal"] - meal["missed_kcal"] + meal["extra_kcal"]
        score = row["errors"][arm]
        if not math.isclose(abs(signed), score["meal_abs_kcal"], abs_tol=1e-9):
            raise ValueError(f"Cannot reconstruct the meal error for {row['photo']}")
        meal_abs_total += abs(signed)
        signed_total += signed
        # The correction thought experiments use the same participants and meals.
        people[row["person"]] += (
            abs(signed), abs(meal["extra_kcal"] - meal["missed_kcal"]), abs(meal["matched_signed_kcal"]), 1,
        )
    official_values = {key: official[key] for key in (
        "reported", "matched", "missed", "extra", "matched_abs_kcal", "missed_kcal", "extra_kcal",
    )} | {"measured": official["portions"]}
    if any(not math.isclose(counts[key], value, abs_tol=1e-9) for key, value in official_values.items()):
        raise ValueError(f"Portion accounting for {arm} disagrees with the sealed score")
    if not math.isclose(meal_abs_total / len(rows), official["meal_mae_kcal"], abs_tol=1e-9):
        raise ValueError(f"Meal MAE for {arm} disagrees with the sealed score")
    per_dish_abs = {name: counts[f"{name}_kcal"] for name in ("matched_abs", "missed", "extra")}
    portion_abs_total = sum(per_dish_abs.values())
    grouped = np.stack([people[key] for key in sorted(people)])
    rng = np.random.default_rng(SEED)
    resampled = grouped[rng.integers(0, len(grouped), size=(RESAMPLES, len(grouped)))].sum(axis=1)
    total = grouped.sum(axis=0)
    counterfactuals = {}
    for i, name in enumerate(("fix_matched_grams_only", "remove_extras_and_restore_missed_at_true_grams"), start=1):
        counterfactuals[name] = {
            "meal_mae_kcal": total[i] / total[-1],
            "change_from_observed_kcal": (total[i] - total[0]) / total[-1],
            "change_bootstrap_95": np.quantile((resampled[:, i] - resampled[:, 0]) / resampled[:, -1],
                                               [.025, .975]).tolist(),
        }
    result = {
        "portion_totals": portion_summary(counts),
        "whole_meal_mae_kcal": meal_abs_total / len(rows),
        "whole_meal_signed_bias_kcal": signed_total / len(rows),
        "dish_absolute_kcal_sums": per_dish_abs,
        "dish_absolute_kcal_shares": {key: fraction(value, portion_abs_total) for key, value in per_dish_abs.items()},
        "absolute_dish_error_cancelled_in_meal_totals_kcal": portion_abs_total - meal_abs_total,
        "counterfactuals": counterfactuals,
        "by_dish": [
            {"food_id": code, "name": menu[code]["name"]} | portion_summary(values)
            for code, values in sorted(dishes.items(), key=lambda pair: (-pair[1]["missed_kcal"], pair[0]))
        ],
        "by_measured_portion_grams": {size: portion_summary(values) for size, values in weighed_sizes.items()},
        "extras_by_predicted_grams": {
            size: {"extra": values["extra"], "extra_g": values["extra_g"], "extra_kcal": values["extra_kcal"]}
            for size, values in extra_sizes.items()
        },
    }
    if supported_codes is not None:
        support = {"in_fitting_vocabulary": Counter(), "out_of_fitting_vocabulary": Counter()}
        for code, values in dishes.items():
            if code in supported_codes:
                support["in_fitting_vocabulary"].update(values)
            elif values["reported"]:
                raise ValueError(f"Reported dish {code} does not occur in the frozen vocabulary")
            else:
                support["out_of_fitting_vocabulary"].update(values)
        result["by_vocabulary_support"] = {name: portion_summary(values) for name, values in support.items()}
    return result


def diagnose(directory, development, model):
    rows, menu, official, source = scored_source(directory, development)
    supported_codes = None
    if model is not None:
        model_hash = digest(model)
        if model_hash != source["provenance"].get("model_sha256"):
            raise ValueError("Vocabulary must come from the model sealed with these forecasts")
        supported_codes = set(read(model)["codes"])
        source["fitting_vocabulary_model_sha256"] = model_hash
    cohorts = {}
    for cohort, score in official.items():
        cases = [row for row in rows if row["role"] == cohort]
        cohorts[cohort] = {
            "meals": len(cases), "people": len({row["person"] for row in cases}),
            "arms": {arm: summarize(cases, menu, score["metrics"][arm], arm, supported_codes) for arm in ARMS},
        }
    return {
        "source": source,
        "method": {
            "signed_difference": "Prediction minus scale-derived reference = matched signed error - missed + extra.",
            "absolute_dish_breakdown": "Shares divide by the sum of absolute item-level kcal errors, including misses and extras.",
            "counterfactuals": "Use reference-only corrections for diagnosis; changes are not additive or deployable scores.",
            "bootstrap": {"draws": RESAMPLES, "seed": SEED, "sampling_unit": "participant"},
        },
        "cohorts": cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True, help="Previously scored comparison directory")
    parser.add_argument("--development", type=Path, help="Original development comparison for heldout scores")
    parser.add_argument("--model", type=Path, help="Sealed model.json to compare missed dishes by vocabulary support")
    parser.add_argument("--output", type=Path, required=True, help="New JSON diagnostics under runs")
    args = parser.parse_args()
    results = diagnose(args.scored, args.development, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, results)
    for name, group in results["cohorts"].items():
        print(f"{name}: {group['meals']} meals / {group['people']} participants")
        for arm, values in group["arms"].items():
            sums = values["dish_absolute_kcal_sums"]
            observed = values["whole_meal_mae_kcal"]
            fixes = values["counterfactuals"]
            recognition = (sums["missed"] + sums["extra"]) / sum(sums.values()) if any(sums.values()) else 0.
            print(f"{arm}: {recognition:.1%} of absolute dish kcal error from misses/extras; "
                  f"meal MAE {observed:.2f}; corrected matched grams {fixes['fix_matched_grams_only']['meal_mae_kcal']:.2f}; "
                  f"corrected menu at scale weight {fixes['remove_extras_and_restore_missed_at_true_grams']['meal_mae_kcal']:.2f}")


if __name__ == "__main__":
    main()
