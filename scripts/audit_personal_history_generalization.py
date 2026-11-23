"""Measure fixed-reference count and participant-generalization on the frozen DFood study."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import fmean

import numpy as np

import study_personal_weighed_history as study


ADDENDUM_SHA = "1eca7187527062284ef794be5c96643256dfad1c72d853a85c472b00113c351e"


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def compact_metrics(rows, arms):
    return {**study.counts(rows), "errors_g": study.metrics(rows, arms)}


def comparison_on_common_targets(records, arms):
    by_k = {}
    identity = lambda r: (r["id"], r["person"], r["meal"], r["food_id"])
    for k in (1, 2):
        items = [r for r in records if r["k"] == k]
        by_k[k] = {identity(r): r for r in items}
        require(len(by_k[k]) == len(items), "Repeated query in a reference-count scenario")
    require(by_k[2].keys() <= by_k[1].keys(), "K=2 queries must also accept K=1")
    pairs = [(by_k[1][key], by_k[2][key]) for key in sorted(by_k[2])]
    for a, b in pairs:
        require(a["grams"] == b["grams"] and a["component"] == b["component"], "Query source changed")
        require(a["ref_ids"] == b["ref_ids"][:1] and len(b["ref_ids"]) == 2, "First reference does not match")
        require(a["ref_grams"] == b["ref_grams"][:1] and b["ref_meals"][0] < b["ref_meals"][1] < a["meal"],
                "Reference chronology or source mass changed")
    k1 = [a for a, _ in pairs]
    k2 = [b for _, b in pairs]
    people = sorted({r["person"] for r in k2})
    ns = [sum(r["person"] == p for r in k2) for p in people]
    draws = None
    if len(people) >= 2:
        draws = np.random.default_rng(20261123).integers(0, len(people), size=(2000, len(people)))
    changes = {}
    for arm in arms:
        differences = [abs(b[arm] - b["grams"]) - abs(a[arm] - a["grams"]) for a, b in pairs]
        by_person = [fsum(d for d, r in zip(differences, k2, strict=True) if r["person"] == p) for p in people]
        sums = np.asarray(by_person)
        counts = np.asarray(ns)
        means = sums / counts
        change = {"pooled_mae_change_g": fsum(by_person) / sum(ns), "participant_mae_change_g": fmean(means),
                  "query_improved": sum(v < -1e-9 for v in differences),
                  "query_tied": sum(abs(v) <= 1e-9 for v in differences),
                  "query_worsened": sum(v > 1e-9 for v in differences),
                  "person_improved": sum(float(v) < -1e-9 for v in means),
                  "person_tied": sum(abs(float(v)) <= 1e-9 for v in means),
                  "person_worsened": sum(float(v) > 1e-9 for v in means)}
        if draws is None:
            change["participant_cluster_intervals"] = None
        else:
            pooled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
            balanced = means[draws].mean(axis=1)
            change["participant_cluster_intervals"] = {
                "pooled_difference_g_95": np.quantile(pooled, (.025, .975)).tolist(),
                "participant_mae_difference_g_95": np.quantile(balanced, (.025, .975)).tolist(),
            }
        changes[arm] = change
    return {"k1_total_queries": len(by_k[1]), "k2_total_queries": len(by_k[2]),
            "identical_target_count": study.counts(k2), "k1_on_common": study.metrics(k1, arms),
            "k2_on_common": study.metrics(k2, arms), "k2_minus_k1": changes}


def outer_lopo(train, scope):
    """Each outer participant contributes references and targets only after the fit."""
    people = sorted({r["person"] for r in train})
    fold_results = {}
    aggregated = []
    rice = scope == "rice"
    arms = study.RICE_ARMS if rice else study.BROAD_ARMS
    for held in people:
        learning = [r for r in train if r["person"] != held]
        evaluation = [r for r in train if r["person"] == held]
        for key in ("person", "id", "component"):
            require({r[key] for r in learning}.isdisjoint({r[key] for r in evaluation}), f"Outer {key} overlap")
        priors = study.supported_priors(learning, min_meals=1 if rice else 8, min_people=1 if rice else 3)
        slope_info = study.fit_rice_slope(learning) if rice else None
        fold_info = {"fit_people": len(people) - 1, "held_meal_dishes": len(evaluation), "supported_foods": len(priors)}
        if rice:
            fold_info["geometry_fit"] = slope_info
        scenarios = {}
        for k in (1, 2):
            if rice:
                params = {"slope": slope_info["slope"]}
                fold = {}
            else:
                # This operation holds each contributing inner person out of their same-food population median.
                inner = study.fit_history_weight(learning, k)
                params = {"alpha": inner["alpha"]}
                fold = {"inner_person_out_history_fit": inner}
            predictions = study.predictions(evaluation, k, priors, **params)
            require(all(row["person"] == held for row in predictions), "Unexpected outer query")
            fold["outer_scores"] = compact_metrics(predictions, arms)
            scenarios[str(k)] = fold
            aggregated.extend(predictions)
        fold_info["scenarios"] = scenarios
        fold_results[held] = fold_info
    return {
        "training_input": study.counts(train), "outer_training_people": len(people),
        "all_out_of_person_predictions": {str(k): compact_metrics([r for r in aggregated if r["k"] == k], arms)
                                          for k in (1, 2)},
        "matched_reference_count": comparison_on_common_targets(aggregated, arms),
        "per_training_person": fold_results,
    }, aggregated


def subgroup_summary(groups, all_rows, names=None):
    total_error = {arm: fsum(abs(row["grams"]-row[arm]) for row in all_rows) for arm in study.BROAD_ARMS}
    detail = {}
    for key, group in sorted(groups.items()):
        summary = compact_metrics(group, study.BROAD_ARMS)
        summary["fraction_of_query_servings"] = len(group) / len(all_rows)
        summary["fraction_of_total_absolute_error"] = {
            arm: fsum(abs(row["grams"] - row[arm]) for row in group) / total_error[arm] if total_error[arm] else None
            for arm in study.BROAD_ARMS}
        if names is not None:
            summary["food_name"] = names[key]
        detail[str(key)] = summary
    return detail


def bucket_variation(row):
    delta = abs(row["grams"] - row["personal_g"])
    if delta < .01:
        return "under_0.01_g"
    if delta <= 5:
        return "0.01_to_5_g"
    if delta <= 20:
        return "over_5_to_20_g"
    return "over_20_g"


def gap(row):
    last_reference = int(row["ref_meals"][-1].rsplit("-m", 1)[1])
    distance = row["ordinal"] - last_reference
    require(distance >= 1, "Nonpositive observed meal gap")
    return distance


def source_variation(rows, names):
    food_groups = grouped(rows, lambda r: r["food_id"])
    by_food = subgroup_summary(food_groups, rows, names)
    food_order = sorted(food_groups, key=lambda c: (-len(food_groups[c]), c))
    drop_groups = {}
    for n in (1, 3):
        largest = food_order[:n]
        kept = [r for r in rows if r["food_id"] not in largest]
        drop_groups[str(n)] = {"excluded_food_ids": largest, "excluded_food_names": [names[f] for f in largest],
                               "excluded_fraction": (len(rows)-len(kept)) / len(rows),
                               "other_foods": compact_metrics(kept, study.BROAD_ARMS)}
    by_series = grouped(rows, lambda r: (r["person"], r["food_id"]))
    first_meals = {key: min(r["ordinal"] for r in group) for key, group in by_series.items()}
    by_query_position = grouped(rows, lambda r: "first_query_for_person_food"
                                if r["ordinal"] == first_meals[r["person"], r["food_id"]] else "subsequent_query")
    raw_variation = grouped(rows, bucket_variation)
    for token in ("under_0.01_g", "0.01_to_5_g", "over_5_to_20_g", "over_20_g"):
        raw_variation.setdefault(token, [])
    gap_groups = grouped(rows, lambda r: "1" if gap(r) == 1 else "2_to_3" if gap(r) <= 3 else "4_or_more")
    for token in ("1", "2_to_3", "4_or_more"):
        gap_groups.setdefault(token, [])
    return {
        "by_food": by_food,
        "by_participant": subgroup_summary(grouped(rows, lambda r: r["person"]), rows),
        "all_foods_equally_weighted_mae_g": {
            arm: fmean(group["errors_g"][arm]["mae_g"] for group in by_food.values()) for arm in study.BROAD_ARMS},
        "most_frequent_foods": [{"food_id": k, "name": names[k], "queries": len(food_groups[k]),
                                 "fraction_of_query_servings": len(food_groups[k])/len(rows)}
                                for k in food_order],
        "sensitivity_excluding_most_frequent_foods": drop_groups,
        "by_absolute_difference_from_reference_mean": subgroup_summary(raw_variation, rows),
        "by_observed_meal_ordinals_since_last_reference": subgroup_summary(grouped(rows, gap), rows),
        "by_last_reference_gap_bins": subgroup_summary(gap_groups, rows),
        "first_vs_subsequent_query_for_this_person_food": subgroup_summary(by_query_position, rows),
    }


def save_verified(file, content):
    if file.exists():
        require(file.read_bytes() == content, "Existing result differs: " + file.name)
    else:
        temporary = file.with_suffix(file.suffix + ".part")
        with temporary.open("xb") as stream:
            stream.write(content)
        temporary.replace(file)


def main(dest):
    for name, expected in (("protocol.json", study.PROTOCOL_SHA), ("addendum.json", ADDENDUM_SHA)):
        require(study.file_digest(dest / name) == expected, f"Changed {name}")
    fit = study.load_json(dest / "fit.json")
    require(study.file_digest(Path(study.__file__)) == fit["implementation_sha256"], "Original methods changed")
    study.check_inputs(dest)
    report = {
        "addendum_sha256": ADDENDUM_SHA, "study_protocol_sha256": study.PROTOCOL_SHA,
        "implementation_sha256": study.file_digest(Path(__file__)),
        "roles_opened": ["train", "development"], "bootstrap_draws": 2000, "seed": 20261123,
        "interpretation": [
            "After the original development result, paired absolute error is compared only on identical later meals.",
            "For each outer training person, all population and learned parameters come from other original training people. The broader history coefficient additionally excludes each inner person's data from their population prior.",
            "Gram-difference subgroups use query truth and are available retrospectively only. Ordinal gaps count recorded meal positions within a person, not elapsed days.",
            "Food foreground components used dish identities when constructed, before this replay and without mass-based matching. Same named dish and first references do not verify identical crockery, camera, true consumption or household performance.",
        ],
    }
    names = {food["id"]: food["name"] for food in study.load_json(study.ROOT / "data/processed/chinese_portions_v2/menu.json")}
    oof_lines = []
    inputs = []
    for scope, prefix in (("broader", "cohort"), ("rice", "rice")):
        arms = study.BROAD_ARMS if scope == "broader" else study.RICE_ARMS
        development = study.read_lines(dest / f"{scope}_predictions.jsonl")
        train = study.read_lines(dest / f"{prefix}_train.jsonl")
        dev_result = study.load_json(dest / f"{scope}_result.json")
        require(dev_result["fit_sha256"] == study.file_digest(dest / "fit.json"), "Unexpected development fit")
        for k in (1, 2):
            rows = [r for r in development if r["k"] == k]
            require(study.metrics(rows, arms) == dev_result["scenarios"][str(k)]["metrics"], "Changed development data")
        out_of_person, oof = outer_lopo(train, scope)
        branch = {"paired_development_reference_count": comparison_on_common_targets(development, arms),
                  "training_leave_one_person_out": out_of_person,
                  "original_development": {k: {"queries": v["future_queries"], "errors_g": v["metrics"]}
                                           for k, v in dev_result["scenarios"].items()}}
        if scope == "broader":
            branch["development_source_variation"] = {
                str(k): source_variation([r for r in development if r["k"] == k], names) for k in (1, 2)}
        report[scope] = branch
        oof_lines.extend(json.dumps({"scope": scope, **row}, separators=(",", ":"), allow_nan=False)
                         for row in oof)
        inputs.extend([f"{prefix}_train.jsonl", f"{scope}_predictions.jsonl", f"{scope}_result.json"])
    report["inputs_sha256"] = {name: study.file_digest(dest / name) for name in sorted(inputs)}
    raw = ("\n".join(oof_lines) + "\n").encode()
    report["outer_training_prediction_file_sha256"] = sha256(raw).hexdigest()
    save_verified(dest / "generalization_out_of_person.jsonl", raw)
    encoded = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    save_verified(dest / "generalization.json", encoded)
    print(dest / "generalization.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.OUT)
    main(parser.parse_args().run)
