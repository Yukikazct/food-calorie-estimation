"""Independently replay fixed real serving histories from train/development records."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil, floor, fsum, isclose
import mmap
from pathlib import Path
from statistics import fmean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "runs/dfood_rice_personal_time_v1"
PROTOCOL_SHA = "c907521c59b6398a3c57c8ad846c38cbaf345d3fdb630c05a36f1f8fd80aebe7"
ARMS = ("population_g", "personal_g", "estimate_g")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def validate_cohort(rows, role):
    groups = defaultdict(set)
    suppers = defaultdict(set)
    seen = set()
    for row in rows:
        person, meal = row["person"], row["meal"]
        require(meal.startswith(person + "-m"), "Unexpected chronology key")
        require(int(meal.rsplit("-m", 1)[1]) == row["ordinal"], "Incorrect ordinal")
        require(0 < row["grams"] <= 5000, "Invalid weighed serving")
        key = (person, meal, row["food_id"])
        require(key not in seen, f"Repeated meal-dish in {role}")
        seen.add(key)
        suppers[meal].add(row["id"])
        groups[row["component"]].add(row["id"])
    require(all(len(values) == 1 for values in suppers.values()), f"Several photos retained for one meal in {role}")
    require(all(len(values) == 1 for values in groups.values()), f"Repeated foreground component in {role}")


def count(rows):
    return {
        "meal_dishes": len(rows),
        "meals": len({r["meal"] for r in rows}),
        "people": len({r["person"] for r in rows}),
        "foods": len({r["food_id"] for r in rows}),
    }


def groups_by(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def population(rows):
    table = {}
    for (food,), portions in groups_by(rows, "food_id").items():
        meals = len({r["meal"] for r in portions})
        people = len({r["person"] for r in portions})
        if meals >= 8 and people >= 3:
            table[food] = {"median_g": median(r["grams"] for r in portions), "meals": meals, "people": people}
    return table


def forecast_rows(rows, priors, k):
    for (_, food), history in groups_by(rows, "person", "food_id").items():
        if food not in priors:
            continue
        history.sort(key=lambda r: r["meal"])
        refs = history[:k]
        for target in history[k:]:
            require(all(r["ordinal"] < target["ordinal"] and r["component"] != target["component"] for r in refs),
                    "Nonhistorical reference or repeated image")
            yield {
                **target, "k": k,
                "ref_ids": [r["id"] for r in refs],
                "ref_meals": [r["meal"] for r in refs],
                "ref_grams": [r["grams"] for r in refs],
                "population_g": priors[food]["median_g"],
                "personal_g": fmean(r["grams"] for r in refs),
            }


def independent_fit(train, k):
    """Evaluate every kink of the constrained, convex absolute-error objective."""
    offsets = []
    people = 0
    points = {0., 1.}
    for (person,), own in groups_by(train, "person").items():
        others = [r for r in train if r["person"] != person]
        queries = list(forecast_rows(own, population(others), k))
        if queries:
            people += 1
        for row in queries:
            base = row["population_g"]
            delta = row["personal_g"] - base
            target = row["grams"] - base
            offsets.append((delta, target, len(queries)))
            if delta != 0 and 0 < target / delta < 1:
                points.add(target / delta)

    def objective(alpha):
        return fsum(abs(alpha * delta - target) / n for delta, target, n in offsets)

    losses = {v: objective(v) for v in points}
    best_loss = min(losses.values())
    best = [v for v, loss in losses.items() if isclose(loss, best_loss, rel_tol=0, abs_tol=1e-10)]
    return {
        "alpha": min(best), "maximum_minimizing_knot": max(best),
        "training_people": people, "training_queries": len(offsets),
        "weighted_pairs": sum(delta != 0 for delta, _, _ in offsets),
        "objective_knots": len(points),
    }


def quantile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    weight = index - floor(index)
    return values[floor(index)] * (1 - weight) + values[ceil(index)] * weight


def metrics(rows):
    result = {}
    for arm in ARMS:
        errors = [abs(r[arm] - r["grams"]) for r in rows]
        per_person = []
        for group in groups_by(rows, "person").values():
            per_person.append(fmean(abs(r[arm] - r["grams"]) for r in group))
        result[arm] = {
            "mae_g": fmean(errors), "median_ae_g": median(errors),
            "p90_ae_g": quantile(errors, .9), "participant_mae_g": fmean(per_person),
        }
    return result


def compare(reference, actual):
    """Return the largest absolute numeric discrepancy across an identical key tree."""
    require(reference.keys() == actual.keys(), "Summary fields differ")
    distances = []
    for key, value in actual.items():
        if isinstance(value, dict):
            distances.append(compare(reference[key], value))
        elif isinstance(value, list):
            require(len(value) == len(reference[key]), "Interval lengths differ")
            distances.extend(abs(a - b) for a, b in zip(value, reference[key], strict=True))
        else:
            distances.append(abs(value - reference[key]))
    return max(distances, default=0.)


def cluster_intervals(rows):
    people = [group for _, group in sorted(groups_by(rows, "person").items())]
    ns = [len(group) for group in people]
    draws = np.random.default_rng(20261123).integers(0, len(people), size=(2000, len(people))).tolist()
    result = {}
    for base in ARMS[:2]:
        diffs = [fsum(abs(r["grams"] - r["estimate_g"]) - abs(r["grams"] - r[base]) for r in group)
                 for group in people]
        pooled = [fsum(diffs[i] for i in draw) / sum(ns[i] for i in draw) for draw in draws]
        balanced = [fmean(diffs[i] / ns[i] for i in draw) for draw in draws]
        result[base] = {"mae_difference_g_95": [quantile(pooled, q) for q in (.025, .975)],
                        "participant_mae_difference_g_95": [quantile(balanced, q) for q in (.025, .975)]}
    return result


def source_spot_checks(predictions, dev):
    """Decode only selected development photo objects in the pinned source export."""
    def rank(r):
        return sha256(f"dfood-history-source-v1/{r['k']}/{r['meal']}/{r['food_id']}".encode()).digest()

    selected = []
    people = set()
    for row in sorted(predictions, key=rank):
        if row["person"] not in people:
            selected.append(row)
            people.add(row["person"])
        if len(selected) == 3:
            break
    require(len(selected) == 3, "Need 3 independent participants")
    path = ROOT / "data/processed/chinese_portions_v2/photos.json"
    chronology = read(ROOT / "data/processed/chinese_plate_meals_v1/meals.json")
    whitelist = {row["id"] for row in dev}
    checked = []
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        for row in selected:
            observations = list(zip(row["ref_ids"], row["ref_meals"], row["ref_grams"], strict=True))
            observations.append((row["id"], row["meal"], row["grams"]))
            found = []
            for image, meal, grams in observations:
                require(image in whitelist, "Refusing to decode a source photo outside the verified development IDs")
                anchor = f'  {{\n    "id": "{image}",'.encode()
                start = blob.find(anchor)
                require(start >= 0, "Selected development photo absent from source")
                end = blob.find(b"\n  }", start)
                require(end > start and end - start < 12000, "Unknown pinned export record format")
                source_row = json.loads(blob[start:end + 4])
                require(source_row["id"] == image and source_row["patient_group"] == row["person"], "Source ID mismatch")
                require(chronology[image] == meal, "Capture does not map to the reported source meal")
                foods = [portion["grams"] for portion in source_row["portions"] if portion["food_id"] == row["food_id"]]
                require(foods == [grams], "Selected query or reference mass disagrees with the original processed weighing record")
                found.append({"id": image, "meal": meal, "source_grams": grams})
            checked.append({"person": row["person"], "food_id": row["food_id"], "k": row["k"],
                            "source_refs": found[:-1], "source_query": found[-1]})
    return checked


def validate(run):
    cohort = {role: lines(run / f"cohort_{role}.jsonl") for role in ("train", "development")}
    train, dev = cohort.values()
    receipt = read(run / "cohort_receipt.json")
    require(digest(run / "protocol.json") == PROTOCOL_SHA == receipt["protocol_sha256"], "Protocol digest mismatch")
    for role, rows in cohort.items():
        filename = f"cohort_{role}.jsonl"
        require(digest(run / filename) == receipt["role_artifact_hashes"][filename], "Source artifact digest mismatch")
        validate_cohort(rows, role)
    overlaps = {field: len({r[field] for r in train} & {r[field] for r in dev})
                for field in ("person", "meal", "component", "id")}
    require(not any(overlaps.values()), "Train/development source overlap")
    priors = population(train)
    published_fit = read(run / "fit.json")
    require(published_fit["protocol_sha256"] == PROTOCOL_SHA, "Fit protocol mismatch")
    fit = published_fit["broader"]
    require(priors == {int(k): v for k, v in fit["priors"].items()}, "Population median/count mismatch")
    published_results = read(run / "broader_result.json")
    require(published_results["fit_sha256"] == digest(run / "fit.json"), "Published results refer to another fit")
    published = lines(run / "broader_predictions.jsonl")
    all_rows = []
    scenarios = {}
    for k in (1, 2):
        rebuilt = independent_fit(train, k)
        locked = fit["k_fits"][str(k)]
        require(compare(locked, {key: rebuilt[key] for key in locked}) <= 1e-9, "Fitted populations or alpha differ")
        expected = list(forecast_rows(dev, priors, k))
        for row in expected:
            row["estimate_g"] = row["population_g"] + rebuilt["alpha"] * (row["personal_g"] - row["population_g"])
        scenario_output = [r for r in published if r["k"] == k]
        keys = lambda r: (r["meal"], r["food_id"])
        require(len(scenario_output) == len(expected) == len(set(map(keys, expected))), "Target count mismatch")
        peak = 0.
        for a, b in zip(sorted(expected, key=keys), sorted(scenario_output, key=keys), strict=True):
            for field in a:
                if field in ARMS:
                    peak = max(peak, abs(a[field] - b[field]))
                else:
                    require(a[field] == b[field], f"Mismatch in {field} for {keys(a)}")
        require(peak < 1e-9, "Per-query predictions differ")
        scores = metrics(expected)
        summary = published_results["scenarios"][str(k)]
        max_aggregate_error = compare(summary["metrics"], scores)
        for field, label in (("person", "per_participant"), ("food_id", "per_food")):
            detail = {str(key[0]): {**count(subset), "metrics": metrics(subset)}
                      for key, subset in groups_by(expected, field).items()}
            max_aggregate_error = max(max_aggregate_error, compare(summary[label], detail))
        ci = cluster_intervals(expected)
        max_aggregate_error = max(max_aggregate_error, compare(summary["cluster_bootstrap_candidate_minus_baseline"], ci))
        require(max_aggregate_error < 1e-9, "Aggregate, subgroup or bootstrap records differ")
        covered = [r for r in dev if r["food_id"] in priors]
        require(summary["input"] == count(dev) and summary["future_queries"] == count(expected), "Denominator mismatch")
        require(summary["covered_food_records"] == count(covered) and summary["unsupported_food_records"] == len(dev)-len(covered),
                "Mismatch in food eligibility")
        require(summary["cold_start_meal_dishes"] == len(covered)-len(expected), "Cold-start denominator mismatch")
        gate = (count(expected)["meals"] >= 30 and count(expected)["people"] >= 8
                and all(scores["estimate_g"][stat] <= .95 * scores[base][stat]
                        for stat in ("mae_g", "participant_mae_g") for base in ARMS[:2]))
        require(gate == summary["passes_development_gate"], "Frozen gate decision mismatch")
        scenarios[str(k)] = {"fit": rebuilt, "strictly_earlier_fixed_references_verified": len(expected),
                             "queries": count(expected), "metrics": scores, "bootstrap_95": ci,
                             "passes_development_gate": gate, "max_prediction_difference_g": peak,
                             "max_summary_difference_g": max_aggregate_error}
        all_rows.extend(expected)
    require(len(published) == len(all_rows), "Unrecognized or repeated K")
    return {
        "status": "independently_recalculated", "protocol_sha256": PROTOCOL_SHA,
        "data": {role: count(rows) for role, rows in cohort.items()}, "train_development_intersections": overlaps,
        "recalculated_supported_food_medians": len(priors), "scenarios": scenarios,
        "source_spot_checks": source_spot_checks(all_rows, dev),
        "scope": "Chronology uses the published date/meal ordinal within each participant. Only the two unsealed roles were used. The source spot-check uses the processed official weights export for selected development photos; it is not a new physical weighing.",
        "method": "Independently enumerated the breakpoints of the leave-one-participant-out training objective. Reconstructed earliest K fixed references, serving estimates, subject-level and pooled summaries, subgroup reports and both paired intervals. No imports from the study script.",
        "digests": {name: digest(run / name) for name in ("cohort_train.jsonl", "cohort_development.jsonl", "fit.json", "broader_predictions.jsonl", "broader_result.json")},
        "verifier_sha256": digest(Path(__file__)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    args = parser.parse_args()
    report = validate(args.run)
    output = args.run / "independent_broader.json"
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output.exists():
        require(output.read_text() == encoded, "Existing verification differs")
    else:
        with output.open("x") as file:
            file.write(encoded)
    print(output)
