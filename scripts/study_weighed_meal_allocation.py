"""Measure conditional portions given the complete named menu and measured net total."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

from prepare_dishseg_pilot import ROOT, digest_file, write_json

sys.path.insert(0, str(ROOT))
from foodcal.meal_allocation import (
    MAX_RATIO, MIN_RATIO, MODEL_PATH, SOURCE, allocate_meal, conditional_masses, rounded_ticks,
)

PHOTOS = ROOT / "data/processed/chinese_portions_v2/photos.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
ROLES = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
MENU = ROOT / "data/chinese_portion_menu.json"
RUNTIME = ROOT / "foodcal/meal_allocation.py"
DEFAULT = ROOT / "runs/weighed_meal_allocation_v1"
BASELINES = ("training_median", "proportional_median", "equal_share")
ARMS = [
    {"context": False, "ridge": 0, "power": p} for p in (1, 2)
] + [
    {"context": True, "ridge": r, "power": p} for r in (4, 16, 64) for p in (0, 1, 2)
]
# Three- and four-dish plates have at least 20 unique training meals each.
SCOPES = ["3/0", "3/1", "4/0", "4/1", "4/2"]


def read(path):
    return json.loads(path.read_text())


def protocol():
    return {
        "source": SOURCE, "data_sha256": digest_file(PHOTOS), "meals_sha256": digest_file(MEALS),
        "splits_sha256": digest_file(ROLES), "menu_sha256": digest_file(MENU),
        "script_sha256": digest_file(Path(__file__)), "runtime_sha256": digest_file(RUNTIME),
        "sampling": "Retain the existing participant-disjoint DFood splits and duplicate exclusions. Select one mixed photo per participant/date/meal: the largest number of distinct foods, then the lowest source image ID. No weight participates in that choice. A source dish is the sum of rows with the same verified food ID. Main statistical evaluation is for plates with 3 or 4 distinct foods. Source support requires 8 distinct training meals and 3 training participants for every food on the plate.",
        "inputs": "Known identities of ALL individual dishes and the independently user-supplied net edible plate total, plus user-selected already weighed dish entries. In this replay, derive the ideal supplied total by summing official individually weighed labels and reveal the selected dish labels as known weights. This is an oracle-input conditional assessment; no independent plate-scale noise, automatic naming, or photo-based weighing is tested.",
        "scenarios": "No dish weighed, or every possible one- or two-dish measured subset leaving >=2 unknown. Plate sizes 3/4 are reported separately per known count. A meal can contribute several scenarios but one underlying measured plate only. Never include already supplied weights or arithmetic remainders in estimation MAE. One remaining dish is checked separately using all possible last items and an exact centigram conservation audit.",
        "selection": "Fit all coefficients and support on the training role only. Choose one configuration using development participant-balanced MAE averaged across cells having >=25 unique eligible meals and >=5 participants. Configurations use dish median or ridge-shrunk co-occurrence intercepts fitted to winsorized training labels (5-95 percent), and either proportional normalization or a constrained positive adjustment weighted by within-dish absolute spread raised to 1 or 2. Ties follow the declared candidate order. No participant identities enter predictions.",
        "bounds": [MIN_RATIO, MAX_RATIO], "candidates": ARMS,
        "coverage": "Eligible inputs require remaining supplied weight / sum of unknown training dish medians within [0.5, 1.8]. This broad scope restriction is shared by all comparisons. Report exclusions and coverage in meal and scenario units.",
        "diagnostics": "For each cell, derive total and remaining weight tertile cutoffs from its training plate inputs. Report native-input performance and coverage per equivocal-weight bin. Repeat inference with a fixed -20, -10, +10, or +20 gram change to supplied net total only, leaving known dish weights intact. These are hypothetical scale deviations; the source has no independent second whole-plate scale measurement.",
        "release": "For each plate size / known-count cell require >=25 distinct accepted meals, >=5 participants and >=50% scenario coverage on development and held-out. Require >=5% lower unknown-dish MAE AND lower participant-balanced MAE than unscaled training medians, normalized medians using the same residual, AND equal sharing of the residual on both roles. Also report separate calibration errors, per-dish errors, and empirical calibration 80% absolute-error radius as descriptive evidence, not guaranteed user confidence bounds.",
    }


def meal_rows(role):
    ids = set(read(ROLES)[role])
    meals = read(MEALS)
    groups = defaultdict(list)
    counts = Counter()
    for r in read(PHOTOS):
        if r["id"] not in ids or len(r["portions"]) < 2:
            continue
        counts["mixed_photos"] += 1
        key = meals[r["id"]]
        if not key:
            counts["no_meal_id"] += 1
            continue
        if not key.startswith(r["patient_group"] + "-m"):
            raise ValueError("Inconsistent anonymized group")
        groups[key].append(r)
    output = []
    for meal, variants in sorted(groups.items()):
        row = min(variants, key=lambda r: (-len(r["portions"]), r["id"]))
        values = {f"dfood_{p['food_id']:03d}": p["grams"] for p in row["portions"]}
        if sum(round(g * 100) for g in values.values()) != round(row["grams"] * 100):
            raise ValueError("Weighed items do not sum to provided label")
        output.append({"id": row["id"], "person": row["patient_group"], "meal": meal, "grams": values})
    counts["mixed_meals"] = len(output)
    counts["people"] = len({r["person"] for r in output})
    return output, {**counts, "plate_sizes": dict(Counter(len(r["grams"]) for r in output))}


def fit(plates, arm):
    samples = defaultdict(list)
    for row in plates:
        for food in row["grams"]:
            samples[food].append(row)
    supported = sorted(c for c, records in samples.items()
                       if len(records) >= 8 and len({r["person"] for r in records}) >= 3)
    specs = {}
    for code in supported:
        records = samples[code]
        y = np.array([r["grams"][code] for r in records])
        typical = float(np.median(y))
        coefficients = {}
        intercept = typical
        prediction = np.full(len(y), typical)
        if arm["context"]:
            others = [c for c in supported if c != code and any(c in row["grams"] for row in records)]
            x = np.array([[float(c in row["grams"]) for c in others] for row in records])
            clipped_y = np.clip(y, *np.quantile(y, [.05, .95]))
            x_centered = x - x.mean(axis=0)
            coef = np.linalg.solve(x_centered.T @ x_centered + arm["ridge"] * np.eye(len(others)),
                                   x_centered.T @ (clipped_y - clipped_y.mean()))
            coefficients = dict(zip(others, coef.tolist(), strict=True))
            offsets = x @ coef
            intercept = float(np.median(y - offsets))
            prediction = np.clip(intercept + offsets, .4 * typical, 2.5 * typical)
        residual = y - prediction
        spread = max(3., .05 * typical, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))
        specs[code] = {"median": typical, "spread": spread, "intercept": intercept, "coefficients": coefficients,
                       "meals": len(y), "people": len({r["person"] for r in records})}
    return {"version": 1, "source": SOURCE, "menu_sha256": digest_file(MENU),
            "foods": specs, "arm": arm, "scopes": SCOPES}


def predict(rows, model, *, total_shift=0, accept_input=None):
    observations, coverage = [], {}
    for cell in SCOPES:
        size, n_known = map(int, cell.split("/"))
        counts = Counter()
        candidate_meals = set()
        accepted_meals = set()
        for row in rows:
            foods = sorted(row["grams"])
            if len(foods) != size:
                continue
            for known in combinations(foods, n_known):
                missing = [f for f in foods if f not in known]
                measured_total = sum(round(g * 100) for g in row["grams"].values())
                total_ticks = measured_total + round(total_shift * 100)
                remaining_ticks = total_ticks - sum(round(row["grams"][f] * 100) for f in known)
                remaining = remaining_ticks / 100
                if accept_input and not accept_input(cell, total_ticks / 100, remaining):
                    continue
                counts["candidate_scenarios"] += 1
                candidate_meals.add(row["meal"])
                if remaining_ticks < len(missing) or not 0 < total_ticks <= 500000:
                    counts["inconsistent_net_weight"] += 1
                    continue
                stats = model["foods"]
                if any(f not in stats for f in foods):
                    counts["unsupported_food"] += 1
                    continue
                actual = [row["grams"][f] for f in missing]
                # Express the real input contract explicitly; do not feed unknown grams to the model.
                priors = [stats[f]["median"] for f in missing]
                if not MIN_RATIO <= remaining / sum(priors) <= MAX_RATIO:
                    counts["remaining_outside_scope"] += 1
                    continue
                estimate = conditional_masses(foods, missing, remaining, stats, model["arm"])
                guesses = rounded_ticks(estimate, remaining_ticks)
                if sum(guesses) != remaining_ticks or min(guesses) < 1:
                    raise ValueError("Mass conservation failed")
                counts["accepted_scenarios"] += 1
                accepted_meals.add(row["meal"])
                for i, code in enumerate(missing):
                    observations.append({
                        "cell":cell, "person":row["person"], "meal":row["meal"], "image":row["id"],
                        "known":",".join(known), "source_total_g":measured_total / 100, "total_input_g":total_ticks / 100,
                        "known_sum_g":(total_ticks - remaining_ticks) / 100, "food":code,
                        "actual":actual[i], "estimate":guesses[i] / 100, "training_median":priors[i],
                        "proportional_median":priors[i] * remaining / sum(priors), "equal_share":remaining / len(missing),
                    })
        counts["candidate_meals"] = len(candidate_meals)
        counts["accepted_meals"] = len(accepted_meals)
        coverage[cell] = dict(counts)
    return observations, coverage


def stats(records, method):
    if not records:
        return None
    by_person = defaultdict(list)
    errors = []
    for row in records:
        error = abs(row[method] - row["actual"])
        by_person[row["person"]].append(error)
        errors.append(error)
    return {"mae_g":mean(errors), "participant_mae_g":mean(mean(e) for e in by_person.values()),
            "median_ae_g":median(errors), "p90_ae_g":float(np.quantile(errors,.9))}


def report(records, coverage, detail=False):
    result = {}
    for cell in SCOPES:
        rows = [r for r in records if r["cell"] == cell]
        people = len({r["person"] for r in rows})
        counts = coverage[cell]
        eligible = counts.get("accepted_scenarios",0) / max(1, counts.get("candidate_scenarios",0))
        score = {method:stats(rows,method) for method in ("estimate",*BASELINES)}
        enough = counts["accepted_meals"] >= 25 and people >= 5 and eligible >= .50
        gate = enough and all(score["estimate"]["mae_g"] <= .95 * score[k]["mae_g"] and
                              score["estimate"]["participant_mae_g"] < score[k]["participant_mae_g"] for k in BASELINES)
        data = {"coverage":counts,"scenario_coverage":eligible,"unknown_predictions":len(rows),
                "distinct_weighed_targets":len({(r["meal"],r["food"]) for r in rows}), "people":people,
                "metrics":score,"enough":enough,"gate":gate}
        if detail:
            grouping = defaultdict(list)
            for r in rows:
                grouping[r["food"]].append(r)
            data["by_food"] = {f:{"distinct_meals":len({r["meal"] for r in v}),
                                  "mae_g":{m:stats(v,m)["mae_g"] for m in ("estimate", *BASELINES)}}
                               for f,v in sorted(grouping.items())}
        result[cell] = data
    return result


def save_csv(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def training_cutoffs(plates):
    bins = {}
    for cell in SCOPES:
        size, count = map(int, cell.split("/"))
        totals, remainders = [], []
        for plate in plates:
            weights = list(plate["grams"].values())
            if len(weights) == size:
                for known in combinations(weights, count):
                    totals.append(sum(weights))
                    remainders.append(sum(weights) - sum(known))
        bins[cell] = {name:np.quantile(values,[1/3,2/3]).tolist()
                      for name,values in (("total",totals),("remaining",remainders))}
    return bins


def conditional_report(rows, model, cutoffs):
    def summarize(obs, counts):
        raw = report(obs, counts)
        return {cell:{k:v[k] for k in ("coverage","scenario_coverage","unknown_predictions","people","metrics")}
                for cell,v in raw.items()}
    by_mass = {}
    for field in ("total","remaining"):
        by_mass[field] = {}
        for bin_index in (0, 1, 2):
            def in_bin(cell, total, remaining):
                value = total if field == "total" else remaining
                low, high = cutoffs[cell][field]
                return (0 if value < low else 1 if value < high else 2) == bin_index
            by_mass[field][bin_index] = summarize(*predict(rows, model, accept_input=in_bin))
    perturbation = {offset:summarize(*predict(rows, model, total_shift=offset)) for offset in (-20,-10,0,10,20)}
    return {"training_bin_cutoffs_g":cutoffs,"native_by_mass":by_mass,"simulated_net_total_shift_g":perturbation}


def exact_check(rows):
    n, largest_error = 0, 0.
    for row in rows:
        items = [{"id":food,"class_name":food,"measured_grams":grams} for food,grams in row["grams"].items()]
        total = sum(round(x["measured_grams"] * 100) for x in items) / 100
        for i,item in enumerate(items):
            query = [dict(x) for x in items]
            query[i].pop("measured_grams")
            result = allocate_meal(total, query, complete=True)
            if result["method"] != "net_difference":
                raise ValueError("Mixed arithmetic and statistical results")
            largest_error = max(largest_error, abs(result["items"][i]["grams"] - item["measured_grams"]))
            n += 1
    return {"meals":len(rows),"scenarios_with_single_unknown":n,"max_arithmetic_replay_error_g":largest_error}


def develop(out):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "protocol.json", protocol())
    train, train_counts = meal_rows("train")
    dev, dev_counts = meal_rows("development")
    if {r["person"] for r in train} & {r["person"] for r in dev}:
        raise ValueError("Participant crossed model selection split")
    evaluations = []
    for arm in ARMS:
        model = fit(train, arm)
        obs, cov = predict(dev, model)
        res = report(obs, cov)
        cells = [v["metrics"]["estimate"]["participant_mae_g"] for v in res.values() if v["enough"]]
        if not cells:
            raise ValueError("Insufficient development support")
        evaluations.append({"arm":arm,"criterion":mean(cells),"cells":res})
    best = min(evaluations, key=lambda e:e["criterion"])
    model = fit(train, best["arm"])
    write_json(out / "fit.json", model)
    write_json(out / "development.json", {"train_source":train_counts,"development_source":dev_counts,"arms":evaluations})
    write_json(out / "lock.json", {"protocol_sha256":digest_file(out / "protocol.json"),
                                   "model_sha256":digest_file(out / "fit.json"), "selected":best["arm"],
                                   "development_gates":{c:r["gate"] for c,r in best["cells"].items()}})
    print("Selected",best["arm"],"with",len(model["foods"]),"supported foods")
    for c,v in best["cells"].items():
        print(c,v["coverage"],v["people"],v["gate"],{k:round(x["mae_g"],2) if x else None for k,x in v["metrics"].items()})


def evaluate(out):
    if read(out / "protocol.json") != protocol():
        raise ValueError("Frozen evaluation protocol changed")
    lock = read(out / "lock.json")
    if lock["model_sha256"] != digest_file(out / "fit.json") or lock["protocol_sha256"] != digest_file(out / "protocol.json"):
        raise ValueError("Frozen fit or protocol differs")
    model = read(out / "fit.json")
    role_people = {}
    results = {}
    errors = {}
    for role in ("train","development","calibration","held_out"):
        rows, source = meal_rows(role)
        people = {r["person"] for r in rows}
        if any(people & other for other in role_people.values()):
            raise ValueError("Participant crossed evaluation roles")
        role_people[role] = people
        if role == "train":
            cutoffs = training_cutoffs(rows)
            continue
        obs, cov = predict(rows, model)
        # Independently compare the public runtime return against study predictions.
        row_lookup = {r["meal"]:r for r in rows}
        seen_scenarios = {}
        for entry in obs:
            key = (entry["meal"],entry["known"])
            if key not in seen_scenarios:
                plate = row_lookup[entry["meal"]]
                known = set(filter(None, entry["known"].split(",")))
                items = [{"id":f,"class_name":f,"measured_grams":g if f in known else None} for f,g in plate["grams"].items()]
                got = allocate_meal(entry["total_input_g"],items,complete=True,model=model)
                seen_scenarios[key] = {x["class_name"]:x["grams"] for x in got["items"]}
            if entry["estimate"] != seen_scenarios[key][entry["food"]]:
                raise ValueError("Runtime differs from study")
        results[role] = {"source":source, "cells":report(obs,cov,detail=True), "arithmetic":exact_check(rows)}
        errors[role] = {c:[abs(r["estimate"] - r["actual"]) for r in obs if r["cell"] == c] for c in SCOPES}
        write_json(out / (role + "_input_mass.json"), conditional_report(rows, model, cutoffs))
        save_csv(out / (role + ".csv"), obs)
    for cell in SCOPES:
        cal, held = errors["calibration"][cell], errors["held_out"][cell]
        radius = float(np.quantile(cal,.8,method="higher")) if cal else None
        results["held_out"]["cells"][cell]["calibration_absolute_error"] = {
            "calibration_q80_g":radius, "observed_holdout_fraction_inside":
              mean(float(e <= radius) for e in held) if held and radius is not None else None}
    release = [cell for cell in SCOPES if lock["development_gates"][cell] and results["held_out"]["cells"][cell]["gate"]]
    results["release_scopes"] = release
    write_json(out / "evaluation.json", results)
    print("Release scopes",release)
    for role in ("development","calibration","held_out"):
        print(role,results[role]["source"])
        for cell,v in results[role]["cells"].items():
            print(cell,v["coverage"],v["people"],v["gate"],{k:round(x["mae_g"],2) if x else None for k,x in v["metrics"].items()})


def export(out):
    if read(out / "protocol.json") != protocol():
        raise ValueError("Release protocol changed")
    report_file = out / "evaluation.json"
    results = read(report_file)
    model = read(out / "fit.json")
    lock = read(out / "lock.json")
    if lock["model_sha256"] != digest_file(out / "fit.json"):
        raise ValueError("Locked training data changed")
    model["scopes"] = [c for c in SCOPES if lock["development_gates"][c] and results["held_out"]["cells"][c]["gate"]]
    if not model["scopes"] or model["scopes"] != results["release_scopes"]:
        raise ValueError("No verified release scope")
    model["evaluation_sha256"] = digest_file(report_file)
    model["source_photos_sha256"] = digest_file(PHOTOS)
    write_json(MODEL_PATH, model)
    print(MODEL_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop","evaluate","export"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    {"develop":develop,"evaluate":evaluate,"export":export}[args.stage](args.output)
