"""Score already sealed FPB and FoodCal forecasts against the official per-dish scale table."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

import numpy as np

from compare_dfood_external_auto_portions import counts, summarize
from confirm_dfood_fpb_set import HELD, OUT
from prepare_named_rgb_mass import digest, read, write_new


def locked_lines(path, lock, key):
    if digest(path) != read(lock)[key]:
        raise ValueError(f"File differs from its receipt: {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def interval(numerator, denominator, draws):
    num, den = numerator[draws].sum(axis=1), denominator[draws].sum(axis=1)
    valid = den > 0
    return {"usable_draws": int(valid.sum()), "limits": np.quantile(num[valid] / den[valid], [.025,.975]).tolist() if valid.any() else None}


def grouped(rows, allowed):
    participants = sorted({r["person"] for r in rows})
    tallies = {key: [] for key in ("fpb", "set_prediction")}
    paired = defaultdict(lambda: np.zeros(4))
    common_errors = []
    names = ("fpb", "set_prediction")
    for row in rows:
        maps = [row[k] for k in ("truth", *names)]
        truth, a, b = (m if allowed is None else {k:v for k,v in m.items() if k in allowed} for m in maps)
        fa, fb = counts(truth, a), counts(truth, b)
        for key, metric in zip(names, (fa,fb), strict=True):
            tallies[key].append(metric)
        common = sorted(truth.keys() & a.keys() & b.keys())
        errors = [(abs(a[k]-truth[k]), abs(b[k]-truth[k])) for k in common]
        common_errors.extend(errors)
        paired[row["person"]] += [fb["full_error"] - fa["full_error"], len(truth), sum(v-u for u,v in errors), len(common)]
    d = np.stack([paired[p] for p in participants])
    idx = np.random.default_rng(20261126).integers(len(d), size=(4000,len(d)))
    return {"models": {k:summarize(v) for k,v in tallies.items()},
            "full_difference_g_set_minus_fpb": d[:,0].sum()/d[:,1].sum() if d[:,1].sum() else None,
            "full_difference_person_bootstrap_95": interval(d[:,0], d[:,1], idx),
            "common_true_positives": len(common_errors), "common_mae_g": dict(zip(names, np.mean(common_errors, axis=0))) if common_errors else None,
            "common_difference_person_bootstrap_95": interval(d[:,2], d[:,3], idx)}


def score():
    inputs = read(OUT/"fpb_inputs.json")
    protocol = read(OUT/"protocol.json")
    if any(digest(OUT/p)!=h for p,h in protocol["artifacts_sha256"].items()):
        raise ValueError("Comparative inputs or class mapping changed")
    local = locked_lines(HELD/"predictions.jsonl",HELD/"prediction_lock.json","prediction_sha256")
    public = locked_lines(OUT/"fpb_predictions.jsonl",OUT/"fpb_receipt.json","sha256")
    weights = locked_lines(HELD/"weighed_dish_comparison.jsonl",HELD/"dish_table_lock.json","dish_table_sha256")
    mapping = read(OUT/"class_match.json")
    known = mapping["fpb_source_names"]
    truths = defaultdict(dict)
    for w in weights:
        if w["measured_g"] > 0:
            if w["food_id"] in truths[w["photo"]]:
                raise ValueError("Duplicate scale entry")
            truths[w["photo"]][w["food_id"]] = w["measured_g"]
    if set(truths) != {w["photo"] for w in inputs}:
        raise ValueError("Some planned photographs lack official scale rows")
    rows = []
    invalid = Counter()
    for inp, pub, predicted in zip(inputs, public, local, strict=True):
        if any((v["photo"],v["image_sha256"]) != (inp["photo"],inp["image_sha256"]) for v in (pub,predicted)):
            raise ValueError("RGB identities differ")
        by_name = defaultdict(float)
        for region in pub["regions"]:
            value = region["grams_estimate"]
            if value is None or not math.isfinite(value) or value <= 0:
                invalid["massless_regions"] += 1
                continue
            name = region["source_class"]
            by_name[known.get(name, "outside:" + name)] += value
        ours = {r["food_id"]:r["estimated_g"] for r in predicted["set_prediction"]}
        if len(ours) != len(predicted["set_prediction"]):
            raise ValueError("Duplicate FoodCal food IDs")
        rows.append({"photo":inp["photo"], "person":inp["person"], "truth":truths[inp["photo"]], "fpb":by_name, "set_prediction":ours})
    groups = {"all_98": rows, "without_market_69": [r for r in rows if r["photo"] in set(read(HELD/"without_market_ids.json"))]}
    scopes = {"full_menu":None, "shared":set(mapping["shared_dfood_food_ids"])}
    scopes.update({name:{code} for name,code in known.items()})
    results = {}
    for group, cohort in groups.items():
        results[group] = {"photos":len(cohort), "people":len({r["person"] for r in cohort}),
                          "fpb_outside_menu_grams":sum(v for r in cohort for k,v in r["fpb"].items() if isinstance(k, str)),
                          "scope":{scope:grouped(cohort, ids) for scope,ids in scopes.items()}}
    write_new(OUT/"scored.json", {"groups":results,"invalid_public":dict(invalid),"paired_sign":"FoodCal set minus original FPB"})
    write_new(OUT/"score_lock.json", {"metrics":digest(OUT/"scored.json"), "foodcal":digest(HELD/"predictions.jsonl"),
              "fpb":digest(OUT/"fpb_predictions.jsonl"), "truth":digest(HELD/"weighed_dish_comparison.jsonl"),
              "procedure":digest(Path(__file__))})


if __name__ == "__main__":
    score()
