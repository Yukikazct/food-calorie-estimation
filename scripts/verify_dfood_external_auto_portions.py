"""Independently recompute fixed cross-project comparisons using participant resampling."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from compare_dfood_external_auto_portions import HISTORY, LOCAL, OUT, checked, digest, normal, read, write_new


def score(stage, output=OUT):
    labels = checked(output, "class_match.json")
    shared = set(labels["shared_dfood_food_ids"])
    inputs = {r["photo"]:r for r in checked(output, f"{stage}_inputs.json")}
    forecasts = output / f"{stage}_predictions.jsonl"
    if digest(forecasts) != read(output / f"{stage}_receipt.json")["sha256"]:
        raise ValueError("Prediction hash mismatch")
    scores = read(output / f"{stage}_result.json")
    native = {r["photo"]: {q["food_id"]:q["estimated_g"] for q in r["suggestions"]["region_bags"]}
              for r in read(LOCAL / "predictions.json") if r["photo"] in inputs}
    reference = defaultdict(dict)
    for line in (HISTORY / "cohort_development.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["id"] in inputs:
            reference[item["id"]][item["food_id"]] = item["grams"]
    pure = "fpb_source_names" if stage == "fpb" else "dfood_open_name_matches"
    same = {}
    for line in forecasts.read_text().splitlines():
        result = json.loads(line)
        loc = result["photo"]
        assert loc not in same and inputs[loc]["image_sha256"] == result["image_sha256"]
        amounts = defaultdict(float)
        for r in result["regions"]:
            key = r["source_class"] if stage == "fpb" else normal(r["source_class"])
            if r["grams_estimate"] is not None and np.isfinite(r["grams_estimate"]) and r["grams_estimate"]>0:
                amounts[labels[pure].get(key,"unmatched/"+key)] += r["grams_estimate"]
        same[loc] = dict(amounts)
    assert set(same)==set(native)==set(inputs)==set(reference)
    scopes = {"all": None}
    if stage=="fpb": scopes |= {"shared":shared, **{f"food_{i}":{i} for i in shared}}
    outcomes = {}
    for name, codes in scopes.items():
        errors, common, by_group = defaultdict(list), [], defaultdict(list)
        tot = 0
        for photo in inputs:
            truth, prepared, external = (r[photo] for r in (reference, native, same))
            selected = set(truth) | set(prepared) | set(external)
            if codes is not None: selected &= codes
            count = sum(code in truth for code in selected)
            ours = sum(abs(truth.get(code,0.) - prepared.get(code,0.)) for code in selected)
            theirs = sum(abs(truth.get(code,0.) - external.get(code,0.)) for code in selected)
            tot += count
            errors["local"].append(ours)
            errors["external"].append(theirs)
            by_group[inputs[photo]["person"]].append((theirs-ours,count))
            for code in selected & truth.keys() & prepared.keys() & external.keys():
                common.append({"photo":photo,"food_id":code,"person":inputs[photo]["person"],"true_g":truth[code],
                               "local_g":prepared[code],"external_g":external[code]})
        assert all(np.isclose(sum(vals),scores["global_scope"][name][method]["full_error"]) for method,vals in errors.items())
        grouped = np.array([np.sum(v,axis=0) for _,v in sorted(by_group.items())])
        picks = np.random.default_rng(20261126).integers(0,len(grouped),size=(4000,len(grouped)))
        draws = grouped[picks].sum(axis=1)
        good = draws[:,1]>0
        shared_errors = {field: float(np.mean([abs(r[field]-r["true_g"]) for r in common]))
                         for field in ("local_g","external_g")} if common else None
        outcomes[name] = {"all_true_dishes":tot,"participants":len(grouped),"draws_with_positive_denominator":int(good.sum()),
                          "grams_difference_external_minus_local_per_true_dish":(sum(errors["external"])-sum(errors["local"]))/tot if tot else None,
                          "by_person_paired_95_ci_g":np.quantile(draws[good,0]/draws[good,1],[.025,.975]).tolist() if good.any() else None,
                          "matched_by_both":len(common),"matched_by_both_participants":len({r["person"] for r in common}),
                          "matched_by_both_mae_g":shared_errors, "matched_by_both_rows":common}
    target = output / f"{stage}_paired_audit.json"
    write_new(target,{"prediction_sha256":digest(forecasts), "results_sha256":digest(output / f"{stage}_result.json"),
                      "bootstrap":"4,000 fixed seed draws, cluster unit is person; ratio of summed error difference and true dish count. Exclude bootstrap draws with zero true denominator.",
                      "scope":outcomes})
    print(json.dumps({label:{k:a[k] for k in ("grams_difference_external_minus_local_per_true_dish","by_person_paired_95_ci_g","matched_by_both","matched_by_both_mae_g")}
                      for label,a in outcomes.items()}, ensure_ascii=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fpb", "foodlmm"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    score(args.stage, args.output)
