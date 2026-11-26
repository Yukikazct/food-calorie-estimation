"""Simulate exact correction of a single prechosen automatic dish using predeclared historical roles."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare_dfood_single_dish_views import allowed_table_rows
from study_dfood_one_candidate_review import (ARMS, BASELINES, KEYS, MENU, OUT, ROOT, SET, check, digest,
                                              meal_outcomes, put, read, utc)


def rates(row):
    return {"dish_mae_g":row[...,5]/row[...,0],"dish_mae_kcal":row[...,6]/row[...,0],
            "meal_mae_g":row[...,7]/row[...,1],"meal_mae_kcal":row[...,8]/row[...,1]}


def paired_bootstrap(a,b,persons):
    unique = sorted(set(persons))
    ix = np.random.default_rng(20261126).integers(0,len(unique),size=(4000,len(unique)))
    sums = []
    for table in (a,b):
        grouped = np.stack([table[np.asarray(persons)==p].sum(axis=0) for p in unique])
        sums.append(rates(grouped[ix].sum(axis=1)))
    left,right = rates(a.sum(axis=0)),rates(b.sum(axis=0))
    return {name:{"delta":float(left[name]-right[name]),"ci95":np.percentile(sums[0][name]-sums[1][name],[2.5,97.5]).tolist()}
            for name in left}


def independent_recompute(review,truth,dc,counts):
    """Edit complete per-food dictionaries explicitly and compare with the signed-correction shortcut."""
    candidates = {i["food"]:i["g"] for i in review["items"]}
    def errors(code):
        edited = candidates.copy()
        if code in truth:
            edited[code] = truth[code]
        elif code in edited:
            del edited[code]
        keys = edited.keys() | truth.keys()
        return [sum(abs(edited.get(k,0.)-truth.get(k,0.)) for k in keys),
                sum(abs(edited.get(k,0.)-truth.get(k,0.))*dc[k] for k in keys),
                abs(sum(edited.values())-sum(truth.values())),
                abs(sum(v*dc[k] for k,v in edited.items())-sum(v*dc[k] for k,v in truth.items()))]
    base = errors(None)
    alternatives = {code:errors(code) for code in candidates}
    oracle = min([base,*alternatives.values()],key=lambda v:v[-1])
    expected_random = np.mean(list(alternatives.values()),axis=0) if alternatives else base
    compare = {"unchanged":base,"random_candidate":expected_random,"best_with_answer_or_skip":oracle}
    compare.update({arm:alternatives.get(code,base) for arm,code in review["selected"].items()})
    for name,reference in compare.items():
        # Oracle meal-kcal ties can have different foodwise and gram totals; the registered operator minimizes meal kcal only.
        actual = counts[name][5:9]
        if name=="best_with_answer_or_skip":
            reference,actual = reference[-1:],actual[-1:]
        if not np.allclose(reference,actual,rtol=1e-10,atol=1e-8):
            raise ValueError(f"Independent user edit did not reproduce {name} on {review['photo']}")


def main():
    check()
    lock = read(OUT/"prediction_lock.json")
    path = OUT/"selected_before_answers.json"
    if digest(path)!=lock["rankings_sha256"] or digest(OUT/"training.json")!=lock["training_sha256"]:
        raise ValueError("Both cohorts' review choices must be sealed")
    rows = read(path)
    photos = {r["photo"] for r in rows}
    if len(photos)!=158 or len(rows)!=158:
        raise ValueError("Unexpected comparison worklist")
    scale = {r["id"]:r for r in allowed_table_rows(photos)}
    if scale.keys()!=photos:
        raise ValueError("Some allowed weighed meals are missing")
    dc = {r["id"]:r["kcal_per_100g"]/100. for r in read(MENU)}
    selected = lock["selected_rule"]
    records = []
    final = {}
    for role in ("development","calibration"):
        cases = [r for r in rows if r["role"]==role]
        people = [r["person"] for r in cases]
        matrix = defaultdict(list)
        selections = {baseline:0 for baseline in ("highest_kcal","lowest_name_score","widest_kcal_span")}
        for r in cases:
            truth_record = scale[r["photo"]]
            if truth_record["patient_group"]!=r["person"]:
                raise ValueError("Registered meal disagrees with weighed person")
            truth = {p["food_id"]:p["grams"] for p in truth_record["portions"]}
            if len(truth)!=len(truth_record["portions"]):
                raise ValueError("Duplicate weighed dish")
            vals = meal_outcomes(r,truth,dc)
            independent_recompute(r,truth,dc,vals)
            for key in selections:
                selections[key] += int(r["selected"][selected]==r["selected"][key])
            for arm in ARMS:
                matrix[arm].append(vals[arm])
            records.append({"role":role,"photo":r["photo"],"person":r["person"],
                            "values":{k:dict(zip(KEYS,v.tolist(),strict=True)) for k,v in vals.items()}})
        raw = {arm:np.stack(values) for arm,values in matrix.items()}
        metrics = {}
        for arm,table in raw.items():
            total = table.sum(axis=0)
            metrics[arm] = {**dict(zip(KEYS,map(float,total),strict=True)),**rates(total)}
        historical = read(SET/role/"metrics.json")["metrics"]["set_prediction"]
        base = metrics["unchanged"]
        number_check = [base["dish_mae_g"],base["dish_mae_kcal"],base["meal_mae_g"],base["meal_mae_kcal"]]
        original = [historical[k] for k in ("all_dish_error_g_per_true_portion","all_dish_error_kcal_per_true_portion",
                                            "meal_total_mae_g","meal_total_mae_kcal")]
        if not np.allclose(number_check,original,atol=1e-8,rtol=1e-10):
            raise ValueError("Unchanged arm does not match the original published score")
        final[role] = {"people":len(set(people)),"meals":len(cases),"with_candidate":sum(bool(r["items"]) for r in cases),
                       "selected_rule":selected,"same_selection_as":selections,"metrics":metrics,
                       "selected_minus":{other:paired_bootstrap(raw[selected],raw[other],people) for other in BASELINES}}
    put(OUT/"per_meal.json",records)
    put(OUT/"metrics.json",final)
    put(OUT/"score_lock.json",{"utc":utc(),"registered_review_lock_sha256":digest(OUT/"prediction_lock.json"),
                              "verified_full_dictionary_edits_all_meals_and_rules":len(records),
                              "no_correction_matched_original_roles":list(final),"per_meal_sha256":digest(OUT/"per_meal.json"),
                              "metrics_sha256":digest(OUT/"metrics.json"),"scorer_sha256":digest(Path(__file__))})
    for role,report in final.items():
        print(role, selected, {m:round(report["metrics"][m]["meal_mae_kcal"],2) for m in (*BASELINES,selected,"best_with_answer_or_skip")})


if __name__ == "__main__":
    main()
