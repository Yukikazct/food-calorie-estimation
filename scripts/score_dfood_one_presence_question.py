"""Score one binary question separately from an optional further physical weighing."""

from collections import defaultdict
from pathlib import Path
import numpy as np

from prepare_dfood_single_dish_views import allowed_table_rows
from study_dfood_one_presence_question import (ARMS, CONTROLS, KEYS, MENU, OUT, SCENARIOS, SET, check, digest, put, read,
                                               user_outcomes, utc)


def rates(values):
    hits = values[...,9]
    return {"inclusive_g":values[...,12]/values[...,1],"inclusive_kcal":values[...,13]/values[...,1],
            "meal_mae_g":values[...,14]/values[...,0],"meal_mae_kcal":values[...,15]/values[...,0],
            "precision":hits/values[...,10],"recall":hits/values[...,1],"exact_rate":values[...,11]/values[...,0]}


def confidence(a,b,groups):
    people = sorted(set(groups))
    sampled = np.random.default_rng(20261126).integers(0,len(people),size=(4000,len(people)))
    point = [rates(t.sum(axis=0)) for t in (a,b)]
    boot = [rates(np.stack([t[np.asarray(groups)==p].sum(axis=0) for p in people])[sampled].sum(axis=1)) for t in (a,b)]
    return {k:{"delta":float(point[0][k]-point[1][k]), "ci95":np.percentile(boot[0][k]-boot[1][k],[2.5,97.5]).tolist()}
            for k in point[0]}


def audit(record, measured, density, weighed, outputs):
    """Independent signed-mass update; no rebuilding of the edited menu or query truth from the score."""
    original = {int(k):v for k,v in record["menu"].items()}
    items = {c["food"]:c for c in record["candidates"]}
    signed = {c:original.get(c,0)-measured.get(c,0) for c in measured.keys()|original.keys()}
    g_total = sum(signed.values())
    k_total = sum(d*density[c] for c,d in signed.items())
    g_abs = sum(map(abs,signed.values()))
    k_abs = sum(abs(d)*density[c] for c,d in signed.items())
    def one(code):
        change = 0.
        checked = code is not None
        actual = measured.get(code,0)
        if checked:
            current = original.get(code,0)
            after = (actual if weighed else items[code]["g"]) if actual else 0
            change = after-current
        recipe = density.get(code,0)
        before = signed.get(code,0)
        diff = abs(before+change)-abs(before)
        return np.array([g_abs+diff,k_abs+diff*recipe,abs(g_total+change),abs(k_total+change*recipe)])
    direct = {code:one(code) for code in set(items)|{None}}
    expected = {"unchanged":direct[None]}
    expected.update({arm:np.mean([direct[c] for c in record[arm]],axis=0) if record[arm] else direct[None]
                     for arm in ("random_reported","random_shortlist")})
    expected.update({rule:direct[code] for rule,code in record["selected"].items()})
    for arm,want in expected.items():
        got = outputs[arm]
        if not np.allclose(want,got[12:16],atol=1e-8,rtol=1e-11):
            raise ValueError(f"Independent direct error calculation differs for {arm}")
        if abs(got[2]-got[3]-got[4])>1e-8 or got[2]>1+1e-8 or (not weighed and got[8]>0):
            raise ValueError("Exceeded the registered one-question or zero-weighing budget")


def main():
    check()
    path = OUT/"questions_before_answers.json"
    lock = read(OUT/"question_lock.json")
    if digest(path)!=lock["questions_sha256"] or digest(OUT/"training.json")!=lock["training_sha256"]:
        raise ValueError("Cannot use answers before the complete question lock is verified")
    rankings = read(path)
    ids = {r["photo"] for r in rankings}
    if len(ids)!=158 or len(rankings)!=158:
        raise ValueError("Expected 158 unique historical development and calibration meals")
    truth = {r["id"]:r for r in allowed_table_rows(ids)}
    if set(truth)!=ids:
        raise ValueError("Missing weighed query")
    dc = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    selected = lock["selected"]
    totals,rows = {},[]
    for role in ("development","calibration"):
        cases = [q for q in rankings if q["role"]==role]
        groups = [r["person"] for r in cases]
        results = {}
        complete = read(SET/role/"metrics.json")["metrics"]["set_prediction"]
        details = []
        for r in cases:
            t = truth[r["photo"]]
            if r["person"]!=t["patient_group"]:
                raise ValueError("Person in question and answer differs")
            actual = {i["food_id"]:i["grams"] for i in t["portions"]}
            answer_code = r["selected"][selected]
            match = next((i for i in r["candidates"] if i["food"]==answer_code),None)
            details.append({"photo":r["photo"],"person":r["person"],"food":answer_code,
                            "was_reported":bool(match and match["reported"]),"positive":answer_code in actual,
                            "suggested_g":match and match["g"],"measured_g_if_positive":actual.get(answer_code)})
        for scenario in SCENARIOS:
            weighed = scenario==SCENARIOS[1]
            matrix = defaultdict(list)
            for r in cases:
                actual = {i["food_id"]:i["grams"] for i in truth[r["photo"]]["portions"]}
                vals = user_outcomes(r,actual,dc,weighed)
                audit(r,actual,dc,weighed,vals)
                for arm in ARMS:
                    matrix[arm].append(vals[arm])
                rows.append({"role":role,"scenario":scenario,"photo":r["photo"],"person":r["person"],
                             "outcomes":{arm:vs.tolist() for arm,vs in vals.items()}})
            all_stats = {a:np.stack(table) for a,table in matrix.items()}
            raw = {a:{"counts_and_sums":dict(zip(KEYS,v.sum(axis=0).tolist(),strict=True)),**rates(v.sum(axis=0))} for a,v in all_stats.items()}
            old = raw["unchanged"]
            if not np.allclose([old["inclusive_g"],old["inclusive_kcal"],old["meal_mae_kcal"]],
                               [complete["all_dish_error_g_per_true_portion"],complete["all_dish_error_kcal_per_true_portion"],
                                complete["meal_total_mae_kcal"]],rtol=1e-11):
                raise ValueError("No-question baseline failed to reproduce")
            results[scenario] = {"metrics":raw,"selected_minus":{arm:confidence(all_stats[selected],all_stats[arm],groups) for arm in CONTROLS}}
        positives = [r for r in details if r["positive"] and not r["was_reported"]]
        totals[role] = {"people":len(set(groups)),"meals":len(groups),"selected_rule":selected,
                        "new_true_point_mae_g":float(np.mean([abs(d["suggested_g"]-d["measured_g_if_positive"]) for d in positives])) if positives else None,
                        "scenarios":results}
        put(OUT/(role+"_answers.json"),details)
    put(OUT/"per_meal.json",{"column_order":list(KEYS),"rows":rows})
    put(OUT/"metrics.json",totals)
    put(OUT/"score_lock.json",{"utc":utc(),"question_lock_sha256":digest(OUT/"question_lock.json"),"metrics_sha256":digest(OUT/"metrics.json"),
        "per_meal_sha256":digest(OUT/"per_meal.json"),"source_code_sha256":digest(Path(__file__)),
        "independently_recomputed":{"meals":158,"budgets":2,"rules_and_controls":len(ARMS)}})
    for name,v in totals.items():
        print(name,selected,[(b,round(v["scenarios"][b]["metrics"][selected]["meal_mae_kcal"],2)) for b in SCENARIOS])


if __name__ == "__main__":
    main()
