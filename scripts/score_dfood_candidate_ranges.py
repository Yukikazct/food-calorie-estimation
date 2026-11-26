"""Evaluate prelocked portion intervals on supported named dishes and separately count discovery errors."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare_dfood_single_dish_views import allowed_table_rows
from study_dfood_candidate_ranges import METHODS, MENU, OUT, ROOT, check_freeze, digest, interval_scores, put, read, utc
from study_dfood_nonrice_mask_portions import RICE


def metrics(items, method):
    if not items:
        return {"portions":0}
    vals = []
    people = defaultdict(list)
    for item in items:
        lo,hi = item["bounds"][method]
        g = item["actual"]
        covered,width,score = interval_scores(g,(lo,hi))
        line = [float(covered),width,score,width*item["per_g"]]
        vals.append(line)
        people[item["person"]].append(line)
    arr = np.asarray(vals)
    by_person = np.array([np.mean(v,axis=0) for v in people.values()])
    under = sum(i["actual"] < i["bounds"][method][0] for i in items)
    above = sum(i["actual"] > i["bounds"][method][1] for i in items)
    return {"portions":len(vals),"people":len(people),"covered":int(arr[:,0].sum()),"actual_below_low":under,"actual_above_high":above,
            "coverage":float(arr[:,0].mean()),"mean_width_g":float(arr[:,1].mean()),"median_width_g":float(np.median(arr[:,1])),
            "mean_width_kcal":float(arr[:,3].mean()),"median_width_kcal":float(np.median(arr[:,3])),
            "interval_score":float(arr[:,2].mean()),"person_balanced_coverage":float(by_person[:,0].mean()),
            "person_balanced_interval_score":float(by_person[:,2].mean()),
            "person_coverage_range":[float(by_person[:,0].min()),float(by_person[:,0].max())],
            "per_person":[{"person":p,"items":len(v),"covered":int(sum(a[0] for a in v))} for p,v in sorted(people.items())]}


def contrasts(items, first, second):
    by_person = defaultdict(list)
    for i in items:
        a = np.asarray(interval_scores(i["actual"],i["bounds"][first]),dtype=float)
        b = np.asarray(interval_scores(i["actual"],i["bounds"][second]),dtype=float)
        by_person[i["person"]].append(a-b)
    order = sorted(by_person)
    summed = np.stack([np.sum(by_person[p],axis=0) for p in order])
    counts = np.asarray([len(by_person[p]) for p in order])
    sample = np.random.default_rng(20261126).integers(0,len(order),size=(4000,len(order)))
    draws = summed[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None]
    return {k:{"difference":float(point),"ci95":ci.tolist()} for k,point,ci in zip(
        ("coverage","mean_width_g","mean_interval_score"),summed.sum(axis=0)/counts.sum(),np.percentile(draws,[2.5,97.5],axis=0).T,strict=True)}


def main():
    check_freeze()
    receipt = read(OUT/"prediction_lock.json")
    if digest(OUT/"predictions.json") != receipt["predictions_sha256"] or digest(OUT/"training_lock.json") != receipt["training_lock_sha256"]:
        raise ValueError("Ranges must be sealed before scoring")
    trained = read(OUT/"training.json")
    method = trained["method"]
    ranges = read(OUT/"predictions.json")
    role_names = ("development","calibration")
    meals = {r["photo"] for r in ranges}
    if len(ranges)!=158 or len(meals)!=158 or {r["role"] for r in ranges} != set(role_names):
        raise ValueError("Unexpected range cohort")
    scale = {r["id"]:r for r in allowed_table_rows(meals)}
    if set(scale)!=meals:
        raise ValueError("Missing original scale record")
    density = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    result = {}
    for role in role_names:
        data = [r for r in ranges if r["role"]==role]
        details, correct, known = [],[],[]
        proposed, hit, extra, missed, true_count, covered_known_low, covered_false = 0,0,0,0,0,0,0
        for r in data:
            truth = scale[r["photo"]]
            if truth["patient_group"]!=r["person"]:
                raise ValueError("Test person differs from registered identity")
            actual = {i["food_id"]:i["grams"] for i in truth["portions"]}
            if len(actual)!=len(truth["portions"]):
                raise ValueError("Duplicate ground-truth food")
            candidates = set(r["proposed"])
            if len(candidates)!=len(r["proposed"]):
                raise ValueError("Repeated forecast dish")
            supported = {int(k):v for k,v in r["all_supported_ranges"].items()}
            true_count += len(actual)
            proposed += len(candidates)
            hit += len(candidates & actual.keys())
            extra += len(candidates - actual.keys())
            missed += len(actual.keys() - candidates)
            covered_false += len((candidates-actual.keys()) & supported.keys())
            covered_known_low += len(actual.keys() - supported.keys())
            for code in actual.keys() & supported.keys():
                q = supported[code]
                item = {"photo":r["photo"],"person":r["person"],"food":code,"actual":actual[code],"point":q["point"],
                        "bounds":q["bounds"],"per_g":density[code],"proposed":code in candidates}
                known.append(item)
                if code in candidates:
                    correct.append(item)
                details.append({"photo":r["photo"],"person":r["person"],"food":code,"recognized":code in candidates,
                                "reference_g":actual[code],"point_g":q["point"],"selected_band_g":q["bounds"][method]})
        groups = {"correctly_named_nine_peer":correct,"all_known_name_nine_peer":known,
                  "rice_correct_nine_peer":[i for i in correct if i["food"] in RICE],
                  "nonrice_correct_nine_peer":[i for i in correct if i["food"] not in RICE]}
        summaries = {scope:{m:metrics(records,m) for m in METHODS} for scope,records in groups.items()}
        main_stats = summaries["correctly_named_nine_peer"][method]
        result[role] = {"meals":len(data),"people":len({r["person"] for r in data}),"actual":true_count,"proposed":proposed,
            "hits":hit,"missed":missed,"extra":extra,"correct_named_without_nine_peer_band":hit-len(correct),
            "false_named_with_nine_peer_band":covered_false,"known_named_without_nine_peer_band":covered_known_low,
            "matched_and_covered_over_all_true":main_stats["covered"]/true_count,
            "matched_and_covered_over_all_proposed":main_stats["covered"]/proposed,"intervals":summaries,
            "paired_selected_minus":{baseline:contrasts(correct,method,baseline) for baseline in ("nine_peer_range","fixed_grams")}}
        put(OUT/(role+"_supported_dishes.json"),details)
    put(OUT/"metrics.json",result)
    put(OUT/"score_lock.json",{"utc":utc(),"metrics_sha256":digest(OUT/"metrics.json"),"predictions_lock_sha256":digest(OUT/"prediction_lock.json"),
        "scorer_sha256":digest(Path(__file__)),"portion_details_sha256":{role:digest(OUT/(role+"_supported_dishes.json")) for role in role_names}})
    for role,s in result.items():
        summary = s["intervals"]["correctly_named_nine_peer"][method]
        print(role,method,summary["covered"],"/",summary["portions"],"mean width",summary["mean_width_g"],flush=True)


if __name__ == "__main__":
    main()
