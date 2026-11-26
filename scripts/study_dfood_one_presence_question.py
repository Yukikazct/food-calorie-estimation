"""Ask at most one yes/no question about a reported or not-yet-reported dish."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from study_dfood_candidate_ranges import CAL_FEATURE,CAL_WORK,DEV_FEATURE,DEV_WORK,GALLERY,MENU,SET,digest,put,read,utc
from study_dfood_one_candidate_review import one_per_person

OUT = ROOT/"runs/dfood_one_presence_question_v1"
RULES = ("reported_highest_kcal","reported_lowest_score","reported_weighted_false_kcal",
         "missing_highest_score","missing_weighted_kcal","mixed_weighted_kcal","mixed_proxy_total")
CONTROLS = ("unchanged","random_reported","random_shortlist","reported_highest_kcal","missing_highest_score")
ARMS = ("unchanged","random_reported","random_shortlist",*RULES)
SCENARIOS = ("one_yes_no_reference_grams","yes_no_plus_scale_when_present")
KEYS = ("meals","portions","asked","asked_reported","asked_unreported","answered_yes","false_report_removed",
        "new_true_added","extra_weighings","post_true_positive","post_proposals","post_exact_menu",
        "inclusive_g_sum","inclusive_kcal_sum","meal_g_abs","meal_kcal_abs")


def freeze():
    deps = [Path(__file__),Path(__file__).with_name("study_dfood_set_prediction.py"),GALLERY,MENU,
            SET/"model.json",SET/"selection.json",SET/"both_locked.json",SET/"development/predictions.json",SET/"calibration/predictions.json",
            SET/"rgb/verification.json",ROOT/"runs/dfood_one_candidate_review_v1/training_lock.json",
            ROOT/"runs/named_rgb_grams_v1/dfood/train.json",DEV_FEATURE,CAL_FEATURE,DEV_WORK,CAL_WORK]
    OUT.mkdir(exist_ok=False)
    put(OUT/"protocol.json",{"utc":utc(),"scope":"Fixed image model. Only 418 training meals and the two existing historical "
        "development (89) and calibration (69) cohorts. Never use final-role photos or measurements. Offline simulated error-free "
        "answers; no product interaction, behavioral conclusion or timing data.",
        "equal_primary_budget":"One yes/no if an eligible dish can be queried, never a second name. For a reported dish, yes leaves "
            "existing grams, no removes it. For an unreported dish, yes adds the already frozen median weight of nine different "
            "training people for that same dish, no leaves the meal unchanged. Never infer a second dish from an answer. All other "
            "omissions or spurious candidates count. No target gram value is used in the primary scenario.",
        "costlier_secondary":"Use exactly the same prelocked choice and binary answers. If yes, additionally take an error-free "
            "scale measurement and use it in place of the predicted grams for either an existing or a newly added dish. No additional "
            "weighing when no. Report numbers of additional weighings; no pooled comparison of the two input budgets.",
        "selection":"Seven fixed rules, choose one by minimum person-balanced whole-meal kcal MAE in the primary one-binary-question "
            "scenario from four outer folds of the 418 training meals. Refit both name heads without outer query people and restrict all "
            "image neighbors and meal proxies to other folds. Tie-break by inclusive per-true-dish kcal then registered order. "
            "Lock every rule's single question and its preliminary weight for 89+69 before accessing answers; never change selection afterward.",
        "candidate_pool":"Registered fused name scores, age-independent same-dish training weights. Reported = score >=0.50 as before. "
            "Unreported = score <0.50 with at least nine distinct same-dish reference people; input is one original RGB. "
            "An order can inspect several below-threshold scores but can ask about at most one unreported food. For random shortlisting, "
            "allow only the highest-scored eligible unreported dish plus all reported names. Uniform random expected losses are calculated "
            "exactly by enumerating one question at a time. All ties favor higher original name score then smaller food ID.",
        "rules":{"reported_highest_kcal":"Highest estimated E among existing dishes, E is question's predicted kcal.",
            "reported_lowest_score":"Lowest name score S among existing dishes.","reported_weighted_false_kcal":"Largest (1-S)E among existing dishes.",
            "missing_highest_score":"Highest S among eligible unreported.","missing_weighted_kcal":"Largest SE among eligible unreported.",
            "mixed_weighted_kcal":"Across both pools choose largest (1-S)E if reported or SE otherwise.",
            "mixed_proxy_total":"Before asking, compare current meal estimate to total-kcal median of nine other visually similar people. "
                "Weight potential drop in absolute error to that proxy by (1-S) if deletion is possible or S if addition is possible."},
        "controls":list(CONTROLS),"analysis":"Whole-meal absolute kcal (primary); inclusive grams and kcal per actual named dish, "
            "meal mass MAE, numbers of yes/no/new true items/removed false items, final precision, recall and exact menus. "
            "Selected minus controls person-cluster bootstrap 4,000 draws seed 20261126 independently per evaluation role, descriptive. "
            "The no-question control must reproduce existing published values on both roles. Question selection never uses measured "
            "answers; score only for the prespecified existing participants.",
        "sha256":{str(p.relative_to(ROOT)):digest(p) for p in deps}})
    put(OUT/"freeze_lock.json",{"utc":utc(),"protocol_sha256":digest(OUT/"protocol.json")})


def check():
    spec = read(OUT/"protocol.json")
    if digest(OUT/"protocol.json") != read(OUT/"freeze_lock.json")["protocol_sha256"]:
        raise ValueError("Yes/no protocol changed")
    for name,h in spec["sha256"].items():
        if digest(ROOT/name)!=h:
            raise ValueError(f"Yes/no experiment input changed: {name}")


def best(pool, value):
    return max(pool,key=lambda v:(value(v),v["score"],-v["food"]))["food"] if pool else None


def build(scores, ranks, grams, codes, people, density, meal_kcal):
    offered, missing = [],[]
    for j,s in enumerate(scores):
        found = s>=.50
        ref = ranks[grams[ranks,j]>0]
        donors = one_per_person(ref,people)
        if not len(donors) and found:
            raise ValueError("Reported food unsupported in this training fold")
        if not found and len(donors)<9:
            continue
        point = float(np.median(grams[donors,j]))
        k = int(codes[j])
        row = {"food":k,"score":float(s),"g":point,"kcal":point*density[k],"people":len(donors),"reported":bool(found)}
        (offered if found else missing).append(row)
    all_items = offered+missing
    total = sum(i["kcal"] for i in offered)
    proxy = float(np.median(meal_kcal[one_per_person(ranks,people)]))
    gap = total-proxy
    def error_value(i):
        return ((1-i["score"]) if i["reported"] else i["score"])*i["kcal"]
    def reduction(i):
        pr = (1-i["score"]) if i["reported"] else i["score"]
        changed_gap = gap-i["kcal"] if i["reported"] else gap+i["kcal"]
        return pr*(abs(gap)-abs(changed_gap))
    proposed_missing = best(missing,lambda i:i["score"])
    selected = {"reported_highest_kcal":best(offered,lambda i:i["kcal"]),
                "reported_lowest_score":best(offered,lambda i:-i["score"]),
                "reported_weighted_false_kcal":best(offered,error_value),"missing_highest_score":proposed_missing,
                "missing_weighted_kcal":best(missing,error_value),"mixed_weighted_kcal":best(all_items,error_value),
                "mixed_proxy_total":best(all_items,reduction)}
    reported = [i["food"] for i in offered]
    shortlist = reported + ([proposed_missing] if proposed_missing is not None else [])
    needed = set(v for v in selected.values() if v is not None) | set(shortlist) | set(reported)
    return {"menu":{i["food"]:i["g"] for i in offered}, "candidates":[i for i in all_items if i["food"] in needed],
            "proxy_kcal":proxy,"selected":selected,"random_reported":reported,"random_shortlist":shortlist}


def user_outcomes(record, truth, density, weighed):
    menu = {int(k):v for k,v in record["menu"].items()}
    items = {c["food"]:c for c in record["candidates"]}
    def answer(code):
        updated = dict(menu)
        positive = code in truth
        existing = code in menu
        if code is not None:
            if positive:
                updated[code] = truth[code] if weighed else items[code]["g"]
            else:
                updated.pop(code,None)
        residual = {c:updated.get(c,0.)-truth.get(c,0.) for c in sorted(truth.keys()|updated.keys())}
        return np.asarray([1,len(truth),code is not None,existing,code is not None and not existing,positive,existing and not positive,
            positive and not existing,weighed and positive,len(truth.keys() & updated.keys()),len(updated),truth.keys()==updated.keys(),
            sum(abs(d) for d in residual.values()),sum(abs(d)*density[c] for c,d in residual.items()),abs(sum(residual.values())),
            abs(sum(d*density[c] for c,d in residual.items()))],dtype=np.float64)
    already = {code:answer(code) for code in set(items)|{None}}
    out = {"unchanged":already[None]}
    for arm in ("random_reported","random_shortlist"):
        options = record[arm]
        out[arm] = np.stack([already[c] for c in options]).mean(axis=0) if options else already[None]
    out.update({s:already[c] for s,c in record["selected"].items()})
    return out


def model_data():
    import torch
    from study_dfood_region_bags import data
    torch.set_num_threads(2)
    train,dev,codes,grams,whole,folds,tensors,native = data()
    density = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    codes = np.asarray(codes)
    total_energy = grams @ np.array([density[int(c)] for c in codes])
    return train,dev,codes,grams,whole,folds,tensors,native,density,total_energy


def training():
    check()
    from study_dfood_set_prediction import AUXILIARY, train_head
    from study_dfood_region_bags import run_fold
    from study_dfood_singleton_supervision import single_data
    tr,_,codes,grams,whole,folds,tensors,native,dc,kcal = model_data()
    extra = (*single_data(codes.tolist()),read(AUXILIARY/"train_pairs.json"))
    persons = np.asarray([r["group"] for r in tr])
    counts = np.zeros(4)
    values = {arm:defaultdict(list) for arm in ARMS}
    proof = []
    for number,fold in enumerate(folds):
        held = np.array([r["validation_group"] in fold for r in tr])
        use,which = np.flatnonzero(~held),np.flatnonzero(held)
        if set(persons[use]) & set(persons[which]):
            raise ValueError("Query group leaked into fitting people")
        base = run_fold(tr,use,which,tensors,native,True,[36])[36]
        heads,_ = train_head("four_hidden_exemplars",tr,use,which,tensors,native,extra,[56])
        scores = (base+heads[56])/2
        ranks = use[np.argsort(-(whole[which]@whole[use].T),axis=1,kind="stable")]
        for j,i in enumerate(which):
            q = build(scores[j],ranks[j],grams,codes,persons,dc,kcal)
            actual = {int(codes[k]):float(grams[i,k]) for k in np.flatnonzero(grams[i]>0)}
            outcomes = user_outcomes(q,actual,dc,False)
            baseline = outcomes["unchanged"]
            counts += [baseline[12],baseline[1],baseline[9],baseline[10]]
            for arm,v in outcomes.items():
                values[arm][str(persons[i])].append(v)
        proof.append({"fold":number,"fitting_people":len(set(persons[use])),"query_people":sorted(set(persons[which])),"meals":len(which)})
        print("yes/no ordering training-person fold",number+1,flush=True)
    parent = read(SET/"selection.json")
    frozen = next(r["counts"] for r in parent["grid"] if r["parameters"]==parent["selected"])
    if not np.allclose(counts,frozen):
        raise ValueError("Original training-fold ranks and quantities failed to reproduce")
    summaries = {}
    for arm,by_person in values.items():
        summed = np.stack([np.sum(v,axis=0) for v in by_person.values()])
        totals = summed.sum(axis=0)
        summaries[arm] = {"person_balanced_meal_kcal":float(np.mean(summed[:,15]/summed[:,0])),
                          "inclusive_kcal":float(totals[13]/totals[1]),"meal_kcal":float(totals[15]/totals[0]),
                          "new_true_added":float(totals[7]),"false_report_removed":float(totals[6])}
    selected = min(RULES,key=lambda r:(summaries[r]["person_balanced_meal_kcal"],summaries[r]["inclusive_kcal"],RULES.index(r)))
    put(OUT/"training.json",{"utc":utc(),"selected":selected,"rules":summaries,"folds":proof,"verified_fourfold_counts":counts.tolist()})
    put(OUT/"training_lock.json",{"utc":utc(),"training_sha256":digest(OUT/"training.json"),"protocol_sha256":digest(OUT/"protocol.json")})
    print("selected one binary question strategy",selected,flush=True)


def predict():
    check()
    from study_dfood_set_prediction import estimate
    from replay_dfood_augmented_menu import cached_views
    if digest(OUT/"training.json")!=read(OUT/"training_lock.json")["training_sha256"]:
        raise ValueError("Question rule changed after training")
    tr,dev,codes,grams,whole,_,tensors,_,dc,kcal = model_data()
    n = len(tr)
    people = np.asarray([r["group"] for r in tr])
    cal,region,mask,cw = cached_views()
    work = (("development",dev,tuple(x[n:] for x in tensors[:3])),("calibration",cal,(region,mask,cw)))
    output = []
    for role,records,features in work:
        got,_,_,scores,threshold = estimate(SET,*features)
        if not np.array_equal(got,codes) or threshold!=.5:
            raise ValueError("Name model or label map changed")
        previous = read(SET/role/"predictions.json")
        if [r["photo"] for r in records] != [r["photo"] for r in previous]:
            raise ValueError("Prior forecast role order differs")
        for i,(r,p) in enumerate(zip(records,previous,strict=True)):
            if r["group"] in people:
                raise ValueError("A historical query is present in the training gallery")
            if r.get("plate_bbox",True) is None:
                q = {"menu":{},"candidates":[],"proxy_kcal":None,"selected":{v:None for v in RULES},
                     "random_reported":[],"random_shortlist":[]}
            else:
                rank = np.argsort(-(features[2][i].numpy() @ whole[:n].T),kind="stable")
                q = build(scores[i],rank,grams,codes,people,dc,kcal)
            expected = {v["food_id"]:v["estimated_g"] for v in p["suggestions"]["set_prediction"]}
            if q["menu"]!=expected:
                raise ValueError("Fixed automatic menu and its weights differ")
            output.append({"role":role,"person":r["group"],"photo":r["photo"],**q})
    put(OUT/"questions_before_answers.json",output)
    put(OUT/"question_lock.json",{"utc":utc(),"questions_sha256":digest(OUT/"questions_before_answers.json"),
        "training_sha256":digest(OUT/"training.json"),"queries":len(output),"selected":read(OUT/"training.json")["selected"]})
    print("both yes/no cohorts sealed",len(output),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","training","predict"])
    args = parser.parse_args()
    {"freeze":freeze,"training":training,"predict":predict}[args.action]()
