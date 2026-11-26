"""Choose one proposed food to verify on a mixed DFood plate using only pre-correction evidence."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from study_dfood_candidate_ranges import (CAL_FEATURE, CAL_WORK, DEV_FEATURE, DEV_WORK, GALLERY, MENU, SET, digest,
                                         put, read, utc)

OUT = ROOT/"runs/dfood_one_candidate_review_v1"
RULES = ("highest_kcal","lowest_name_score","widest_kcal_span","possible_wrong_name_kcal",
         "expected_dish_error_kcal","expected_increase_kcal","expected_meal_error_reduction")
BASELINES = ("unchanged","random_candidate","highest_kcal")
ARMS = ("unchanged","random_candidate",*RULES,"best_with_answer_or_skip")
KEYS = ("portions","meals","asked","chose_true","deleted_false","mass_dish_error_g","energy_dish_error_kcal",
        "mass_meal_error_g","energy_meal_error_kcal","meal_improved","meal_worsened","meal_unchanged")


def freeze():
    deps = [Path(__file__),Path(__file__).with_name("study_dfood_set_prediction.py"), GALLERY, MENU, SET/"model.json",SET/"selection.json",
            SET/"both_locked.json",SET/"development/predictions.json",SET/"calibration/predictions.json",
            ROOT/"runs/named_rgb_grams_v1/dfood/train.json",DEV_FEATURE,CAL_FEATURE,DEV_WORK,CAL_WORK]
    OUT.mkdir(exist_ok=False)
    put(OUT/"protocol.json",{"utc":utc(),"objective":"If exactly one automatically proposed dish may be reviewed, which order best "
        "reduces whole-meal source-density kcal error? Study only existing 418 training, 89 development, 69 historical calibration "
        "meals, never use the final confirmation role. No actual user or interface timing was tested.",
        "simulated_action":"When at least one dish is reported, select one name. If that name exists in official weighed items, "
            "replace its grams with its actual measured amount. If the name is false, remove it. No new missing dish is added; "
            "all other predictions and missing portions stay unchanged. Exact weighing and error-free user review are upper-bound assumptions. "
            "An action can worsen net meal kcal when a former error canceled another. Empty answer list has no action.",
        "controls":["unchanged","uniform random among candidates, average the resulting losses exactly per meal","largest estimated kcal",
                    "post-label oracle, choosing best answer or skip for that meal's kcal only, upper limit not deployable"],
        "selection":"Refit both registered image-only name models on the four existing training-person folds, use only each "
            "fold's fitting people for nine-neighbor recipe weights, densities and proxy meal totals. Choose one fixed rule by minimum "
            "person-balanced mean absolute whole-meal kcal after the action, tie break inclusive absolute dish kcal per actual portion "
            "then registered rule order. Freeze rule, then rank the 89+69 photos without consulting the answers and lock both before evaluation. "
            "Do not select or tune on either reused evaluation cohort.",
        "evidence":"Each peer contributes its most similar training plate at most once. S = frozen automatic name score, E = proposed "
            "grams × official kcal/g. With fewer than 9 same-dish reference people use all available for internal heuristics. Frozen point "
            "is their median. Full-plate proxy = median of measured total kcal in nine visually nearest different training people; no target "
            "food list, numbers, actual energy or actual weights input. Name scores are heuristic weights without probability guarantees.",
        "rules":{"highest_kcal":"Max proposed kcal E; simple explicitly requested control.","lowest_name_score":"Min S.",
            "widest_kcal_span":"Max (highest-lowest retrieved same-dish gram) × kcal/g.",
            "possible_wrong_name_kcal":"Max (1-S) × E.","expected_dish_error_kcal":"Max (1-S)×E + S×mean(abs(peer_kcal-E)).",
            "expected_increase_kcal":"Max S×mean(peer_kcal) - E, allowing largest likely increase or smallest likely decrease.",
            "expected_meal_error_reduction":"Use proxy meal kcal above. For each item replace its E with zero with weight 1-S or with "
                "each peer-derived kcal with weight S/n; choose lowest expected absolute after-correction error to the proxy."},
        "ties":"For equal scores, higher original dish name score, then smaller numeric dish ID. Zero requested only when no candidates.",
        "metrics":"Primary all-meal MAE of source-density kcal; paired participant bootstrap (4000 draws, seed 20261126). "
            "Secondary inclusive named-dish kcal and grams per true portion, net meal grams MAE, false-candidate deletions, meals improved/"
            "worse/unchanged; descriptive. Report both historical roles separately, sharing each photo's initial menu and oracle correction. "
            "Report primary and secondary differences of the training-selected strategy versus unchanged, random, and largest estimated kcal.",
        "sha256":{str(p.relative_to(ROOT)):digest(p) for p in deps}})
    put(OUT/"freeze_lock.json",{"utc":utc(),"protocol_sha256":digest(OUT/"protocol.json")})


def check():
    protocol = read(OUT/"protocol.json")
    if digest(OUT/"protocol.json") != read(OUT/"freeze_lock.json")["protocol_sha256"]:
        raise ValueError("Review experiment protocol lock changed")
    for name,sha in protocol["sha256"].items():
        if digest(ROOT/name)!=sha:
            raise ValueError(f"Registered review input changed: {name}")


def one_per_person(ranked, people):
    _, first = np.unique(people[ranked],return_index=True)
    return ranked[np.sort(first)[:9]]


def make_review(scored, ranks, grams, names, people, dc, source_kcal):
    references = one_per_person(ranks,people)
    proxy = float(np.median(source_kcal[references]))
    items = []
    for code,score,expected_mass in scored:
        j = int(np.searchsorted(names,code))
        if j>=len(names) or names[j]!=code:
            raise ValueError("Proposed unseen code")
        candidates = ranks[grams[ranks,j]>0]
        if len(candidates)==0:
            raise ValueError("Proposed code has no fitting person's measured reference")
        peers = grams[one_per_person(candidates,people),j].astype(float)
        point = float(np.median(peers))
        if expected_mass is not None and abs(point-expected_mass)>1.e-6:
            raise ValueError(f"Current review features changed a frozen candidate mass: {code}")
        ref_kcal = peers * dc[int(code)]
        energy = point * dc[int(code)]
        items.append({"food":int(code),"score":float(score),"g":point,"kcal":energy,
                      "peer_people":len(peers),"peer_span_kcal":float(np.ptp(ref_kcal)),
                      "peer_mean_kcal":float(ref_kcal.mean()),"peer_absdev_kcal":float(np.mean(abs(ref_kcal-energy))),
                      "ref_energy":ref_kcal})
    total = sum(i["kcal"] for i in items)
    ranks_by_rule = defaultdict(list)
    for i in items:
        s,e = i["score"],i["kcal"]
        rest = total-e
        remaining = (1-s)*abs(rest-proxy)+s*np.mean(abs(rest+i.pop("ref_energy")-proxy))
        values = [e,1-s,i["peer_span_kcal"],(1-s)*e,(1-s)*e+s*i["peer_absdev_kcal"],
                  s*i["peer_mean_kcal"]-e,abs(total-proxy)-remaining]
        for key,value in zip(RULES,values,strict=True):
            ranks_by_rule[key].append((float(value),s,-i["food"],i["food"]))
    return {"items":items,"proxy_meal_kcal":proxy,
            "selected":{k:max(ranks_by_rule[k])[-1] if items else None for k in RULES}}


def meal_outcomes(review,truth,dc):
    items = review["items"]
    predicted = {i["food"]:i["g"] for i in items}
    errors = {c:predicted.get(c,0)-truth.get(c,0) for c in sorted(predicted.keys() | truth.keys())}
    energies = {c:d*dc[c] for c,d in errors.items()}
    total_g,total_k = sum(errors.values()),sum(energies.values())
    all_g,all_k = sum(map(abs,errors.values())),sum(map(abs,energies.values()))
    def one(code):
        g = 0. if code is None else errors[code]
        k = 0. if code is None else energies[code]
        after = abs(total_k-k)
        change = after - abs(total_k)
        return np.array((len(truth),1.,int(code is not None),int(code in truth),int(code is not None and code not in truth),
                         all_g-abs(g),all_k-abs(k),abs(total_g-g),after,int(change < -1.e-8),
                         int(change > 1.e-8),int(abs(change)<=1.e-8)),dtype=np.float64)
    unchanged = one(None)
    possibilities = [one(i["food"]) for i in items]
    result = {"unchanged":unchanged,"random_candidate":np.mean(possibilities,axis=0) if items else unchanged,
              "best_with_answer_or_skip":min([unchanged,*possibilities],key=lambda v:v[8])}
    result.update({k:one(v) for k,v in review["selected"].items()})
    return result


def cv():
    import torch
    from study_dfood_set_prediction import AUXILIARY, train_head
    from study_dfood_region_bags import data, run_fold
    from study_dfood_singleton_supervision import single_data

    torch.set_num_threads(2)
    train,_,codes,grams,whole,folds,tensors,native = data()
    codes = np.asarray(codes)
    n = len(train)
    grams,whole = grams[:n],whole[:n]
    extra = (*single_data(codes.tolist()),read(AUXILIARY/"train_pairs.json"))
    groups = np.asarray([r["group"] for r in train])
    density = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    total_energy = grams @ np.array([density[int(c)] for c in codes])
    by_arm = {arm:defaultdict(list) for arm in ARMS}
    count = np.zeros(4)
    per_fold = []
    for number,fold in enumerate(folds):
        belongs = np.array([r["validation_group"] in fold for r in train])
        fit,which = np.flatnonzero(~belongs),np.flatnonzero(belongs)
        if set(groups[fit]) & set(groups[which]):
            raise ValueError("A person leaked across review-selection fold")
        base = run_fold(train,fit,which,tensors,native,True,[36])[36]
        new,_ = train_head("four_hidden_exemplars",train,fit,which,tensors,native,extra,[56])
        scores = (new[56]+base)/2
        ranking = fit[np.argsort(-(whole[which] @ whole[fit].T),axis=1,kind="stable")]
        for ix,i in enumerate(which):
            ids = np.flatnonzero(scores[ix]>=.5)
            scored = [(int(codes[j]),float(scores[ix,j]),None) for j in ids]
            if len(set(groups[ranking[ix]]) & set(groups[which])):
                raise ValueError("Review proxy used query-fold evidence")
            review = make_review(scored,ranking[ix],grams,codes,groups,density,total_energy)
            truth = {int(codes[j]):float(grams[i,j]) for j in np.flatnonzero(grams[i]>0)}
            outcomes = meal_outcomes(review,truth,density)
            count += [outcomes["unchanged"][5],len(truth),sum(int(codes[j]) in truth for j in ids),len(ids)]
            for arm,values in outcomes.items():
                by_arm[arm][str(groups[i])].append(values)
        per_fold.append({"fold":number,"query_people":sorted(set(groups[which])),"query_meals":len(which),"gallery_people":len(set(groups[fit]))})
        print("review ordering training-person fold",number+1,flush=True)
    old = read(SET/"selection.json")
    target = next(r["counts"] for r in old["grid"] if r["parameters"]==old["selected"])
    if not np.allclose(count,target):
        raise ValueError(f"Frozen four-fold candidate/grams baseline failed to reproduce {count} vs {target}")
    stats = {}
    for arm,g in by_arm.items():
        per = np.stack([np.sum(rows,axis=0) for rows in g.values()])
        stats[arm] = {"person_balanced_meal_kcal":float(np.mean(per[:,8]/per[:,1])),
                      "dish_kcal_per_true":float(per[:,6].sum()/per[:,0].sum()),"meal_kcal":float(per[:,8].sum()/per[:,1].sum())}
    best = min(RULES,key=lambda k:(stats[k]["person_balanced_meal_kcal"],stats[k]["dish_kcal_per_true"],RULES.index(k)))
    return {"utc":utc(),"best":best,"all_rules":stats,"folds":per_fold,"original_fourfold_counts_verified":count.tolist()}


def train():
    check()
    spec = cv()
    put(OUT/"training.json",spec)
    put(OUT/"training_lock.json",{"utc":utc(),"training_sha256":digest(OUT/"training.json"),"protocol_sha256":digest(OUT/"protocol.json")})
    print("one-review rule chosen in training",spec["best"],flush=True)


def predict():
    check()
    plan = read(OUT/"training.json")
    if digest(OUT/"training.json") != read(OUT/"training_lock.json")["training_sha256"]:
        raise ValueError("Selected rule changed")
    with np.load(GALLERY,allow_pickle=False) as f:
        grams,codes,people,vec = f["grams"],f["codes"],f["people"],f["vec"].astype(np.float32)
    dc = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    source_kcal = grams @ np.array([dc[int(c)] for c in codes])
    dev,cal = read(DEV_WORK),read(CAL_WORK)
    with np.load(DEV_FEATURE,allow_pickle=False) as f:
        desc = {r["photo"]:f[r["photo"]].astype(np.float32) for r in dev}
    with np.load(CAL_FEATURE,allow_pickle=False) as f:
        if list(f["photos"]) != [r["photo"] for r in cal]:
            raise ValueError("Historical calibration descriptors changed")
        desc.update(dict(zip(f["photos"],f["whole"].astype(np.float32),strict=True)))
    output = []
    for role,rows in (("development",dev),("calibration",cal)):
        path = SET/role/"predictions.json"
        if digest(path) != read(SET/"both_locked.json")[role]:
            raise ValueError("Initial meal suggestions changed")
        original = read(path)
        if [r["photo"] for r in rows] != [r["photo"] for r in original]:
            raise ValueError("Photo assignment differs")
        for work,row in zip(rows,original,strict=True):
            if work["group"] in people:
                raise ValueError("Proxy includes a query person")
            photo = work["photo"]
            candidates = [(r["food_id"],r["score"],r["estimated_g"]) for r in row["suggestions"]["set_prediction"]]
            ranks = np.argsort(-(desc[photo] @ vec.T),kind="stable")
            review = make_review(candidates,ranks,grams,codes,people,dc,source_kcal)
            output.append({"role":role,"photo":photo,"person":work["group"],**review})
    put(OUT/"selected_before_answers.json",output)
    put(OUT/"prediction_lock.json",{"utc":utc(),"rankings_sha256":digest(OUT/"selected_before_answers.json"),
        "protocol_sha256":digest(OUT/"protocol.json"),"training_sha256":digest(OUT/"training.json"),"roles":{"development":len(dev),"calibration":len(cal)},
        "selected_rule":plan["best"]})
    print("sealed all 158 review choices",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","train","predict"])
    args = parser.parse_args()
    {"freeze":freeze,"train":train,"predict":predict}[args.action]()
