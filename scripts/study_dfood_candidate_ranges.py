"""Fit empirical gram ranges around frozen same-dish point estimates using DFood training people only."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/dfood_candidate_ranges_v1"
SET = ROOT / "runs/dfood_set_prediction_v1"
GALLERY = ROOT / "runs/dfood_region_bag_cli_v1/references.npz"
TRAIN = ROOT / "runs/named_rgb_grams_v1/dfood"
DEV_FEATURE = ROOT / "runs/dfood_local_reference_neighbors_v1/global_features.npz"
CAL_FEATURE = ROOT / "runs/dfood_augmented_menu_calibration_v1/features.npz"
DEV_WORK = ROOT / "runs/dfood_photo_to_meal_v1/images_only.json"
CAL_WORK = ROOT / "runs/dfood_region_bags_calibration_v1/worklist.json"
MENU = ROOT / "data/processed/chinese_portions_v2/menu.json"
METHODS = ("nine_peer_range", "fixed_grams", "relative", "dish_grams", "dish_signed", "nearby_spread")
ALPHA = .2


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def put(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    paths = [Path(__file__), Path(__file__).with_name("study_dfood_set_prediction.py"), Path(__file__).with_name("study_dfood_region_bags.py"),
             GALLERY, TRAIN/"train.json", TRAIN/"protocol.json", DEV_FEATURE, CAL_FEATURE, DEV_WORK, CAL_WORK, MENU,
             SET/"model.json",SET/"selection.json",SET/"both_locked.json",SET/"rgb/verification.json",
             SET/"development/predictions.json",SET/"calibration/predictions.json",
             ROOT/"runs/named_portion_runtime_development_v1/metrics.json", ROOT/"foodcal/named_portion.py"]
    OUT.mkdir(exist_ok=False)
    put(OUT/"protocol.json", {
        "utc":utc(), "question":"For an automatically proposed dish whose name is correct and has nine different reference people, "
            "how often can an empirical range around its fixed median include the measured grams, and at what width? "
            "The manual known-name nine-person path is scored separately. No guarantee of individual-meal coverage.",
        "scope":"Only existing 418 mixed training meals/55 people, 89 development meals/13 people and the separate historical "
            "69 calibration meals/10 people. No final-role image, forecast, gram row, metric or tuning signal is used here. "
            "Fixed menu recognizer settings were already selected on the four training folds. Freeze one interval method and its "
            "fitted parameters on training alone; do not choose or refit using either historical evaluation role.",
        "training":"For each original outer training fold refit the frozen recognizer without any outer query people and verify the "
            "four-fold recall/counts against the original fusion selection. Fit range parameters using only that fold's training "
            "people: leave the queried participant and its validation group out of same-dish retrieval, keep the nine nearest "
            "distinct people only. Fit empirical quantiles to all known-name, nine-peer residuals, weighting each participant equally "
            "within their available records. On final fit repeat leave-one-person/validation-group-out using all 55 training people.",
        "methods":{"nine_peer_range":"Frozen unadjusted minimum/maximum of the nine peers, around their median.",
            "fixed_grams":"Symmetric radius given by the participant-balanced 80th percentile absolute gram residual.",
            "relative":"Symmetric radius = point estimate times the 80th percentile absolute proportional residual.",
            "dish_grams":"Same-recipe version of fixed grams when at least 8 training people and 15 residuals, otherwise pooled radius.",
            "dish_signed":"Same-recipe 10th/90th signed-gram residual quantiles with same fallback; include the point in the band.",
            "nearby_spread":"Scale the peer median absolute deviation (minimum five grams) by the 80th percentile normalized absolute residual."},
        "bound_rule":"Clip lower gram endpoints at zero, keep the center in every band, use float values for scoring.",
        "selection":"Minimize mean interval score per person (equal people) on outer-held correctly recognized dishes with nine "
            "reference people. Score = width + 2/alpha times the distance outside the band, alpha=0.20. Ties use listed method order. "
            "This evaluates the range calibration, not another unbiased estimate of point-model selection. Baseline nine-peer and "
            "global fixed grams remain separate independent comparisons even if selected.",
        "metrics":"Coverage numerator and denominator, person-balanced coverage, mean/median width in grams and source kcal, "
            "interval score, observed tail misses and worst-person descriptive coverage. Report primary correctly recognized >=9, "
            "secondary known-name >=9, below-nine unsupported, errors of discovery and coverage out of all true portions. "
            "No band assigned to missed/false names; no meal-kcal range inferred from individual dish bands. Track rice and "
            "nonrice in supported matched dishes. 4000 participant-paired resamples, seed 20261126 for coverage, width and interval "
            "score differences vs nine-peer and pooled-fixed methods separately per role; descriptive, no multiplicity adjustment.",
        "sha256":{str(p.relative_to(ROOT)):digest(p) for p in paths}})
    put(OUT/"freeze_lock.json",{"utc":utc(),"protocol_sha256":digest(OUT/"protocol.json")})


def check_freeze():
    protocol = read(OUT/"protocol.json")
    if read(OUT/"freeze_lock.json")["protocol_sha256"] != digest(OUT/"protocol.json"):
        raise ValueError("Empirical-range protocol changed")
    for name,h in protocol["sha256"].items():
        if digest(ROOT/name) != h:
            raise ValueError(f"Registered input changed {name}")


def nearest(rank, grams, people, code):
    match = rank[grams[rank,code]>0]
    if len(match) < 9:
        return None
    _, first = np.unique(people[match], return_index=True)
    if len(first) < 9:
        return None
    values = grams[match[np.sort(first)[:9]],code].astype(float)
    point = float(np.median(values))
    return {"point":point,"low":float(values.min()),"high":float(values.max()),"spread":max(5.,float(np.median(abs(values-point))))}


def sample_items(grams, people, codes, ranks, allowed, which):
    """All supported real dishes in requested queries. Ranks already excluded forbidden people."""
    rows = []
    for i in which:
        order = ranks[i]
        ranked = order[allowed[i][order]]
        for j in np.flatnonzero(grams[i] > 0):
            values = nearest(ranked, grams, people, j)
            if values is not None:
                rows.append({"index":int(i), "person":str(people[i]), "food":int(codes[j]), "actual":float(grams[i,j]), **values})
    return rows


def weighted_quantile(values, people, fraction):
    order = np.argsort(values, kind="stable")
    counts = Counter(people)
    weights = np.array([1./counts[p] for p in people])[order]
    pos = np.searchsorted(np.cumsum(weights), fraction*weights.sum(), side="left")
    return float(np.asarray(values)[order[min(int(pos),len(order)-1)]])


def fit_distribution(data):
    people = [r["person"] for r in data]
    residual = np.array([r["actual"] - r["point"] for r in data])
    point = np.array([r["point"] for r in data])
    mad = np.array([r["spread"] for r in data])
    q = lambda values, p: weighted_quantile(values,people,p)
    return {"absolute":q(abs(residual),.8), "relative":q(abs(residual)/point,.8), "spread":q(abs(residual)/mad,.8),
            "lower":min(0.,q(residual,.1)), "upper":max(0.,q(residual,.9)), "people":len(set(people)), "rows":len(data)}


def fit(rows):
    by_code = defaultdict(list)
    for r in rows:
        by_code[r["food"]].append(r)
    return {"global":fit_distribution(rows), "by_food":{
        str(k):fit_distribution(v) for k,v in by_code.items() if len(v)>=15 and len({r["person"] for r in v})>=8}}


def intervals(row, params):
    center = row["point"]
    glob = params["global"]
    local = params["by_food"].get(str(row["food"]),glob)
    sym = lambda rad:[max(0.,center-rad),center+rad]
    return {"nine_peer_range":[row["low"],row["high"]], "fixed_grams":sym(glob["absolute"]),
            "relative":sym(glob["relative"]*center), "dish_grams":sym(local["absolute"]),
            "dish_signed":[max(0.,center+local["lower"]),center+local["upper"]], "nearby_spread":sym(glob["spread"]*row["spread"])}


def interval_scores(actual,band):
    lo,hi = band
    outside = max(lo-actual,actual-hi,0.)
    return (lo <= actual <= hi, hi-lo, hi-lo+2/ALPHA*outside)


def cv_recognizer():
    import torch
    from study_dfood_set_prediction import AUXILIARY, train_head
    from study_dfood_region_bags import data, run_fold
    from study_dfood_singleton_supervision import single_data
    torch.set_num_threads(2)
    train, _, codes, grams, whole, folds, tensors, native = data()
    extra = (*single_data(codes), read(AUXILIARY/"train_pairs.json"))
    output = np.zeros((len(train),len(codes)),bool)
    qfold = np.full(len(train),-1)
    for f,fold in enumerate(folds):
        use = np.array([r["validation_group"] not in fold for r in train])
        fit_ids, query_ids = np.flatnonzero(use),np.flatnonzero(~use)
        if {train[i]["group"] for i in fit_ids} & {train[i]["group"] for i in query_ids}:
            raise ValueError("Person crossed recognition outer fold")
        base = run_fold(train,fit_ids,query_ids,tensors,native,True,[36])[36]
        scores,_ = train_head("four_hidden_exemplars",train,fit_ids,query_ids,tensors,native,extra,[56])
        output[query_ids] = .5*(base+scores[56]) >= .5
        qfold[query_ids] = f
        print("retrained registered name model, training-person fold",f+1,"of",len(folds),flush=True)
    actual = grams[:len(train)]>0
    spec = read(SET/"selection.json")
    counts = next(x["counts"] for x in spec["grid"] if x["parameters"]==spec["selected"])
    if [int(actual.sum()),int((output&actual).sum()),int(output.sum())] != list(map(int,counts[1:])):
        raise ValueError("Four-fold recognizer counts failed to reproduce")
    if (qfold<0).any():
        raise ValueError("Unassigned cross-fit query")
    return train, np.asarray(codes), grams[:len(train)], whole[:len(train)], qfold, output


def training():
    check_freeze()
    train,codes,grams,whole,folds,found = cv_recognizer()
    people = np.asarray([r["group"] for r in train])
    groups = np.asarray([r["validation_group"] for r in train])
    with np.load(GALLERY,allow_pickle=False) as fp:
        if (not np.array_equal(people,fp["people"]) or not np.array_equal(grams,fp["grams"])
                or not np.array_equal(whole,fp["vec"].astype(np.float32)) or not np.array_equal(codes,fp["codes"])):
            raise ValueError("Serving gallery and training table disagree")
    ranks = np.argsort(-(whole @ whole.T),axis=1,kind="stable")
    cross_person = (people[:,None] != people) & (groups[:,None] != groups)
    by_person = {method:defaultdict(list) for method in METHODS}
    fold_proof = []
    for number in range(4):
        fit_ids,query_ids = np.flatnonzero(folds!=number), np.flatnonzero(folds==number)
        fitting = (folds!=number)[None,:] & cross_person
        library = sample_items(grams,people,codes,ranks,fitting,fit_ids)
        test = sample_items(grams,people,codes,ranks,fitting,query_ids)
        if set(r["person"] for r in library) & set(r["person"] for r in test):
            raise ValueError("Range library saw an outer query person")
        params = fit(library)
        test = [r for r in test if found[r["index"],np.searchsorted(codes,r["food"])]]
        for r in test:
            for method,bounds in intervals(r,params).items():
                by_person[method][r["person"]].append(interval_scores(r["actual"],bounds))
        fold_proof.append({"fold":number,"fitting_people":sorted(set(people[fit_ids])),"query_people":sorted(set(people[query_ids])),
                           "range_library_portions":len(library),"scored_correct_nine_peer":len(test),"calibration":params})
    aggregate = {}
    for method,persons in by_person.items():
        values = np.stack([np.mean(records,axis=0) for records in persons.values()]).mean(axis=0)
        aggregate[method] = dict(zip(("person_balanced_coverage","person_balanced_width_g","person_balanced_interval_score"),map(float,values),strict=True))
    chosen = min(METHODS,key=lambda m:aggregate[m]["person_balanced_interval_score"])
    library = sample_items(grams,people,codes,ranks,cross_person,np.arange(len(train)))
    final = fit(library)
    put(OUT/"training.json", {"utc":utc(),"method":chosen,"methods":aggregate,"outer_folds":fold_proof,"training_people":len(set(people)),
        "training_meals":len(train),"fitting_residuals":len(library),"fitting_residual_people":len({r["person"] for r in library}),
        "fitted":final, "recognized_heldfold_candidates":int(found.sum()),"matched_heldfold_candidates":int((found & (grams>0)).sum())})
    put(OUT/"training_lock.json", {"utc":utc(),"training_sha256":digest(OUT/"training.json"),"protocol_sha256":digest(OUT/"protocol.json")})
    print("fixed using training only",chosen,aggregate[chosen],flush=True)


def predict():
    check_freeze()
    trained = read(OUT/"training.json")
    if digest(OUT/"training.json") != read(OUT/"training_lock.json")["training_sha256"]:
        raise ValueError("Interval calibration changed")
    with np.load(GALLERY,allow_pickle=False) as fp:
        grams,codes,people,vec = fp["grams"],fp["codes"],fp["people"],fp["vec"].astype(np.float32)
    descriptors = {}
    dev = read(DEV_WORK)
    cal = read(CAL_WORK)
    with np.load(DEV_FEATURE,allow_pickle=False) as fp:
        descriptors.update({r["photo"]:fp[r["photo"]].astype(np.float32) for r in dev})
    with np.load(CAL_FEATURE,allow_pickle=False) as fp:
        if list(fp["photos"]) != [r["photo"] for r in cal]:
            raise ValueError("Calibration feature order changed")
        descriptors.update(dict(zip(fp["photos"],fp["whole"].astype(np.float32),strict=True)))
    result = []
    for role,rows in (("development",dev),("calibration",cal)):
        prior = read(SET/role/"predictions.json")
        if digest(SET/role/"predictions.json") != read(SET/"both_locked.json")[role]:
            raise ValueError("Preexisting candidate lock changed")
        if [r["photo"] for r in rows] != [r["photo"] for r in prior]:
            raise ValueError("Candidate IDs or order changed")
        for r,p in zip(rows,prior,strict=True):
            if r["group"] in people:
                raise ValueError("Query appears in training people")
            photo = r["photo"]
            proposed = {c["food_id"]:c["estimated_g"] for c in p["suggestions"]["set_prediction"]}
            rank = np.argsort(-(descriptors[photo] @ vec.T),kind="stable")
            all_ranges = {}
            if r.get("plate_bbox",True) is not None:
                for j,code in enumerate(codes):
                    values = nearest(rank,grams,people,j)
                    if values is None:
                        continue
                    if code in proposed and proposed[code]!=values["point"]:
                        raise ValueError(f"Existing named dish median did not reproduce on {photo}/{code}")
                    all_ranges[int(code)] = {"point":values["point"],"bounds":intervals({"food":int(code),**values},trained["fitted"])}
            result.append({"role":role,"photo":photo,"person":r["group"],"proposed":list(proposed),"all_supported_ranges":all_ranges})
    put(OUT/"predictions.json",result)
    put(OUT/"prediction_lock.json",{"utc":utc(),"predictions_sha256":digest(OUT/"predictions.json"),"training_lock_sha256":digest(OUT/"training_lock.json"),
        "meals":len(result),"automatic_candidates":sum(len(r["proposed"]) for r in result)})
    print("sealed empirical intervals",len(result),"photos",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","training","predict"])
    args = parser.parse_args()
    {"freeze":freeze,"training":training,"predict":predict}[args.action]()
