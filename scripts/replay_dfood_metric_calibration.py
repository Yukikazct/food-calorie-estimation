"""Replay a fixed gram distance with NumPy, then score the additional historical calibration cohort."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from compare_dfood_metric_food_r1 import OFFICIAL
from prepare_named_rgb_mass import MENU, ROOT, digest, read, write_new
from replay_dfood_augmented_menu import CAL, OUT as CAL_FEATURES, score as score_calibration
from score_dfood_set_prediction_heldout import ground_truth
from study_dfood_metric_portions import BASE, GALLERY, OUTPUT, SET, prepare

METHODS = (BASE,"cosine_kernel","learned_kernel")


def numpy_estimates(query, food, library, projection):
    vec, grams, people = library
    # Keep one nearest image per person, using only weighed references for this dish.
    ranked = np.argsort(-(vec @ query),kind="stable")
    seen = set()
    neighbors = []
    for i in ranked:
        if grams[i,food] > 0 and people[i] not in seen:
            neighbors.append(i)
            seen.add(people[i])
    base = float(np.median(grams[neighbors[:9],food]))
    refs = vec[neighbors].astype(np.float64)
    measured = grams[neighbors,food]
    delta = ((refs-query)*8.) @ projection.T
    cosines = 12*(refs @ query)
    # The frozen torch model sorts a zero-padded row. Equal rounded gram readings have
    # unequal kernel weights; their sort order changes midpoint interpolation. Reuse
    # the deployed order, and independently record sensitivity to stable sorting.
    padded = np.zeros(len(np.unique(people)), dtype=np.float32)
    padded[:len(measured)] = measured
    order = torch.argsort(torch.from_numpy(padded)).numpy()
    order = order[order < len(measured)]
    stable = np.argsort(measured,kind="stable")
    output = {BASE:base}
    sensitivity = {}
    for name,log_w in (("cosine_kernel", cosines), ("learned_kernel",cosines - np.square(delta).sum(axis=1))):
        w = np.exp(log_w-np.max(log_w))
        midpoints = (w[order].cumsum() - .5*w[order])/w.sum()
        output[name] = float(np.interp(.5, midpoints, measured[order]))
        centers_stable = (w[stable].cumsum() - .5*w[stable])/w.sum()
        sensitivity[name] = abs(output[name] - float(np.interp(.5,centers_stable,measured[stable])))
    return output, sensitivity


def predict(out,model):
    check = read(model/"selection.json")
    if (check["chosen"] != "4_median" or check["kernel_control"] != "0_median" or
            digest(model/"projection.npy") != check["projection_sha256"]):
        raise ValueError("Expected fixed four-epoch weighted-median distance")
    work = CAL/"worklist.json"
    descriptors = CAL_FEATURES/"features.npz"
    prior = SET/"calibration/predictions.json"
    if (digest(prior) != read(SET/"both_locked.json")["calibration"] or
            digest(work) != read(CAL/"freeze.json")["worklist_sha256"] or
            digest(descriptors) != read(CAL_FEATURES/"feature_receipt.json")["features"]):
        raise ValueError("Historical calibration inputs changed")
    out.mkdir(parents=True,exist_ok=False)
    files = (model/"selection.json",model/"projection.npy",model/"metrics.json",GALLERY,work,descriptors,prior,Path(__file__))
    write_new(out/"protocol.json",{"scope":"Additional replication following historical development. Use the incumbent "
        "and trained distance frozen on 418 training meals without refitting. Score every frozen automatic candidate on "
        "the historical 69 different-participant calibration meals; report inclusive and matched quantities. No final-role "
        "cohort is used. NumPy independently implements the per-person choice, projection, kernel and weighted median arithmetic. Preserve the frozen torch sort order among ties and report sensitivity to stable sorting.",
        "inputs":{os.path.relpath(p.resolve(),ROOT):digest(p) for p in files}})
    train,dev,codes,_,x,_=prepare()
    cal = read(work)
    for field in ("photo","group","meal","component","image_sha256"):
        if {r[field] for r in train+dev} & {r[field] for r in cal}:
            raise ValueError(f"Calibration overlap in {field}")
    with np.load(descriptors,allow_pickle=False) as cache:
        if list(cache["photos"]) != [r["photo"] for r in cal]:
            raise ValueError("Calibration IDs differ")
        features = cache["whole"].astype(np.float32)
    with np.load(GALLERY,allow_pickle=False) as cache:
        library = cache["vec"].astype(np.float32),cache["grams"],cache["people"]
    proj = np.load(model/"projection.npy",allow_pickle=False).astype(np.float64)
    joint = {}
    tie_differences = defaultdict(list)
    for role,rows,vec,frozen in (("development",dev,x[len(train):],SET/"development/predictions.json"),
                                  ("calibration",cal,features,prior)):
        preds = read(frozen)
        if [r["photo"] for r in preds] != [r["photo"] for r in rows]:
            raise ValueError("Unexpected meal order")
        forecasts = []
        for i,row in enumerate(preds):
            arms = {m:[] for m in METHODS}
            if digest(ROOT/rows[i]["path"]) != rows[i]["image_sha256"]:
                raise ValueError("Source photo changed")
            for p in row["suggestions"]["set_prediction"]:
                mass,sensitivity = numpy_estimates(vec[i],codes.index(p["food_id"]),library,proj)
                tie_differences[role].append(sensitivity["learned_kernel"])
                if mass[BASE] != p["estimated_g"]:
                    raise ValueError("Independent median did not reproduce the incumbent")
                for k in METHODS:
                    arms[k].append(p | {"estimated_g":mass[k]})
            forecasts.append(row | {"suggestions":arms})
        joint[role] = forecasts
    torch_rows = read(model/"predictions.json")
    gaps = [abs(p["estimated_g"] - q["estimated_g"]) for r,s in zip(joint["development"],torch_rows,strict=True)
            for arm in METHODS for p,q in zip(r["suggestions"][arm],s["suggestions"][arm],strict=True)]
    if max(gaps) > .005:
        raise ValueError(f"Torch/NumPy point predictions differ by {max(gaps)} grams")
    write_new(out/"numpy_agreement.json",{"development_dish_proposals":sum(len(r["suggestions"][BASE]) for r in torch_rows),
                                          "max_abs_difference_g":max(gaps),"all_arms":METHODS,
                                          "order_shared_with_model":"Torch index sort for tied, rounded source portions only",
                                          "effect_of_stable_order_on_learned_estimates_g":{role:{"mean":float(np.mean(d)),
                                          "max":max(d),"proposals_above_one_gram":int(np.sum(np.array(d)>1.))}
                                          for role,d in tie_differences.items()}})
    write_new(out/"predictions.json",joint["calibration"])
    write_new(out/"prediction_receipt.json",{"sha256":digest(out/"predictions.json"),"protocol":digest(out/"protocol.json")})


def score(out,model):
    protocol = read(out/"protocol.json")
    if (digest(out/"protocol.json") != read(out/"prediction_receipt.json")["protocol"] or
            any(digest(ROOT/p)!=h for p,h in protocol["inputs"].items())):
        raise ValueError("Registered model or inputs changed")
    score_calibration(out)
    direct = {}
    for role,folder in (("development",model),("calibration",out)):
        rows = read(folder/"predictions.json")
        # The helper reads original workbook measurement cells exclusively for requested photographs.
        weights,densities = ground_truth(rows)
        summary = read(folder/"metrics.json")["metrics"]
        by_person = defaultdict(list)
        for row in rows:
            actual = weights[row["photo"]]
            pieces = {}
            for mode,items in row["suggestions"].items():
                est = {p["food_id"]:p["estimated_g"] for p in items}
                common = actual.keys() & est.keys()
                delta = {c:est.get(c,0)-actual.get(c,0) for c in actual.keys() | est.keys()}
                pieces[mode] = [len(actual),len(common),len(est)-len(common),len(actual)-len(common),
                                sum(abs(delta[c]) for c in common),sum(abs(v) for v in delta.values()),
                                abs(sum(densities[c]*v for c,v in delta.items())),len(items)]
            by_person[row["person"]].append(pieces)
        ids = sorted(by_person)
        per_arm = {mode:np.stack([np.sum([r[mode] for r in by_person[p]],axis=0) for p in ids]) for mode in METHODS}
        results = {}
        for mode,t in per_arm.items():
            total = t.sum(0)
            point = [total[4]/total[1],total[5]/total[0],total[6]/len(rows)]
            recorded = [summary[mode][k] for k in ("matched_mae_g","all_dish_error_g_per_true_portion","meal_total_mae_kcal")]
            if not np.allclose(point,recorded,rtol=1.e-9):
                raise ValueError("Official workbook grams and reported metrics disagree")
            results[mode]=dict(zip(("matched_mae_g","inclusive_g_per_portion","kcal_mae_per_meal"),point,strict=True))
        if summary[BASE] != read(SET/role/"metrics.json")["metrics"]["set_prediction"]:
            raise ValueError("Original detector metrics differ")
        sample=np.random.default_rng(20261126).integers(0,len(ids),(4000,len(ids)))
        draws={m: t[sample].sum(1) for m,t in per_arm.items()}
        matched_delta=draws["learned_kernel"][:,4]/draws["learned_kernel"][:,1]-draws[BASE][:,4]/draws[BASE][:,1]
        counts=per_arm[BASE].sum(0)
        direct[role]={"source_meals":len(rows),"people":len(ids),"actual":int(counts[0]),"correct":int(counts[1]),
                      "spurious":int(counts[2]),"missed":int(counts[3]),"methods":results,
                      "learned_minus_nine_matched_ci95":np.quantile(matched_delta,[.025,.975]).tolist()}
    # Independently bind the other known-name 50-item comparison to the same official measurement cells.
    small = read(model/"known_food_r1/scored.json")
    by_id = {r["name"]:r["id"] for r in read(MENU)}
    dev = read(model/"predictions.json")
    raw,_ = ground_truth([r for r in dev if r["photo"] in {s["photo"] for s in small}])
    if any(raw[r["photo"]][by_id[r["target_name"]]]!=r["actual_g"] for r in small):
        raise ValueError("Named comparison answered a different source portion")
    direct["food_r1_known_names"]={"source_meals":len(raw),"original_weighed_rows_matched":len(small),
        "official_output_hash":digest(OFFICIAL/"predictions.jsonl")}
    write_new(out/"source_verification.json",direct)
    print(direct)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("predict","score"))
    cli.add_argument("--model",type=Path,default=OUTPUT)
    cli.add_argument("--output",type=Path,default=OUTPUT/"calibration")
    args=cli.parse_args()
    {"predict":predict,"score":score}[args.step](args.output,args.model)
