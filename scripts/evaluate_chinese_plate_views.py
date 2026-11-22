"""Test two independently photographed views of the same recorded food amounts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_chinese_portion_menu import q80
from prepare_chinese_plate_meals import OUT as MEALS
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import digest_file, write_json
from study_chinese_plate_depth import EXPERIMENT, corrected, load
from train_chinese_portion_menu import STUDY, error_stats, read

OUT = STUDY.parent / "two_views"


def protocol():
    return {"meal_groups":digest_file(MEALS/"meals.json"), "source":digest_file(DATASET/"photos.json"),
            "code":digest_file(Path(__file__)), "depth_plan":digest_file(EXPERIMENT/"protocol.json"),
            "pair":"Exactly two source photos from the same recorded participant/date/meal with identical full food-ID/gram signature. Distinct original bytes, dHash distance >5. Both views must localize a plate. One pair contributes one target; angle metadata was not released.",
            "candidate":"Arithmetic mean of the development-chosen model's two predictions. No true classes enter total inference. Individual named weights require the same actual dish name, confirmed by the user.",
            "gates":"At least 30 distinct plate pairs and 5 participants. For each scope, improve MAE over both source-order single views by >=5% and beat both on participant-balanced MAE, on development and held-out. Require the corresponding single-view release gate. Empirical 80% radius from separate calibration participants."}


def measures(role):
    parts = read(STUDY/"splits.json")[role]
    meals = read(MEALS/"meals.json")
    rows = {r["id"]:r for r in read(DATASET/"photos.json")}
    sample = load(role)
    data, _, stats, _, _ = sample
    values = corrected(sample,read(EXPERIMENT/"corrections.json"))
    indices = {key:i for i,key in enumerate(data["id"])}
    grouped = defaultdict(list)
    for key in parts:
        if meals[key]:
            signature = tuple((p["food_id"],p["grams"]) for p in rows[key]["portions"])
            grouped[(meals[key],signature)].append(key)
    lock = read(EXPERIMENT/"locked.json")
    selected = lock["selected_dishes"] if lock["tasks"]["portion_scope"]=="selected" else stats["supported"]
    observations = {"total":[], "portion":[]}
    counts = {"exactly_two_source_photos":0,"near_duplicate":0,"not_located":0,"accepted_pairs":0}
    for (meal,signature),photos in sorted(grouped.items()):
        if len(photos)!=2:
            continue
        counts["exactly_two_source_photos"]+=1
        a,b = sorted(photos)
        if a not in indices or b not in indices:
            counts["not_located"]+=1
            continue
        with np.load(STUDY.parent/"features"/(a+".npz")) as fa, np.load(STUDY.parent/"features"/(b+".npz")) as fb:
            if str(fa["source_sha"])==str(fb["source_sha"]) or (int(str(fa["dhash"]),16)^int(str(fb["dhash"]),16)).bit_count()<=5:
                counts["near_duplicate"]+=1
                continue
        i,j=indices[a],indices[b]
        counts["accepted_pairs"]+=1
        def append(task, code, weight, first, second):
            observations[task].append({"group":rows[a]["patient_group"],"meal":meal,"first":a,"second":b,
                "code":code,"actual":weight,"view1":float(first),"view2":float(second),"paired":(float(first)+float(second))/2})
        append("total",None,rows[a]["grams"],values[0][i],values[0][j])
        for code,weight in signature:
            col=data["codes"].index(code)
            if selected[col]:
                append("portion",code,weight,values[1][i,col],values[1][j,col])
    return observations,counts


def score(observations,counts):
    out={}
    for task,entries in observations.items():
        actual=np.array([r["actual"] for r in entries])
        groups=np.array([r["group"] for r in entries])
        out[task]={key:error_stats(actual,np.array([r[key] for r in entries]),groups) for key in ("view1","view2","paired")}
        out[task]["groups"]=len(set(groups))
        pairs=len({(r["first"],r["second"]) for r in entries})
        out[task]["pairs"]=pairs
        result=out[task]
        result["gate"]=bool(pairs>=30 and result["groups"]>=5 and
            all(result["paired"]["mae"]<=.95*result[k]["mae"] and result["paired"]["patient_mae"]<result[k]["patient_mae"] for k in ("view1","view2")))
    return {"counts":counts,"tasks":out}


def calibrate():
    dev,counts=measures("development")
    result=score(dev,counts)
    primary=read(EXPERIMENT/"locked.json")
    selected={t:bool(primary["tasks"][t] and metric["gate"]) for t,metric in result["tasks"].items()}
    cal,_=measures("calibration")
    radius={}
    for task in ("total","portion"):
        values=cal[task]
        if len(values)<20 or len({r["group"] for r in values})<3:
            selected[task]=False
        else:
            radius[task]=q80([abs(r["paired"]-r["actual"]) for r in values])
    write_json(OUT/"development.json",result)
    write_json(OUT/"locked.json",{"tasks":selected,"radius":radius,"primary_sha256":digest_file(EXPERIMENT/"locked.json"),
                                "protocol_sha256":digest_file(OUT/"protocol.json")})
    print(json.dumps(selected))


def evaluate():
    lock=read(OUT/"locked.json")
    if digest_file(EXPERIMENT/"locked.json")!=lock["primary_sha256"] or digest_file(OUT/"protocol.json")!=lock["protocol_sha256"]:
        raise ValueError("Two-view protocol changed")
    primary=read(EXPERIMENT/"decision.json")["passed"]
    held,counts=measures("held_out")
    result=score(held,counts)
    for task,rows in held.items():
        radius=lock["radius"].get(task)
        metric=result["tasks"][task]
        metric["radius"]=radius
        metric["coverage"]=float(np.mean([abs(r["paired"]-r["actual"])<=radius for r in rows])) if rows and radius is not None else None
        metric["release"]=bool(lock["tasks"][task] and primary[task] and metric["gate"])
    write_json(OUT/"held_out_predictions.json",held)
    write_json(OUT/"held_out.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","calibrate","evaluate"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if args.stage=="plan":
        write_json(OUT/"protocol.json",protocol())
    else:
        if read(OUT/"protocol.json")!=protocol():
            raise ValueError("Two-view inputs changed")
        (calibrate if args.stage=="calibrate" else evaluate)()
