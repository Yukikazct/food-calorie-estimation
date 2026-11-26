"""Recheck a frozen augmented name recognizer on the same historical calibration worklist."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_dfood_region_bags_calibration import OUT as CAL, describe
from infer_dfood_region_bags import OUT as PRIOR
from prepare_dfood_single_dish_views import allowed_table_rows, digest, read, write_new, MENU
from score_dfood_photo_menus import summarize, compare
from study_dfood_region_bags import RegionBags
from study_dfood_singleton_supervision import OUT as FIT

OUT = ROOT/"runs/dfood_augmented_menu_calibration_v1"


def cached_views():
    plan=read(CAL/"worklist.json")
    if digest(CAL/"worklist.json")!=read(CAL/"freeze.json")["worklist_sha256"]:
        raise ValueError("Calibration cohort changed")
    result = OUT/"features.npz"
    if not result.exists():
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        whole,local=describe(plan)
        maximum=max(len(vec) for vec in local.values())
        reg=np.zeros((len(plan),maximum,384),np.float16)
        mask=np.zeros(reg.shape[:2],bool)
        full=np.zeros((len(plan),384),np.float16)
        for i,r in enumerate(plan):
            p=r["photo"]
            if r["plate_bbox"] is not None:
                full[i]=whole[p]; reg[i,:len(local[p])]=local[p]; mask[i,:len(local[p])]=True
        with result.open("xb") as fp:
            np.savez_compressed(fp,photos=np.asarray([r["photo"] for r in plan]),whole=full,regions=reg,mask=mask)
        write_new(OUT/"feature_receipt.json",{"features":digest(result),"worklist":digest(CAL/"worklist.json")})
    receipt=read(OUT/"feature_receipt.json")
    if receipt["features"]!=digest(result) or receipt["worklist"]!=digest(CAL/"worklist.json"):
        raise ValueError("Frozen calibration descriptors changed")
    with np.load(result,allow_pickle=False) as d:
        if list(d["photos"])!=[r["photo"] for r in plan]:
            raise ValueError("Feature order differs")
        return plan,torch.tensor(d["regions"],dtype=torch.float32),torch.from_numpy(d["mask"]),torch.tensor(d["whole"],dtype=torch.float32)


def masses_for(whole):
    with np.load(PRIOR/"references.npz", allow_pickle=False) as d:
        codes,grams,people=d["codes"],d["grams"],d["people"]
        rank=np.argsort(-(whole.numpy() @ d["vec"].astype(np.float32).T),axis=1,kind="stable")
    out=np.zeros((len(rank),len(codes)),np.float32)
    for i,rr in enumerate(rank):
        for j in range(len(codes)):
            matched=rr[grams[rr,j]>0]
            _, first=np.unique(people[matched],return_index=True)
            out[i,j]=np.median(grams[matched[np.sort(first)[:9]],j])
    return codes,out


def proposals(codes, weights, scores, threshold):
    return [{"food_id":int(codes[j]),"estimated_g":float(weights[j]),"score":float(scores[j])}
            for j in np.argsort(-scores,kind="stable") if scores[j]>=threshold]


def predict():
    OUT.mkdir(exist_ok=False)
    deps=(Path(__file__),CAL/"freeze.json",CAL/"prediction_lock.json",FIT/"selection.json",FIT/"prediction_receipt.json",
          FIT/"selected.safetensors",PRIOR/"head.safetensors",PRIOR/"references.npz")
    write_new(OUT/"protocol.json",{"inputs":{str(p.relative_to(ROOT)):digest(p) for p in deps},
        "scope":"Use the previously selected augmented head and its fixed threshold on all 69 historical calibration meals. "
        "The cohort, frozen plate locator and image feature recipe are shared with the previous WSDDN model. The possible comparison "
        "with its previously recorded result must match before the augmented arm is scored. Persist predictions before loading weighed targets."})
    spec=read(FIT/"prediction_receipt.json")
    if spec["selection"]!=digest(FIT/"selection.json") or spec["model_sha256"]!=digest(FIT/"selected.safetensors"):
        raise ValueError("Augmented recognizer changed after training selection")
    selected=read(FIT/"selection.json")["selected"]
    plan,reg,mask,whole=cached_views()
    codes,estimated=masses_for(whole)
    outputs={}
    for arm,path,t in (("incumbent", PRIOR/"head.safetensors",.55), ("single_views",FIT/"selected.safetensors",selected[-1])):
        model=RegionBags(len(codes))
        model.load_state_dict(load_file(str(path)))
        with torch.inference_mode():
            sc=model.eval()(reg,mask,whole).sigmoid().numpy()
        outputs[arm]=[proposals(codes,estimated[i],sc[i],t) if p["plate_bbox"] is not None else [] for i,p in enumerate(plan)]
    old={r["photo"]:r["suggestions"]["region_bags"] for r in read(CAL/"predictions.json")}
    rows=[]
    for i,r in enumerate(plan):
        pred=outputs["incumbent"][i]
        if [(x["food_id"],x["estimated_g"]) for x in pred]!=[(x["food_id"],x["estimated_g"]) for x in old[r["photo"]]]:
            raise ValueError("Previous held-participant output differs")
        rows.append({"photo":r["photo"],"person":r["group"],"meal":r["meal"],"suggestions":{k:v[i] for k,v in outputs.items()}})
    write_new(OUT/"predictions.json",rows)
    write_new(OUT/"prediction_receipt.json",{"sha256":digest(OUT/"predictions.json"),"selected":selected,"photos":len(rows)})


def score(directory):
    if digest(directory/"predictions.json") != read(directory/"prediction_receipt.json")["sha256"]:
        raise ValueError("Predictions were not sealed")
    guesses=read(directory/"predictions.json")
    weights={r["id"]:r for r in allowed_table_rows({q["photo"] for q in guesses})}
    density={r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    errors=defaultdict(list)
    for r in guesses:
        source=weights[r["photo"]]
        if source["patient_group"]!=r["person"]:
            raise ValueError("Weight belongs to a different person")
        truth={v["food_id"]:v["grams"] for v in source["portions"]}
        for arm,items in r["suggestions"].items():
            pred={x["food_id"]:x["estimated_g"] for x in items}
            if len(pred)!=len(items) or len(truth)!=len(source["portions"]):
                raise ValueError("Ambiguous dish")
            common=truth.keys()&pred.keys()
            diff={c:pred.get(c,0)-truth.get(c,0) for c in truth.keys()|pred.keys()}
            errors[arm].append({"photo":r["photo"],"person":r["person"],"portions":len(truth),"proposals":len(pred),
                "matched":len(common),"exact":pred.keys()==truth.keys(),"matched_error_g":sum(abs(diff[c]) for c in common),
                "all_grams":sum(abs(v) for v in diff.values()),"all_kcal":sum(abs(v)*density[c] for c,v in diff.items()),
                "meal_error_g":abs(sum(diff.values())),"meal_error_kcal":abs(sum(v*density[c] for c,v in diff.items()))})
    baseline=next(iter(errors))
    write_new(directory/"meal_errors.json",errors)
    write_new(directory/"metrics.json",{"metrics":{k:summarize(v) for k,v in errors.items()},
        "paired_people_bootstrap_95":{k:compare(errors[baseline],v) for k,v in errors.items() if k!=baseline},
        "prediction_sha256":digest(directory/"predictions.json")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("phase",choices=("predict","score"))
    if cli.parse_args().phase=="predict": predict()
    else: score(OUT)
