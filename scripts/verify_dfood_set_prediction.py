"""Replay frozen set forecasts on original photo files, then check names, grams and energy."""

from pathlib import Path
import argparse
import json
import sys

import cv2
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_dfood_region_bags_calibration import OUT as CAL
from infer_dfood_set_prediction import PlateFeatures, run
from prepare_named_rgb_mass import digest, read, write_new
from replay_dfood_photo_to_meal import OUT as PHOTO
from study_dfood_set_prediction import OUTPUT


def replay(out):
    model=read(out/"model.json")
    checks=read(out/"both_locked.json")
    if any(digest(out/role/"predictions.json")!=value for role,value in checks.items()):
        raise ValueError("Prediction lock changed before RGB replay")
    planned={role:read(p) for role,p in (("development",PHOTO/"images_only.json"),("calibration",CAL/"worklist.json"))}
    folder=out/"rgb"
    folder.mkdir(exist_ok=True)
    spec={"input":"Each official PNG decoded individually, plate found afresh, 384-square input. No masks, labels or reference grams supplied.",
          "study":digest(out/"protocol.json"),"model":model["head_sha256"],"inputs":{role:[r["image_sha256"] for r in rows] for role,rows in planned.items()},
          "code":{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),Path(__file__).with_name("infer_dfood_set_prediction.py"))}}
    if (folder/"protocol.json").exists():
        if read(folder/"protocol.json")!=spec:
            raise ValueError("RGB verification protocol changed")
    else:
        write_new(folder/"protocol.json",spec)
    locked=[(role,r) for role,rows in planned.items() for r in rows]
    results=folder/"responses.jsonl"
    saved=[json.loads(s) for s in results.read_text().splitlines()] if results.exists() else []
    if [(role,r["photo"],r["image_sha256"]) for role,r in locked[:len(saved)]]!=[(r["role"],r["photo"],r["input_sha256"]) for r in saved]:
        raise ValueError("Verification journal order differs")
    features=PlateFeatures()
    with results.open("a") as dest:
        for n,(role,row) in enumerate(locked[len(saved):],start=len(saved)+1):
            pred=run(ROOT/row["path"],out,features)
            if pred["input_sha256"]!=row["image_sha256"]:
                raise ValueError("Original photo SHA-256 changed")
            value=pred|{"role":role,"photo":row["photo"]}
            dest.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")
            dest.flush()
            if n==1 or n%10==0 or n==len(locked):
                print("raw images",n,"/",len(locked),flush=True)
    receipt={"responses_sha256":digest(results),"protocol_sha256":digest(folder/"protocol.json"),"photos":len(locked)}
    write_new(folder/"prediction_lock.json",receipt)
    saved=[json.loads(s) for s in results.read_text().splitlines()]
    menus={role:{r["photo"]:r["suggestions"]["set_prediction"] for r in read(out/role/"predictions.json")} for role in planned}
    metrics={}
    for role in planned:
        subset=[r for r in saved if r["role"]==role]
        differences=[]
        for r in subset:
            cand=[(c["food_id"],c["estimated_g"]) for c in r["candidates"]]
            expected=[(c["food_id"],c["estimated_g"]) for c in menus[role][r["photo"]]]
            if cand!=expected:
                differences.append({"photo":r["photo"],"rgb":cand,"study":expected})
            if any(abs(c["estimated_g"]*c["kcal_per_100g"]/100-c["estimated_kcal_preview"])>1.e-6 or not c["requires_confirmation"] for c in r["candidates"]):
                raise ValueError("Incorrect nutrition preview")
        metrics[role]={"photos":len(subset),"items":sum(len(r["candidates"]) for r in subset),"exact_ordered_name_grams":len(subset)-len(differences),"differences":differences}
    write_new(folder/"verification.json",metrics|receipt)
    print({role:(m["photos"],m["exact_ordered_name_grams"]) for role,m in metrics.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    replay(p.parse_args().output)
