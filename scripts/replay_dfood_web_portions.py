"""Replay the served portion preview from original photographs and score every weighed dish."""
import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_named_rgb_mass import digest,read,write_new
from replay_dfood_augmented_menu import score as score_calibration
from score_dfood_photo_menus import main as score_development
from evaluate_dfood_region_bags_calibration import OUT as CAL
from study_dfood_region_bags import OUT as DEV
from infer_dfood_region_bags import OUT as BUNDLE
from replay_dfood_photo_to_meal import OUT as PHOTOS

OUT=ROOT/"runs/dfood_live_web_all_v1"


def freeze():
    deps=[Path(__file__),ROOT/"scripts/infer_dfood_region_bags.py",ROOT/"foodcal/region_bag_preview.py",BUNDLE/"model.json",
          CAL/"freeze.json",DEV/"prediction_receipt.json",CAL/"worklist.json",PHOTOS/"images_only.json",CAL/"prediction_lock.json"]
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json",{"inputs":{str(p.relative_to(ROOT)):digest(p) for p in deps},
              "scope":"Replay exact input bytes from all 89 historical development and 69 historical calibration photos over the live HTTP route, "
                      "one at a time and without supplied menu. Lock the answers before comparing with earlier study records or decoding weighed targets. "
                      "This checks deployed behavior with the explicit square inference canvas. Retain abstentions and mismatches. "
                      "Do not open any final-test images or truth. Return only unconfirmed suggestions."})


def replay(port):
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["inputs"].items()):
        raise ValueError("The evaluation inputs changed after freeze")
    endpoint=f"http://127.0.0.1:{port}"
    opener=build_opener(ProxyHandler({}))
    with opener.open(endpoint+"/api/info",timeout=10) as stream:
        info=json.load(stream)
    if info.get("app")!="food-calorie" or not info.get("region_bag_preview",{}).get("ready"):
        raise ValueError("Local serving model unavailable")
    for role,source in (("development",PHOTOS/"images_only.json"),("calibration",CAL/"worklist.json")):
        cohort=read(source)
        folder=OUT/role
        folder.mkdir(exist_ok=True)
        path=folder/"responses.jsonl"
        previous=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if [q["image_sha256"] for q in previous]!=[r["image_sha256"] for r in cohort[:len(previous)]]:
            raise ValueError("Unequal HTTP journal order")
        with path.open("a",encoding="utf8") as fp:
            for i,row in enumerate(cohort[len(previous):],len(previous)+1):
                image=ROOT/row["path"]
                if digest(image)!=row["image_sha256"]:
                    raise ValueError("Source photograph changed")
                body=json.dumps({"image":base64.b64encode(image.read_bytes()).decode()}).encode()
                req=Request(endpoint+"/api/preview-plate-dishes",data=body,headers={"Content-Type":"application/json","X-Food-Token":info["token"]})
                t=time.monotonic()
                with opener.open(req,timeout=100) as answer:
                    result=json.load(answer)
                if result["confirmation_required"] is not True:
                    raise ValueError("Unconfirmed estimates became confirmed")
                fp.write(json.dumps({"photo":row["photo"],"person":row["group"],"meal":row["meal"],"image_sha256":row["image_sha256"],
                                    "seconds":time.monotonic()-t,"response":result},ensure_ascii=False,allow_nan=False)+"\n")
                fp.flush()
                if i%10==0 or i==len(cohort):
                    print(role,i,"/",len(cohort),flush=True)
        check={"sha256":digest(path),"photos":len(cohort)}
        lock=folder/"http_lock.json"
        if lock.exists():
            if read(lock)!=check:
                raise ValueError("Previous HTTP lock differs")
        else:
            write_new(lock,check)


def score():
    roles=(("development",DEV),("calibration",CAL))
    for role,_ in roles:
        folder=OUT/role
        if digest(folder/"responses.jsonl")!=read(folder/"http_lock.json")["sha256"]:
            raise ValueError("Complete and lock both cohorts before scoring")
    for role,ref in roles:
        folder=OUT/role
        earlier={r["photo"]:r["suggestions"]["region_bags"] for r in read(ref/"predictions.json")}
        result=[];changed=[]
        for line in (folder/"responses.jsonl").read_text().splitlines():
            row=json.loads(line)
            live=[{"food_id":int(r["class_name"].split("_")[1]),"estimated_g":r["estimated_g"]} for r in row["response"]["candidates"]]
            recorded=[{k:g[k] for k in ("food_id","estimated_g")} for g in earlier[row["photo"]]]
            if live!=recorded:
                changed.append({"photo":row["photo"],"live":live,"offline":recorded})
            result.append({k:row[k] for k in ("photo","person","meal")}|{"suggestions":{"offline":recorded,"deployed":live}})
        if len(result)!=len(earlier):
            raise ValueError("Previous research denominator differs")
        write_new(folder/"predictions.json",result)
        write_new(folder/"prediction_receipt.json",{"sha256":digest(folder/"predictions.json"),"different_photos":changed,
                  "same_ordered_name_and_mass_rows":len(result)-len(changed),"requested":len(result)})
        (score_development if role=="development" else score_calibration)(folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","replay","score"))
    parser.add_argument("--port",type=int,default=8798)
    args=parser.parse_args()
    if args.phase=="freeze": freeze()
    elif args.phase=="replay": replay(args.port)
    else: score()
