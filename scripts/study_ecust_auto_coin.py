"""Estimate a named portion from one photograph using an automatically located 25 mm reference coin."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.detection import FoodDetector, intersection_over_union
from prepare_named_rgb_mass import digest,read,write_new
from prepare_food_r1_referred_ingredients import make_prompt

OUT=Path(os.environ.get("FOODCAL_ECUST_COIN_OUTPUT", ROOT/"runs/ecust_single_coin_named_v1")).resolve()
LEGACY_PROTOCOL_SHA="58e06dc871b5c3071cbe796814da226733f8fc1d2009edc5b0e68aed992ec648"
MANIFEST=ROOT/"data/processed/ecustfd_portion_mass_v1/manifest.csv"
DETECTOR=ROOT/"models/grounding-dino-tiny"
FOOD={"qiwi":"kiwi fruit","fired_dough_twist":"fried dough twist","sachima":"sachima pastry",
      "mooncake":"mooncake","bun":"steamed bun","litchi":"lychee","grape":"grapes"}
POWERS=(.5,1.,1.5)


def freeze():
    with MANIFEST.open(newline="") as stream:
        all_rows=list(csv.DictReader(stream))
    number=Counter(r["image_sha256"] for r in all_rows)
    by_scale=defaultdict(list)
    for row in all_rows:
        by_scale[(row["source_sheet"],row["source_excel_row"])].append(row)
    work, keys = [], {}
    for key,rows in sorted(by_scale.items()):
        if len({(r["split"],r["physical_group_id"],r["class_name"]) for r in rows})!=1:
            raise ValueError("Original scale row spans incompatible physical identities")
        # Prefer a multi-food photograph if the same scale entry has one; otherwise take a fixed hash.
        row=min(rows,key=lambda r:(-number[r["image_sha256"]],sha256(("ecust-single-reference-v1/"+r["instance_id"]).encode()).hexdigest()))
        name=FOOD.get(row["class_name"],row["class_name"])
        identifier="ecust-"+sha256(("/".join(key)).encode()).hexdigest()[:14]
        p=make_prompt(identifier,row["image_file"],row["physical_group_id"],row["image_path"],row["image_sha256"],name)
        p["prompt"]="A 25 mm diameter coin is present as a size reference.\n"+p["prompt"]
        p.update(role=row["split"],target_class=row["class_name"],mixed=number[row["image_sha256"]]>1)
        work.append(p)
        keys[identifier]=row["instance_id"]
    work.sort(key=lambda r:(r["role"],r["query_id"]))
    people={role:{r["group"] for r in work if r["role"]==role} for role in ("train","val","test")}
    if any(people[a]&people[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("Physical groups cross the comparison roles")
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"queries.json",work)
    write_new(OUT/"scale_row_ids.json",keys)
    write_new(OUT/"protocol.json",{
        "purpose":"A top RGB and one supplied target food name are given to both systems. Both are explicitly told that a 25mm diameter reference coin is in view. Neither gets an annotated food/coin region, manual point, side view, group, ground-truth total, rank or known food size. This is a reference-assisted known-name estimation task rather than automatic multi-food recognition. Raw scale IDs or photo filenames are not included in either prompt.",
        "population":"Each original measurement row in the already verified ECUSTFD manifest supplies exactly one image. Prefer a two-food image where available, then fixed hash. Preserve all official-project physical-group partitions. The original project has already used these historical groups for other tasks. Source measurements may recur for the same object across photos; use one per original sheet and row.",
        "model":"Frozen GroundingDINO Tiny original weight and existing project CPU adapter .30 confidence, higher confidence target/coin if multiple, exclude overlapping boxes (IoU>.1) for scale. Compare class-only median, apparent food box area fraction without coin, and food area in square cm using 2.5cm times inverse detected coin major axis. Class median adjusted by (observed area / training class area)^exponent, powers .5/1/1.5 selected solely by leave-one-physical-training-group-out mean grams error, equal groups. Fit scale per class from other groups. If geometry missing or less than two training groups with that class's geometry, use same-name median. If the name has no training example, use global training median. No final-role metric may change these rules.",
        "evaluation":"First infer & lock train/val proposals, choose settings on train groups. After locking selection, report val and run the frozen model once on test. For comparison run official Food-R1 BF16 with the confirmed reference diameter and same name on every val/test target. No parameters chosen from val/test. Check both the all-query MAE including fallback and box/scale localization; additionally report mixed-food cases, per-role physical-group paired bootstrap CIs and common parseable public queries. Source food weights only; no nutritional density borrowed for foods of uncertain preparation.",
        "sources":["https://github.com/Liang-yc/ECUSTFD-resized-/blob/59603e70c99807af46df9af3c2c507995fdd0029/README.md","https://github.com/Liang-yc/CalorieEstimation/tree/0b56fe6fa44f36ce4a1c428e249f6e9cfb51fdc2","https://huggingface.co/zy12123/Food-R1","https://huggingface.co/IDEA-Research/grounding-dino-tiny"],
        "inputs_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (MANIFEST,DETECTOR/"model.safetensors",Path(__file__),ROOT/"foodcal/detection.py",OUT/"queries.json",OUT/"scale_row_ids.json")},
        "groups": {k:len(v) for k,v in people.items()}, "queries":dict(Counter(r["role"] for r in work))})


def check():
    receipt = read(OUT/"protocol.json")
    for recorded_path, expected in receipt["inputs_sha256"].items():
        actual=digest(ROOT/recorded_path)
        if actual==expected:
            continue
        if recorded_path!="scripts/study_ecust_auto_coin.py" or digest(OUT/"protocol.json")!=LEGACY_PROTOCOL_SHA:
            raise ValueError("Single-coin experiment changed: "+recorded_path)
        # The original generator remains byte-for-byte archived. Only this exact citation correction may replay its records.
        erratum=read(OUT/"source_erratum.json")
        if (erratum["historical_generator_sha256"]!=expected or erratum["corrected_generator_sha256"]!=actual
                or digest(OUT/"source_archive/study_ecust_auto_coin.py")!=expected):
            raise ValueError("Frozen ECUST citation-correction identity mismatch")
    return read(OUT/"queries.json")


def extract(rows, directory):
    torch.set_num_threads(2)
    engine=FoodDetector(str(DETECTOR),"cpu")
    path=OUT/(directory+"_geometry.jsonl")
    prior=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [x["query_id"] for x in prior]!=[r["query_id"] for r in rows[:len(prior)]]:
        raise ValueError("Changed geometry journal")
    with path.open("a") as stream:
        for i,row in enumerate(rows[len(prior):],len(prior)+1):
            source=ROOT/row["path"]
            if digest(source)!=row["image_sha256"]:
                raise ValueError("Source RGB changed")
            with Image.open(source) as raw:
                photo=raw.convert("RGB")
            regions=engine.detect_with_summary(photo,prompts={"target":row["target_name"],"reference":"coin"})["regions"]
            best={}
            for key in ("target","reference"):
                choices=[r for r in regions if r.get("detected_class")==key]
                best[key]=max(choices,key=lambda r:r["detection_score"],default=None)
            area=scaled=None
            if best["target"]:
                b=best["target"]["bbox"]
                area=(b[2]-b[0])*(b[3]-b[1])
                if best["reference"] and intersection_over_union(b,best["reference"]["bbox"])<=.1:
                    c=best["reference"]["bbox"]
                    coin=max((c[2]-c[0])*photo.width,(c[3]-c[1])*photo.height)
                    scaled=area*photo.width*photo.height*(2.5/coin)**2
            value={"query_id":row["query_id"],"photo":row["photo"],"image_sha256":row["image_sha256"],
                   "area_fraction":area,"coin_cm2":scaled,"detections":best,"size":photo.size}
            stream.write(json.dumps(value,allow_nan=False)+"\n")
            stream.flush()
            if i%20==0 or i==len(rows):
                print(directory,i,"/",len(rows),flush=True)
    write_new(OUT/(directory+"_geometry_lock.json"),{"sha256":digest(path),"queries":len(rows)})


def weighed(ids):
    needed=read(OUT/"scale_row_ids.json")
    lookup={needed[q]:q for q in ids}
    with MANIFEST.open(newline="") as stream:
        grams={lookup[r["instance_id"]]:float(r["measured_grams"]) for r in csv.DictReader(stream) if r["instance_id"] in lookup}
    if set(grams)!=set(ids):
        raise ValueError("Missing measured target")
    return grams


def joined(rows,directory):
    path=OUT/(directory+"_geometry.jsonl")
    if digest(path)!=read(OUT/(directory+"_geometry_lock.json"))["sha256"]:
        raise ValueError("Local detections changed")
    geometry={r["query_id"]:r for line in path.read_text().splitlines() if (r:=json.loads(line))}
    return [r|geometry[r["query_id"]] for r in rows]


def group_center(rows,field):
    by=defaultdict(list)
    for r in rows:
        by[r["group"]].append(r[field])
    return float(np.median([np.median(v) for v in by.values()]))


def estimate(section, training, row, power):
    like=[r for r in training if r["target_class"]==row["target_class"]]
    typical=group_center(like or training,"grams")
    if section=="name_only" or row[section] is None:
        return typical,"name_only"
    usable=[r|{"scale":r["grams"]/(r[section]**power)} for r in like if r[section] is not None]
    if len({r["group"] for r in usable})<2:
        return typical,"name_only"
    return group_center(usable,"scale")*(row[section]**power),section


def train(rows):
    full=joined([r for r in rows if r["role"] in ("train","val")],"development")
    part=[r for r in full if r["role"]=="train"]
    labels=weighed([r["query_id"] for r in part])
    train_rows=[r|{"grams":labels[r["query_id"]]} for r in part]
    records={}
    for method in ("name_only","area_fraction","coin_cm2"):
        grid=(0.,) if method=="name_only" else POWERS
        scores={}
        for power in grid:
            groups=defaultdict(list)
            for row in train_rows:
                fit=[r for r in train_rows if r["group"]!=row["group"]]
                value,_=estimate(method,fit,row,power)
                groups[row["group"]].append(abs(value-row["grams"]))
            scores[power]=float(np.mean([np.mean(z) for z in groups.values()]))
        exponent=min(scores,key=lambda k:(scores[k],k))
        records[method]={"power":exponent,"oof":scores,"selected_mae":scores[exponent]}
    best=min(records,key=lambda k:records[k]["selected_mae"])
    write_new(OUT/"train_references.json",train_rows)
    write_new(OUT/"selection.json",{"best":best,"methods":records,"references":digest(OUT/"train_references.json"),
              "selected_on":"leave one training physical group out"})
    print("Training-only selection",best,records,flush=True)


def predict(rows):
    selection=read(OUT/"selection.json")
    training=read(OUT/"train_references.json")
    if digest(OUT/"train_references.json")!=selection["references"]:
        raise ValueError("Changed training references")
    val_test=joined([r for r in rows if r["role"]=="val"],"development")+joined([r for r in rows if r["role"]=="test"],"test")
    values=[]
    for row in val_test:
        methods={m:estimate(m,training,row,cfg["power"]) for m,cfg in selection["methods"].items()}
        values.append({k:row[k] for k in ("query_id","photo","role","group","target_class","image_sha256","mixed")}|{"methods":methods})
    write_new(OUT/"predictions.json",values)
    write_new(OUT/"prediction_lock.json",{"sha256":digest(OUT/"predictions.json"),"selection":digest(OUT/"selection.json")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","dev-geometry","select","test-geometry","predict"))
    cmd=parser.parse_args().phase
    if cmd=="freeze": freeze()
    else:
        rows=check()
        if cmd=="dev-geometry": extract([r for r in rows if r["role"]!="test"],"development")
        elif cmd=="select": train(rows)
        elif cmd=="test-geometry":
            read(OUT/"selection.json")
            extract([r for r in rows if r["role"]=="test"],"test")
        else: predict(rows)
