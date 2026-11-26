"""Prepare one official camera-A frame per unused Café 1 capture session for a view-shift check."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_nutrition5k_cafe2_named import (
    MANIFEST, MODEL, NAMES, OUT as CAFE2, PAST, RAW, SIDE, SPLITS, TABLES, TRAIN, digest, inputs, make_prompt,
    overlap, rank, read, source_parts, views, weighed_fingerprint, write
)
from prepare_nutrition5k_mass import PREFIX, download_object, list_objects

OUT=ROOT/"runs/nutrition5k_mixed_side_external_v1"
VIDEOS=ROOT/"data/raw/nutrition5k_mixed_side_v1"
FRAMES=ROOT/"data/processed/nutrition5k_mixed_side_v1"
CAMERA="camera_A.h264"


def sample():
    records,foods,objects,groups=inputs()
    official={part:set((SPLITS/f"rgb_{part}_ids.txt").read_text().split()) for part in ("train","test")}
    train_ids={r["photo"] for r in read(TRAIN)}
    old_ids={r["photo"] for r in read(PAST)}
    side_ids={r["id"] for r in read(SIDE)["sample"]}
    old_side=defaultdict(set)
    for i in side_ids:
        old_side[groups[i]].add(weighed_fingerprint(source_parts(records[i][2],foods)))
    with MANIFEST.open(newline="") as f:
        seen_overhead={r["dish_id"] for r in csv.DictReader(f)}
    blocked={groups[i] for i in train_ids|old_ids}
    all_hist={groups[i] for i in seen_overhead|side_ids}
    positive=defaultdict(list)
    exclude=Counter()
    overhead=[]
    meta=[]
    patterns=set()
    for i in train_ids|old_ids|side_ids:
        try:
            parts=source_parts(records[i][2],foods)
        except ValueError:
            continue
        for k in range(3,len(parts)+1):
            patterns.add(weighed_fingerprint(parts[:k]))
    for i in sorted(official["test"]):
        g=groups[i]
        if g in blocked:
            continue
        if i in old_ids|train_ids|side_ids:
            exclude["previous_photo_or_increment_id"]+=1
            continue
        if PREFIX+f"imagery/realsense_overhead/{i}/rgb.png" in objects:
            overhead.append(i)
        parts=source_parts(records[i][2],foods)
        if len(parts)<3 or len({t[1] for t in parts})!=len(parts):
            exclude["positive_names_under_three_or_duplicated"]+=1
            continue
        total=float(records[i][2][2])
        if abs(sum(float(t[2]) for t in parts)-total)>max(1.,.02*total):
            exclude["inconsistent_dish_mass"]+=1
            continue
        keys=[weighed_fingerprint(parts[:k]) for k in range(1,len(parts)+1)]
        if any(k in old_side[g] for k in keys) or any(k in patterns for k in keys[2:]):
            exclude["shared_weighed_increment_with_historical_prediction"]+=1
            continue
        positive[g].append(i)
        meta.append({"photo":i,"group":g,"strict_historical_session":g not in all_hist})
    return meta,overhead,exclude


def plan():
    OUT.mkdir(exist_ok=True)
    items,overhead,excluded=sample()
    write(OUT/"candidates.json",items)
    write(OUT/"plan.json",{"source":"https://github.com/google-research-datasets/Nutrition5k","license":"CC BY 4.0",
          "condition":"Café1 official test camera A side RGB, only one decoded initial frame. Disjoint sessions from the trained "
                      "named local model and its original 90 targets. Report previously untouched strict sessions separately from "
                      "new mixed scans of sessions used for another historical singleton experiment. Exclude previously predicted scan "
                      "IDs, associated single-ingredient measured prefixes, and any >=3-ingredient measured vector/prefix shared with "
                      "the local training images and historic named queries. Do not refit any model or choose weight on these held data.",
          "selection":"Use all eligible sessions, consider photos in seeded hash order; choose the first published camera A that passes "
                      "the same pixel, full, central and foreground near-duplicate checks as Café2. No view choice using predictions, "
                      "truth quality or model coverage. Keep all three original names, and store corresponding masses only in a scoring key. "
                      "Unavailable source A or duplicate frames cause a recorded candidate exclusion. Transient download failures block sealing.",
          "candidate_sha256":digest(OUT/"candidates.json"),"eligible_ids":len(items),"eligible_sessions":len({r["group"] for r in items}),
          "eligible_new_sessions":len({r["group"] for r in items if r["strict_historical_session"]}),
          "exclusions":excluded,"overhead_ids_in_clean_sessions":overhead,"source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in
              [Path(__file__),Path(__file__).with_name("prepare_nutrition5k_cafe2_named.py"),TRAIN,PAST,MANIFEST,SIDE,*TABLES,NAMES,MODEL/"model.json"]}})


def make_frame(ident):
    prefix=PREFIX+f"imagery/side_angles/{ident}/"
    obj=next((it for it in list_objects(prefix) if it["name"]==prefix+CAMERA),None)
    if obj is None:
        return None
    path=download_object(obj,VIDEOS)
    cap=cv2.VideoCapture(str(path))
    try:
        ok,bgr=cap.read()
    finally:
        cap.release()
    if not ok or bgr is None or bgr.dtype!=np.uint8 or bgr.ndim!=3:
        raise ValueError("Could not decode first frame of verified video "+ident)
    rgb=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    dst=FRAMES/(ident+".png")
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        rgb.save(dst)
    else:
        with Image.open(dst) as stored:
            if stored.convert("RGB").tobytes()!=rgb.tobytes():
                raise ValueError("Extracted frame differs")
    return {"object":obj,"source_video_sha256":digest(path),"path":str(dst.relative_to(ROOT)),"image_sha256":digest(dst)}


def lock():
    protocol=read(OUT/"plan.json")
    if any(digest(ROOT/name)!=expected for name,expected in protocol['source_sha256'].items()):
        raise ValueError("Plan inputs changed")
    cmap=read(OUT/"candidates.json")
    if digest(OUT/"candidates.json")!=protocol["candidate_sha256"]:
        raise ValueError("Side cohort changed")
    records,foods,_,groups=inputs()
    with MANIFEST.open(newline="") as f:
        historic=[(r['dish_id'],ROOT/r['image_path'],r['sha256']) for r in csv.DictReader(f)]
    historic.extend((r['id'],ROOT/r['path'],r['image_sha256']) for r in read(SIDE)['sample'])
    with ThreadPoolExecutor(max_workers=4) as executor:
        allviews=dict(executor.map(lambda row:(row[0],views(row[1],row[2])),historic))
    candidates=defaultdict(list)
    for r in cmap:
        candidates[r["group"]].append(r)
    queues={g:sorted(v,key=lambda r:rank("camera-A-side/"+r["photo"])) for g,v in sorted(candidates.items(),key=lambda q:rank("group-"+q[0]))}
    accepted=[]
    reasons={}
    receipts={}
    sigs=set()
    live=dict(queues)
    while live:
        current=[(g, rows.pop(0)) for g,rows in live.items()]
        with ThreadPoolExecutor(max_workers=5) as executor:
            files=list(executor.map(lambda row:make_frame(row[1]['photo']),current))
        for (g,row),src in zip(current,files,strict=True):
            i=row['photo']
            if src is None:
                reasons[i]='official_camera_A_absent'
                continue
            receipts[i]=src
            bits=views(ROOT/src["path"],src["image_sha256"])
            hit=next(((p,mode) for p,v in allviews.items() if (mode:=overlap(bits,v))),None)
            if hit:
                reasons[i]='/'.join(hit)
                continue
            parts=source_parts(records[i][2],foods)
            prefixes={weighed_fingerprint(parts[:k]) for k in range(3,len(parts)+1)}
            if prefixes&sigs:
                reasons[i]='heldout_same_weighed_increment'
                continue
            reasons[i]='retained'
            accepted.append(row|{"path":src["path"],"image_sha256":src["image_sha256"]})
            sigs.update(prefixes)
            allviews[i]=bits
            del live[g]
        live={g:rows for g,rows in live.items() if rows}
        print("Retained",len(accepted),"side sessions;",len(live),"sessions with more source candidates",flush=True)
    write(OUT/"photos.json",accepted)
    write(OUT/"video_receipts.json",receipts)
    write(OUT/"access_screen.json",reasons)
    prompts=[]
    answers={}
    support=set(read(MODEL/"model.json")["names"])
    for row in accepted:
        i,g=row['photo'],row['group']
        _,line,original=records[i]
        top=sorted(source_parts(original,foods),key=lambda v:(-v[2],v[0]))[:3]
        for weight_rank,item in sorted(enumerate(top,1),key=lambda v:rank(i+"-"+str(v[1][0]))):
            idx,name,grams,missing=item
            qid='n5k-side-'+rank(i+'/'+str(idx))[:16]
            prompts.append(make_prompt(qid,i,g,row['path'],row['image_sha256'],name))
            answers[qid]={"photo":i,"group":g,"strict_session":row["strict_historical_session"],"name":name,"rank":weight_rank,
                 "ingredient_id":idx,"grams":float(grams),"kcal_per_g":float(foods[idx]['cal/g']),"label_cafe1_csv_line":line}
    (OUT/'answer_key').mkdir(exist_ok=True)
    write(OUT/'queries.json',prompts)
    write(OUT/'answer_key/official.json',answers)
    write(OUT/'eligibility.json',{'plan_sha256':digest(OUT/'plan.json'),'queries_sha256':digest(OUT/'queries.json'),
        'photos_sha256':digest(OUT/'photos.json'),'answer_key_sha256':digest(OUT/'answer_key/official.json'),
        'photos':len(accepted),'strict_sessions':sum(r['strict_historical_session'] for r in accepted),'historical_other_task_sessions':sum(not r['strict_historical_session'] for r in accepted),
        'target_names':len(prompts),'known_target_names':sum(q['target_name'] in support for q in prompts),'cross_screened_images':len(historic)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("plan","lock"))
    {"plan":plan,"lock":lock}[cli.parse_args().phase]()
