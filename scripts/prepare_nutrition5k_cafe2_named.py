"""Seal a cross-cafeteria known-ingredient challenge from official Nutrition5k Café 2 scans."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image

from prepare_dishseg_pilot import difference_hash
from prepare_food_r1_referred_ingredients import make_prompt
from prepare_nutrition5k_mass import PREFIX, capture_groups, digest, download_object, verify_object

RAW = ROOT / "data/raw/nutrition5k"
CAFE2 = ROOT / "data/raw/nutrition5k_cafe2_v1"
OUT = ROOT / "runs/nutrition5k_cafe2_external_v1"
TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k/train.json"
PAST = ROOT / "runs/food_r1_referred_ingredients_v1/nutrition5k_inputs.json"
MANIFEST = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
SIDE = ROOT / "runs/direct_mass_models_v1/vlm/nutrition5k_new_side/protocol.json"
MODEL = ROOT / "runs/nutrition5k_named_mass_single_rgb_v2"
TABLES = [RAW / f"metadata/dish_metadata_cafe{i}.csv" for i in (1, 2)]
NAMES = RAW / "metadata/ingredients_metadata.csv"
SPLITS = RAW / "dish_ids/splits"
SEED = "foodcal-external-cafe2-named-v1"


def rank(value):
    return hashlib.sha256((SEED + "/" + str(value)).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    raw = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != raw:
            raise ValueError(f"Existing frozen contents changed: {path.name}")
        return
    path.write_text(raw)


def inputs():
    with (RAW / "source_inventory.json").open() as f:
        objects = {o["name"]:o for o in json.load(f)["objects"]}
    names = [SPLITS / f"{part}_{role}_ids.txt" for part in ("rgb","depth") for role in ("train","test")]
    ids = [RAW / "dish_ids" / (n + ".txt") for n in ("dish_ids_all","dish_ids_cafe1","dish_ids_cafe2")]
    for path in [*TABLES, NAMES, *names, *ids]:
        if not verify_object(path, objects[PREFIX+path.relative_to(RAW).as_posix()]):
            raise ValueError("Google published checksum mismatch: " + str(path))
    with NAMES.open(newline="") as f:
        foods = {int(r["id"]):r for r in csv.DictReader(f)}
    records = {}
    for number, path in enumerate(TABLES, 1):
        members = set()
        with path.open(newline="") as f:
            for line, row in enumerate(csv.reader(f), 1):
                if row[0] in records:
                    raise ValueError("Repeated scan ID across source tables")
                members.add(row[0])
                records[row[0]] = (number, line, row)
        if members != set(ids[number].read_text().split()):
            raise ValueError("Cafeteria identity table differs from published dish IDs")
    rgb_sets = [set(n.read_text().split()) for n in names[:2]]
    if rgb_sets[0]&rgb_sets[1] or rgb_sets[0]|rgb_sets[1] != set(ids[1].read_text().split()) or set(records) != set(ids[0].read_text().split()):
        raise ValueError("RGB split or cafeteria membership changed")
    return records, foods, objects, capture_groups(records)


def source_parts(row, foods):
    if (len(row)-6)%7 or len(row)<13:
        raise ValueError("Unexpected source fields")
    out = []
    for i in range(6,len(row),7):
        code, downloaded = row[i:i+2]
        idx = int(code.strip().split("_")[1])
        canonical = foods[idx]["ingr"].strip().casefold()
        if downloaded.strip() and downloaded.strip().casefold()!=canonical:
            raise ValueError("Ambiguous source ingredient name")
        value = Decimal(row[i+2])
        if not value.is_finite() or value < 0:
            raise ValueError("Invalid measured weight")
        if value:
            out.append((idx, canonical, value, not downloaded.strip()))
    return out


def weighed_fingerprint(ingredients):
    return tuple(sorted((idx, weight) for idx, _, weight, _ in ingredients))


def inventory():
    records, foods, objects, groups = inputs()
    train = read(TRAIN)
    old = read(PAST)
    side = read(SIDE)["sample"]
    with MANIFEST.open(newline="") as f:
        prior = list(csv.DictReader(f))
    history = {x["dish_id"] for x in prior}|{x["id"] for x in side}
    fit = {x["photo"] for x in train}
    older = {x["photo"] for x in old}
    assert fit|older <= history
    history_sessions = {groups[i] for i in history}
    labels = {}
    cafe_counts = Counter()
    eligible = []
    fingerprints = set()
    for i in history:
        try:
            source = source_parts(records[i][2], foods)
        except ValueError:
            continue
        # Complete/prefix measured multisets catch repeated views of an incremental plate.
        for k in range(3,len(source)+1):
            fingerprints.add(weighed_fingerprint(source[:k]))
    for i,(cafe, _, row) in sorted(records.items()):
        if cafe!=2:
            continue
        cafe_counts["scans"] += 1
        if groups[i] in history_sessions:
            raise ValueError("Café 2 intersects a prior acquisition session")
        name=PREFIX+"imagery/realsense_overhead/"+i+"/rgb.png"
        if name not in objects:
            cafe_counts["no_published_overhead"]+=1
            continue
        ps = source_parts(row, foods)
        if len(ps)<3 or len({v[0] for v in ps})!=len(ps) or len({v[1] for v in ps})!=len(ps):
            cafe_counts["fewer_than_three_or_ambiguous_positive_names"]+=1
            continue
        total = Decimal(row[2])
        if not total.is_finite() or total <= 0 or abs(sum(v[2] for v in ps)-total) > max(Decimal(1),Decimal(".02")*total):
            cafe_counts["inconsistent_dish_mass"]+=1
            continue
        if any(weighed_fingerprint(ps[:k]) in fingerprints for k in range(3,len(ps)+1)):
            cafe_counts["published_incremental_signature_overlaps_prior"]+=1
            continue
        eligible.append({"photo":i,"group":groups[i],"object":objects[name]})
        labels[i] = ps
    return eligible, labels, cafe_counts, prior, side


def plan():
    OUT.mkdir(parents=True,exist_ok=True)
    eligible, _, counts, prior, side = inventory()
    write(OUT/"candidate_inventory.json", eligible)
    write(OUT/"plan.json",{"source":"https://github.com/google-research-datasets/Nutrition5k","license":"CC BY 4.0",
        "scope":"Cross-cafeteria contrast. Café 2 lies entirely outside the publisher's Café 1 RGB and depth split IDs. Café 2 input pictures "
                "are overhead, single RGB; no other dish names, rank, weights, depth or person labels are provided to an estimator. No use of the "
                "selection or answer keys for model fitting or re-selection. Food-R1 upstream pretraining image membership remains unknown.",
        "method":"Use every previously unused Café 2 capture session yielding an eligible photo. Rank sessions and photos by a fixed SHA256 seed. "
                 "Take one representative per session; all three heaviest distinct positive ingredients of that photo are supplied as independent "
                 "named queries in a hash-permuted order. Rank and source weights stay in a separate file until prediction locks exist. "
                 "Use official ingredient table by ID for missing Café 2 menu text. Retain targets without a trained local lookup. "
                 "Exclude shared sessions, exact source or decoded hashes, identical incremental weighed vectors with at least three ingredients, "
                 "and image dHash Hamming <=5 on the full image, fixed central field, or detected food-color foreground. "
                 "Compare to prior overhead images and previously used side frames; enforce the same guards among representatives. "
                 "Connected-session shared food fingerprints are excluded in either direction by indexing all >=3 prefixes. "
                 "For each recorded ingredient compute weight-induced energy error with published kcal/g; no dish total label of zero is used.",
        "seed":SEED,"eligible_before_visual_screen":len(eligible),"eligible_sessions_before_visual_screen":len({r['group'] for r in eligible}),
        "historical_overhead_photos":len(prior),"historical_side_photos":len(side),"exclusions_pre_visual":counts,
        "selection_sha256":digest(OUT/"candidate_inventory.json"),
        "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),*TABLES,NAMES,RAW/'source_inventory.json',TRAIN,PAST,SIDE,MANIFEST,
                                  MODEL/'selection.json',MODEL/'head.safetensors',MODEL/'model.json']}})


def fetch():
    plan = read(OUT/"plan.json")
    assert digest(OUT/"candidate_inventory.json")==plan["selection_sha256"]
    candidates=read(OUT/"candidate_inventory.json")
    def get(row):
        obj = row["object"]
        p=download_object(obj,CAFE2)
        if not verify_object(p,obj):
            raise ValueError("Changed object")
        return row["photo"],str(p.relative_to(ROOT)),digest(p)
    with ThreadPoolExecutor(max_workers=5) as executor:
        result=list(executor.map(get,candidates))
    write(OUT/"download.json",{i:{"path":p,"sha256":sha} for i,p,sha in result})


def views(path, expected):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("Unexpected image bytes: "+str(path))
    with Image.open(path) as im:
        rgb=im.convert("RGB")
    w,h=rgb.size
    center=rgb.crop((round(.2*w),round(.17*h),round(.8*w),round(.83*h)))
    pixels=np.asarray(center)
    hsv=cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV)
    mask=(hsv[:,:,1]>50)&(hsv[:,:,2]>35)
    mask=cv2.morphologyEx(mask.astype("uint8"),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    num,cc,stats,_=cv2.connectedComponentsWithStats(mask)
    keep=np.zeros(mask.shape,bool)
    if num>1:
        areas=stats[1:,cv2.CC_STAT_AREA]
        minimum=max(120,int(areas.max()*.035))
        keep=np.isin(cc,1+np.where(areas>=minimum)[0])
    foreground=None
    if np.count_nonzero(keep)>=.015*keep.size:
        y,x=np.nonzero(keep)
        patch=np.where(keep[:,:,None],pixels,114).astype(np.uint8)
        cut=Image.fromarray(patch).crop((int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)))
        foreground=difference_hash(cut)
    return (expected,hashlib.sha256(f"{w}x{h}/".encode()+rgb.tobytes()).hexdigest(),difference_hash(rgb),difference_hash(center),foreground)


def overlap(view, prior):
    if view[0]==prior[0] or view[1]==prior[1]:
        return "same_bytes_or_decoded_pixels"
    for i,k in [(2,"full"),(3,"central"),(4,"foreground")]:
        if view[i] is not None and prior[i] is not None and (view[i]^prior[i]).bit_count()<=5:
            return "near_"+k
    return None


def seal():
    spec=read(OUT/"plan.json")
    for k,d in spec["source_sha256"].items():
        if digest(ROOT/k)!=d:
            raise ValueError("Input changed before split freeze: "+str(k))
    records,foods,objects,groups=inputs()
    candidates, labels, counts, historical, side=inventory()
    assert candidates==read(OUT/"candidate_inventory.json")
    downloads=read(OUT/"download.json")
    old=[(r["dish_id"],ROOT/r["image_path"],r["sha256"]) for r in historical]
    old.extend((r["id"],ROOT/r["path"],r["image_sha256"]) for r in side)
    def features(row):
        key,path,sha=row
        return key,views(path,sha)
    with ThreadPoolExecutor(max_workers=4) as executor:
        prior=dict(executor.map(features,old))
    frames={r["photo"]:views(ROOT/downloads[r["photo"]]["path"],downloads[r["photo"]]["sha256"]) for r in candidates}
    buckets=defaultdict(list)
    for r in candidates:
        buckets[r["group"]].append(r["photo"])
    chosen={}
    used_signatures=set()
    screens={}
    for g in sorted(buckets,key=rank):
        for i in sorted(buckets[g],key=rank):
            mark=None
            prefixes={weighed_fingerprint(labels[i][:k]) for k in range(3,len(labels[i])+1)}
            if prefixes & used_signatures:
                mark="selected_measured_signature"
            if not mark:
                for prev in prior:
                    issue=overlap(frames[i],prior[prev])
                    if issue:
                        mark=f"prior/{issue}/{prev}"
                        break
            if not mark:
                for prev in chosen:
                    issue=overlap(frames[i],frames[prev])
                    if issue:
                        mark=f"selected/{issue}/{prev}"
                        break
            screens[i]=mark or "retained"
            if not mark:
                chosen[i]=g
                used_signatures.update(prefixes)
                break
    work=[]
    answers={}
    model_names=set(read(MODEL/"model.json")["names"])
    n_unknown=0
    for i,g in chosen.items():
        c,line,source=records[i]
        items=sorted(labels[i],key=lambda x:(-x[2],x[0]))[:3]
        for rank_idx,item in sorted(enumerate(items,1),key=lambda v:rank(i+"/"+str(v[1][0]))):
            idx,name,grams,from_dict=item
            qid="cafe2-"+rank(i+"/"+str(idx))[:18]
            r=downloads[i]
            work.append(make_prompt(qid,i,g,r["path"],r["sha256"],name))
            n_unknown+=name not in model_names
            answers[qid]={"photo":i,"group":g,"name":name,"ingredient_id":idx,"name_from_official_index":from_dict,
                 "grams":float(grams),"rank":rank_idx,"kcal_per_g":float(foods[idx]["cal/g"]),"label_path":str(TABLES[1].relative_to(ROOT)),
                 "label_source_line":line,"row_sha256":hashlib.sha256(json.dumps(source,separators=(",",":")).encode()).hexdigest()}
    write(OUT/"queries.json",work)
    key=OUT/"answer_key"
    key.mkdir(exist_ok=True)
    write(key/"official.json",answers)
    write(OUT/"eligibility.json",{"counts":dict(counts),"eligible_photos":len(candidates),"eligible_sessions":len(buckets),"selected":chosen,
          "considered_screens":screens,"cross_checked_historic_images":len(prior),"prior_sha":digest(OUT/"download.json"),
          "minimum_selected_to_prior_hamming":{field:min((a[pos]^b[pos]).bit_count() for i,a in frames.items() if i in chosen for b in prior.values()
              if a[pos] is not None and b[pos] is not None) for field,pos in [('full',2),('central',3),('foreground',4)]},
          "queries":len(work),"existing_model_support":len(work)-n_unknown,"unseen_names":n_unknown,
          "source_names_recovered_by_published_id":sum(r["name_from_official_index"] for r in answers.values()),
          "queries_sha256":digest(OUT/"queries.json"),"private_key_sha256":digest(key/"official.json"),"plan_sha256":digest(OUT/"plan.json")})
    print(json.dumps({k:v for k,v in read(OUT/"eligibility.json").items() if k not in ("selected","considered_screens")},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("plan","fetch","seal"))
    {"plan":plan,"fetch":fetch,"seal":seal}[p.parse_args().phase]()
