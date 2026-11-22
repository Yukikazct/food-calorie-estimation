"""Evaluate known-diameter calibration with independently weighed ECUST food portions."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np

from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_ecustfd_portion_mass import voc_box

RAW = ROOT / "data/raw/ecustfd_audit_v1"
SOURCE = ROOT / "data/processed/ecustfd_portion_mass_v1/manifest.csv"
OUT = ROOT / "runs/chinese_portion_study_v1/scale_reference"
CALIBRATED = ("disk_top","disk_two_views")
ARMS = ("dish_median","no_disk",*CALIBRATED)


def protocol():
    return {"source_sha256":digest_file(SOURCE),"implementation":digest_file(Path(__file__)),
            "geometry":"Supervised comparison with an explicitly confirmed food identity and annotated boxes. "
              "25 mm coin flat next to the portion. Multiply each image dimension by 2.5 cm divided by the coin's longer side in that view. "
              "Top-only uses corrected rectangular area raised to 1.5. Two-view multiplies corrected top area by corrected side-view food height. "
              "Unscaled control raises the fraction of frame covered by the top box to 1.5. These are box-based predictors, not physical volumes.",
            "fit":"Class-specific proportionality coefficient fitted as the median of training-group median log(actual / predictor). "
              "No global fallback. Classes require at least three independent training groups. All arms use exactly the same complete pairs. "
              "The original 99/16/16 train/val/test groups are preserved. No ECUST volume labels or trained photo classifier are used.",
            "decision":"On validation, choose between top only and two views by group-balanced MAE. Check a >=10% decrease in both per-row "
              "and group-balanced MAE vs each of the two controls in validation and then once on test. Report all arms. "
              "Only source annotations are available, so results measure the relationship conditional on correct boxes. "
              "A deployable automatic feature would also require evaluation of live detections with the reference visible."}


def geometry(path,food):
    xml=ElementTree.fromstring(path.read_bytes())
    objects=defaultdict(list)
    for obj in xml.findall("object"):
        box=voc_box([int(obj.findtext("bndbox/"+v)) for v in ("xmin","ymin","xmax","ymax")])
        objects[obj.findtext("name")].append(box)
    if len(objects[food])!=1 or len(objects["coin"])!=1:
        return None
    w,h=(int(xml.findtext("size/"+k)) for k in ("width","height"))
    dims=[]
    for box in (objects[food][0],objects["coin"][0]):
        l,t,r,b=box
        if not (0<=l<r<=w and 0<=t<b<=h):
            return None
        dims.append((r-l,b-t))
    (fw,fh),disk=dims
    scale=2.5/max(disk)
    return {"area_fraction":fw*fh/(w*h),"area_cm2":fw*fh*scale*scale,"height_cm":fh*scale}


def dataset(roles):
    official = RAW/"official_git_metadata"
    paths = {r["path"]:r["blob_sha1"] for r in json.loads((RAW/"official_metadata_objects.json").read_text())}
    from hashlib import sha1
    rows=[]
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            if r["split"] not in roles:
                continue
            top = r["source_xml"]
            side = re.sub(r"T(?=\(\d+\)\.xml$)", "S", top)
            if side==top or side not in paths:
                continue
            for rel in (top,side):
                raw=(official/rel).read_bytes()
                if sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=paths[rel]:
                    raise ValueError("VOC coordinates differ from pinned Git source")
            if digest_file(official/top)!=r["source_xml_sha256"]:
                raise ValueError("Top-view record changed")
            g1,g2=(geometry(official/rel,r["class_name"]) for rel in (top,side))
            if not g1 or not g2:
                continue
            rows.append({"id":r["instance_id"],"class":r["class_name"],"group":r["physical_group_id"],
                         "split":r["split"],"actual":float(r["measured_grams"]),"dish_median":1.,
                         "no_disk":g1["area_fraction"]**1.5, "disk_top":g1["area_cm2"]**1.5,
                         "disk_two_views":g1["area_cm2"]*g2["height_cm"]})
    return rows


def fit(rows):
    by_class=defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    models={}
    for food,members in by_class.items():
        groups={r["group"] for r in members}
        if len(groups)<3:
            continue
        models[food]={}
        for arm in ARMS:
            means=[np.median([math.log(r["actual"]/r[arm]) for r in members if r["group"]==g]) for g in groups]
            models[food][arm]=math.exp(float(np.median(means)))
    return models


def metrics(rows,models,role):
    predictions=[]
    for r in rows:
        if r["split"]!=role or r["class"] not in models:
            continue
        guesses={arm:models[r["class"]][arm]*r[arm] for arm in ARMS}
        predictions.append({**r,"predicted":guesses})
    groups={p["group"] for p in predictions}
    result={}
    for arm in ARMS:
        errors=[(p["group"],abs(p["predicted"][arm]-p["actual"])) for p in predictions]
        result[arm]={"n":len(errors),"groups":len(groups),"mae":float(np.mean([v for _,v in errors])),
                     "group_mae":float(np.mean([np.mean([e for k,e in errors if k==g]) for g in groups]))}
    return result,predictions


def passes(result,choice):
    return all(result[choice][metric]<=.9*result[baseline][metric] for metric in ("mae","group_mae")
               for baseline in ("dish_median","no_disk"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","check"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="develop":
        write_json(OUT/"protocol.json",protocol())
        rows=dataset({"train","val"})
        models=fit([r for r in rows if r["split"]=="train"])
        result,records=metrics(rows,models,"val")
        choice=min(CALIBRATED,key=lambda name:result[name]["group_mae"])
        write_json(OUT/"locked.json",{"choice":choice,"passed":passes(result,choice),"models":models,
                                      "protocol":digest_file(OUT/"protocol.json")})
    else:
        if json.loads((OUT/"protocol.json").read_text())!=protocol():
            raise ValueError("Reference study changed after development")
        locked=json.loads((OUT/"locked.json").read_text())
        if locked["protocol"]!=digest_file(OUT/"protocol.json"):
            raise ValueError("Scale-reference lock changed")
        result,records=metrics(dataset({"test"}),locked["models"],"test")
        choice=locked["choice"]
    write_json(OUT/(args.stage+".json"),{"metrics":result,"choice":choice,"passed":passes(result,choice),"rows":records})
    print(choice,passes(result,choice),json.dumps(result))


if __name__=="__main__":
    main()
