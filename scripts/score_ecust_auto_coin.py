"""Compare recorded reference-assisted estimates with the original ECUST rows and VOC boxes."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from prepare_ecustfd_portion_mass import voc_box
from prepare_named_rgb_mass import digest,read,write_new
from study_ecust_auto_coin import MANIFEST,OUT,ROOT,check,intersection_over_union,weighed


def scope(rows):
    arms=("name_only","area_fraction","coin_cm2","food_r1")
    ids=sorted({r["group"] for r in rows})
    available=[r for r in rows if r["grams"]["food_r1"] is not None]
    def average(pred):
        return sum(abs(r["grams"][pred]-r["actual"]) for r in available)/len(available) if available else None
    stats={"queries":len(rows),"groups":len(ids),"common_parseable":len(available),
           "means_on_common":{k:average(k) for k in arms},"automatic_scale_used":sum(r["basis"]=="coin_cm2" for r in rows)}
    pairs=defaultdict(list)
    for r in available:
        pairs[r["group"]].append([abs(r["grams"][k]-r["actual"]) for k in arms])
    if pairs:
        sums=np.array([np.sum(v,axis=0) for v in pairs.values()])
        count=np.array([len(v) for v in pairs.values()])
        ix=np.random.default_rng(20261126).integers(len(sums),size=(4000,len(sums)))
        grouped=sums[ix].sum(1)/count[ix].sum(1)[:,None]
        stats["means_by_physical_group"]=dict(zip(arms,np.mean(sums/count[:,None],axis=0)))
        stats["coin_minus_paired_95_g"]={arms[k]:np.quantile(grouped[:,2]-grouped[:,k],[.025,.975]).tolist() for k in (0,1,3)}
    stats["local_all_queries"]={k:float(np.mean([abs(r["grams"][k]-r["actual"]) for r in rows])) for k in arms[:-1]} if rows else {}
    return stats


def score(verify=False):
    jobs={r["query_id"]:r for r in check()}
    if digest(OUT/"predictions.json")!=read(OUT/"prediction_lock.json")["sha256"] or digest(OUT/"food_r1.jsonl")!=read(OUT/"public_lock.json")["source_sha256"]:
        raise ValueError("Predict and seal both models before reading external scale rows")
    public={r["query_id"]:r for line in (OUT/"food_r1.jsonl").read_text().splitlines() if (r:=json.loads(line))}
    ours=read(OUT/"predictions.json")
    if set(public)!={r["query_id"] for r in ours}: raise ValueError("Mismatched comparator targets")
    actual=weighed(public)
    row_ids=read(OUT/"scale_row_ids.json")
    with MANIFEST.open(newline="") as stream:
        source={r["instance_id"]:r for r in csv.DictReader(stream)}
    geo={}
    for part in ("development","test"):
        path=OUT/(part+"_geometry.jsonl")
        if digest(path)!=read(OUT/(part+"_geometry_lock.json"))["sha256"]:
            raise ValueError("Geometry journal changed")
        geo.update({r["query_id"]:r for line in path.read_text().splitlines() if (r:=json.loads(line))})
    results=[]
    for r in ours:
        q=r["query_id"]; src=source[row_ids[q]]
        if public[q]["image_sha256"]!=jobs[q]["image_sha256"] or src["image_sha256"]!=r["image_sha256"]:
            raise ValueError("Source image mismatch")
        xml=ROOT/"data/raw/ecustfd_audit_v1/official_git_metadata"/src["source_xml"]
        if digest(xml)!=src["source_xml_sha256"]:raise ValueError("Source boxes changed")
        food=tuple(int(src[f"bbox_{k}"]) for k in ("xmin","ymin","xmax","ymax"))
        coin=[voc_box([int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]) for obj in ET.fromstring(xml.read_bytes()).findall("object") if obj.findtext("name")=="coin"]
        reference={"target":[food],"reference":coin}
        match={}
        for kind,boxes in reference.items():
            found=geo[q]["detections"][kind]
            w,h=geo[q]["size"]
            predicted=[v*d for v,d in zip(found["bbox"],(w,h,w,h))] if found else None
            match[kind]=max((intersection_over_union(b,predicted) for b in boxes),default=0.) if found else 0.
        results.append({k:r[k] for k in ("query_id","group","role","mixed","photo","target_class")}|{"actual":actual[q],"basis":r["methods"]["coin_cm2"][1],
                    "iou":match,"grams":{k:v[0] for k,v in r["methods"].items()}|{"food_r1":public[q]["public_g"]}})
    report={}
    for role in ("val","test"):
        part=[r for r in results if r["role"]==role]
        report[role]={"all":scope(part),"two_food_photos":scope([r for r in part if r["mixed"]]),"single_food_photos":scope([r for r in part if not r["mixed"]]),
                   "both_boxes_iou_at_least_half":sum(min(r["iou"].values())>=.5 for r in part),
                   "food_box_iou_at_least_half":sum(r["iou"]["target"]>=.5 for r in part),
                   "coin_iou_at_least_half":sum(r["iou"]["reference"]>=.5 for r in part)}
    for filename, value in (("scored_portions.json",results),("metrics.json",report)):
        path=OUT/filename
        if verify:
            if read(path)!=value:
                raise ValueError("Recalculation does not match frozen "+filename)
        else:
            write_new(path,value)
    if verify:
        print("Verified",len(results),"originally weighed targets, Food-R1 outputs, both VOC boxes and all reported metrics.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Recalculate against existing sealed results without overwriting them")
    score(parser.parse_args().verify)
