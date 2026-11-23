"""Reconcile two frozen, weight-blinded selections on byte-identical DFood archive images."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from prepare_dfood_weighed_masks import CLEAN, OUT, ROOT, read
from fetch_dfood_portion_images import save


def responses(path, expected):
    with path.open(newline="") as stream:
        data = list(csv.DictReader(stream))
    if len(data) != len(expected) or {r["blind_id"] for r in data} != set(expected):
        raise ValueError("Incomplete or repeated blind labels " + str(path))
    result = {}
    for row in data:
        key = row["blind_id"]
        mask = row["visible_rice_mask"].strip().lower()
        if mask not in {"none","ambiguous"} and mask not in expected[key]["indices"]:
            raise ValueError("Invalid mask label " + key)
        result[key] = mask
    return result


def main():
    records={r["id"]:r for r in read(CLEAN)}
    accepted=[]; audit=Counter(); frozen={}; byrole=Counter()
    for batch in sorted((OUT/"blind").glob("batch*")):
        paths=[batch / f"reviewer_{r}.csv" for r in ("a","b")]
        if not all(p.exists() for p in paths):
            continue
        mapping=read(OUT/"review_key"/(batch.name+".json"))
        a,b=[responses(p,mapping) for p in paths]
        frozen[batch.name]={p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
        for key,link in mapping.items():
            r=read(OUT/"verified"/(link["seg"]+".json"))
            assert r["blind_id"]==key and r["nutr"]==link["nutr"]
            audit["reviewed"]+=1; byrole[r["role"]+"_reviewed"]+=1
            if a[key]!=b[key]:
                audit["reviewer_disagreement"]+=1;continue
            if a[key] in {"none","ambiguous"}:
                audit[a[key]]+=1;continue
            if r["target"] not in (0,15):
                audit["positive_mask_on_non_rice_control"]+=1;continue
            mask_id=link["indices"][a[key]]
            p=next(p for p in records[r["nutr"]]["portions"] if p["food_id"]==r["target"])
            with Image.open(ROOT/r["nutr_path"]) as img:
                orient=int(img.getexif().get(274,1))
            box=None
            feat=ROOT/"runs/chinese_portion_study_v1/features"/(r["nutr"]+".npz")
            if feat.is_file() and orient==1:
                with np.load(feat) as ft:
                    if str(ft["source_sha"])!=r["image_sha256"]:
                        raise ValueError("Feature/photo identity mismatch")
                    if len(ft["plate"])==4:box=ft["plate"].tolist()
            accepted.append({"id":key,"nutr":r["nutr"],"seg":r["seg"],"role":r["role"],"group":r["group"],
                             "meal":r["meal"],"food_id":r["target"],"image_path":r["nutr_path"],"mask_path":r["mask_path"],
                             "mask_index":mask_id,"plate_bbox":box,"grams":p["grams"],
                             "image_sha256":r["image_sha256"],"mask_sha256":r["mask_sha256"]})
            byrole[r["role"]+"_accepted"]+=1
            audit["accepted"]+=1
    if len({r["meal"] for r in accepted})!=len(accepted): raise ValueError("Repeated source meal")
    save(OUT/"accepted.jsonl","".join(json.dumps(r)+"\n" for r in sorted(accepted,key=lambda v:v["id"])).encode())
    save(OUT/"review_audit.json",json.dumps({"counts":audit,"roles":byrole,"sealed_csv_sha256":frozen},indent=2).encode())
    print(dict(audit),dict(byrole))


if __name__=="__main__":main()
