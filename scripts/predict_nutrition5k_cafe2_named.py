"""Run the locked local estimator on the Café 2 named queries, or seal a separate full-menu answer key."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_nutrition5k_cafe2_named import OUT, TRAIN, MODEL, NAMES, TABLES, digest, inputs, read, source_parts, write


def queries():
    manifest=read(OUT/"eligibility.json")
    if digest(OUT/"queries.json")!=manifest["queries_sha256"]:
        raise ValueError("Named queries changed")
    return read(OUT/"queries.json")


def split_full_menu():
    # Derive only from the sealed photo list, and keep all menu answers in a separate location.
    manifest=read(OUT/"eligibility.json")
    photos=sorted(manifest["selected"])
    downloaded=read(OUT/"download.json")
    records, foods, _, groups=inputs()
    images=[]
    answers={}
    for i in photos:
        cafe,line,row=records[i]
        if cafe!=2:
            raise ValueError("Expected Café 2")
        img=downloaded[i]
        if digest(ROOT/img["path"])!=img["sha256"] or groups[i]!=manifest["selected"][i]:
            raise ValueError("Frozen photograph changed")
        images.append({"photo":i,"group":groups[i],"path":img["path"],"image_sha256":img["sha256"]})
        items=source_parts(row, foods)
        v=[{"ingredient_id":idx,"name":name,"grams":float(value),"kcal_per_g":float(foods[idx]["cal/g"]),
            "source_name_from_dictionary":missing} for idx,name,value,missing in items]
        if len({r["name"] for r in v})!=len(v) or len(v)<3:
            raise ValueError("Ambiguous menu")
        answers[i]={"group":groups[i],"ingredients":v,"published_total_grams":float(row[2]),"label_source_line":line,
                    "label_source_path":str(TABLES[1].relative_to(ROOT)),
                    "source_csv_row_sha256":hashlib.sha256(json.dumps(row,separators=(",",":")).encode()).hexdigest(),
                    "reference_food_weighted_kcal":sum(x["grams"]*x["kcal_per_g"] for x in v)}
    write(OUT/"photos.json",images)
    full=OUT/"answer_key"/"full_menus.json"
    write(full,answers)
    write(OUT/"full_menu_lock.json",{"photos":len(images),"image_only_sha256":digest(OUT/"photos.json"),"full_menu_key_sha256":digest(full),
          "role_sha256":digest(OUT/"eligibility.json"),"ingredient_dictionary_sha256":digest(NAMES),
          "scope":"Each frozen photo can be submitted to a model with only image pixels. The complete named weights remain in the "
                  "separate full_menus key until the corresponding prediction lock. Kcal uses the original ingredient metadata cal/g for all items."})


def local():
    from infer_nutrition5k_single_rgb import load_model, one
    torch.set_num_threads(2)
    rows=queries()
    spec,net,encoder=load_model("cpu")
    names={s:i for i,s in enumerate(spec["names"])}
    train=read(TRAIN)
    typical={s:float(np.median([r["grams"][s] for r in train if s in r["grams"]])) for s in names}
    prices=defaultdict(list)
    for q in rows:
        prices[q["photo"]].append(q)
    result=[]
    with torch.inference_mode():
        for i, (photo, targets) in enumerate(prices.items(),1):
            p=ROOT/targets[0]["path"]
            if digest(p)!=targets[0]["image_sha256"]:
                raise ValueError("External image hash changed")
            with Image.open(p) as raw:
                frame=ImageOps.exif_transpose(raw).convert("RGB")
            weights,_=one(frame,encoder,net,"cpu")
            for target in targets:
                assert (target["path"],target["image_sha256"])==(targets[0]["path"],targets[0]["image_sha256"])
                name=target["target_name"].strip().casefold()
                k=names.get(name)
                result.append({"query_id":target["query_id"],"photo":photo,"group":target["group"],"target_name":name,
                               "candidate":float(weights[k]) if k is not None else None, "name_median":typical.get(name)})
            if i%10==0 or i==len(prices):
                print(i,"/",len(prices),"raw Café 2 photos processed",flush=True)
    write(OUT/"local_predictions.json",result)
    write(OUT/"local_lock.json",{"raw_rgb":len(prices),"queries":len(rows),"local_supported":sum(r["candidate"] is not None for r in result),
          "dataset":"independent Cafe 2 scan sessions","device":"cpu, independent single photographed plate per encoder call",
          "protocol_sha256":digest(OUT/"eligibility.json"),"model_sha256":digest(MODEL/"head.safetensors"),
          "local_generation_sha256":digest(Path(__file__)),"local_payload_sha256":digest(OUT/"local_predictions.json"),
          "answer_key_used_for_prediction":False,
          "unsupported":"Missing local candidate or same-name training median is null with coverage explicitly reported, no inferred pseudo-grams."})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("key","local"))
    {"key":split_full_menu,"local":local}[p.parse_args().phase]()
