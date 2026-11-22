"""Compare fixed metric and relative depth against the same RGB on weighed DFood-TJ plates."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

from foodcal.chinese_portions import plate_image
from foodcal.plate_correction import apply, fit
from foodcal.plate_depth import height_features
from fetch_dfood_portion_images import RAW
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import STUDY, chosen, error_stats, load_split, predict, read

OUT=ROOT/"runs/chinese_portion_study_v2/metric_plate_depth"
SOURCE=OUT.parent/"sources/metric-depth"
SHA="e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3"
PENALTY=100
SAMPLES={"train":8,"development":12,"held_out":12}


def roles():
    checkpoint,model=chosen(STUDY,"total")
    result={}
    for role,limit in SAMPLES.items():
        data=load_split(STUDY,role,checkpoint["encoder"])
        baseline=predict(model,data)[0]
        selected=[]
        count=Counter()
        for i in sorted(range(len(data["id"])),key=lambda i:sha256(("metric-rgb-20261122:"+data["id"][i]).encode()).hexdigest()):
            group=str(data["patient"][i])
            if count[group]>=limit:
                continue
            count[group]+=1
            key=data["id"][i]
            with np.load(STUDY.parent/"features"/(key+".npz")) as r:
                selected.append({"photo":key,"box":r["plate"].tolist(),"image_sha256":str(r["source_sha"]),
                                 "actual":float(data["total"][i]),"group":group,"rgb":float(baseline[i])})
        result[role]=selected
    return result


def protocol():
    return {"photos":roles(),"code":digest_file(Path(__file__)),"weights":SHA,
            "config":digest_file(SOURCE/"config.json"),"preprocessing":digest_file(SOURCE/"preprocessor_config.json"),
            "method":"Freeze the published RGB head, with no refit. Same 224 px ellipse crops, downsized 64x64 predicted depth, "
            "same existing plane/rim descriptors for relative and metric (invert metric sign). Penalty 100 fixed, fit residuals "
            "using sampled training participants only. Development and final held-out must both improve at least 5% "
            "in photo and group MAE vs raw RGB and have lower MAE than geometry-only and relative-depth residuals. "
            "No real camera scale is supplied. The public indoor meter-depth network sees the resized crop, so its output is used "
            "as learned descriptors rather than measured distance."}


def features(rows, model, processor):
    relative,metric=[],[]
    for start in range(0,len(rows),6):
        batch=rows[start:start+6]
        images,sizes=[],[]
        for row in batch:
            key=row["photo"]
            path=RAW/"photos"/(key+".png")
            if digest_file(path)!=row["image_sha256"]:
                raise ValueError("Source RGB changed")
            with Image.open(path) as im:
                photo=ImageOps.exif_transpose(im).convert("RGB")
            images.append(plate_image(photo,row["box"]))
            sizes.append(photo.size)
            relative.append(np.load(STUDY.parent/"depth/features"/(key+".npy")))
        x=processor(images=images,return_tensors="pt").pixel_values.to("mps")
        depth=model(pixel_values=x).predicted_depth.unsqueeze(1)
        maps=torch.nn.functional.interpolate(depth,size=(64,64),mode="bilinear",align_corners=False)[:,0].cpu().numpy()
        metric.extend(height_features(-d,r["box"],size) for d,r,size in zip(maps,batch,sizes,strict=True))
    return np.array(relative),np.array(metric)


def score(rows,relative,metric,corrections):
    base=np.array([r["rgb"] for r in rows])
    actual=np.array([r["actual"] for r in rows])
    group=np.array([r["group"] for r in rows])
    outputs={"rgb":base}
    for arm,feats in (("geometry",relative),("relative",relative),("metric",metric)):
        outputs[arm]=apply(base,feats,corrections[arm])
    results={arm:error_stats(actual,grams,group) for arm,grams in outputs.items()}
    for i,row in enumerate(rows):
        row["estimates"]={arm:float(v[i]) for arm,v in outputs.items()}
    return results,rows


def qualifies(result):
    candidate=result["metric"]
    return (all(candidate[k]<= .95*result["rgb"][k] for k in ("mae","patient_mae"))
            and all(candidate["mae"]<result[n]["mae"] for n in ("geometry","relative")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","check"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    plan=OUT/"protocol.json"
    lock=OUT/"lock.json"
    if digest_file(SOURCE/"model.safetensors")!=SHA or read(SOURCE/"config.json")["depth_estimation_type"]!="metric":
        raise ValueError("Source metric depth model changed")
    if args.stage=="develop":
        record=protocol()
        write_json(plan,record)
    else:
        record=read(plan)
        if read(lock)["protocol"]!=digest_file(plan) or record["code"]!=digest_file(Path(__file__)):
            raise ValueError("Frozen study changed")
    model=DepthAnythingForDepthEstimation.from_pretrained(SOURCE,local_files_only=True).eval().to("mps")
    processor=DPTImageProcessor.from_pretrained(SOURCE,local_files_only=True,use_fast=False)
    if args.stage=="develop":
        train=record["photos"]["train"]
        r,m=features(train,model,processor)
        base=np.array([x["rgb"] for x in train])
        actual=np.array([x["actual"] for x in train])
        corrections={name:fit(base,feat,actual,kind,PENALTY)
                     for name,feat,kind in (("geometry",r,"geometry"),("relative",r,"depth"),("metric",m,"depth"))}
        rows=record["photos"]["development"]
    else:
        corrections=read(lock)["corrections"]
        rows=record["photos"]["held_out"]
    r,m=features(rows,model,processor)
    results,details=score(rows,r,m,corrections)
    if args.stage=="develop":
        write_json(lock,{"corrections":corrections,"protocol":digest_file(plan),"qualifies":qualifies(results)})
    write_json(OUT/(args.stage+".json"),{"results":results,"rows":details,"qualifies":qualifies(results)})
    print(results,qualifies(results),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
