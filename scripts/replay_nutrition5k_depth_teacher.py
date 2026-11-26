"""Verify the geometry and training-depth arms on individual historical RGB photographs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps
from safetensors.torch import load_file
import torch
from transformers import AutoModel

from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import ROOT,DINO,digest,read,write_new
from study_nutrition5k_depth_teacher import ARMS,BASE,OUT,SRC,GeometryPortions


def models():
    record=read(OUT/"model.json")
    if digest(OUT/"selection.json")!=record["selection_sha256"]:
        raise ValueError("Model selection changed")
    nets={}
    for arm in ARMS:
        path=OUT/(arm+".safetensors")
        if digest(path)!=record["weights"][arm]:
            raise ValueError("Model weights changed")
        net=GeometryPortions(np.ones(len(record["names"]),np.float32))
        net.load_state_dict(load_file(str(path)))
        nets[arm]=net.eval()
    encoder=AutoModel.from_pretrained(DINO,local_files_only=True).eval()
    return record,nets,encoder


@torch.inference_mode()
def predict(image,nets,encoder):
    tokens=torch.tensor(encode_single_rgb_batch([image],encoder,"cpu",validate=True),dtype=torch.float32)
    return {k:v(tokens)[0][0].numpy() for k,v in nets.items()}


def run():
    record,nets,encoder=models()
    queries=read(SRC/"query.json")
    prior=read(BASE/"single_rgb_predictions.json")
    by_photo=defaultdict(list)
    for r in prior:
        by_photo[r["photo"]].append(r)
    rows=[]
    for target in queries["photos"]:
        path=ROOT/target["path"]
        if digest(path)!=target["image_sha256"]:
            raise ValueError("Historical photo changed")
        with Image.open(path) as raw:
            values=predict(ImageOps.exif_transpose(raw).convert("RGB"),nets,encoder)
        for r in by_photo[target["photo"]]:
            j=record["names"].index(r["name"])
            rows.append({"query_id":r["query_id"],"photo":r["photo"],"name":r["name"],"group":r["group"],
                         "image_sha256":target["image_sha256"],"direct_10":r["candidate"],**{k:float(a[j]) for k,a in values.items()}})
    if len(rows)!=90 or len(by_photo)!=30:
        raise ValueError("Historical comparison coverage changed")
    write_new(OUT/"historical_predictions.json",rows)
    write_new(OUT/"historical_lock.json",{"sha256":digest(OUT/"historical_predictions.json"),"model":digest(OUT/"model.json"),"input_mode":"single original RGB, CPU"})


def score():
    if digest(OUT/"historical_predictions.json")!=read(OUT/"historical_lock.json")["sha256"]:
        raise ValueError("Seal predictions before scoring")
    pred=read(OUT/"historical_predictions.json")
    answers={r["query_id"]:r for r in read(BASE/"scored.json")}
    keys=["direct_10",*ARMS,"food_r1"]
    summary={}
    for rank in range(4):
        rows=[r for r in pred if not rank or answers[r["query_id"]]["rank"]==rank]
        groups=sorted({r["group"] for r in rows})
        errors=[]; counts=[]; energy=[]
        for group in groups:
            block=[r for r in rows if r["group"]==group]
            residual=np.array([[abs((r[k] if k!="food_r1" else answers[r["query_id"]]["food_r1"])-answers[r["query_id"]]["grams"]) for k in keys] for r in block])
            factor=np.array([answers[r["query_id"]]["kcal_per_g"] for r in block])
            errors.append(residual.sum(0));energy.append((factor[:,None]*residual).sum(0));counts.append(len(block))
        errors=np.array(errors); counts=np.array(counts); idx=np.random.default_rng(20261126).integers(len(groups),size=(4000,len(groups)))
        bootstrap=errors[idx].sum(1)/counts[idx].sum(1)[:,None]
        summary[str(rank)]={"queries":len(rows),"mae_g":dict(zip(keys,errors.sum(0)/len(rows))),"mass_induced_kcal_mae":dict(zip(keys,np.sum(energy,axis=0)/len(rows))),
                           "session_paired_95_g":{f"{keys[a]}_minus_{keys[b]}":np.quantile(bootstrap[:,a]-bootstrap[:,b],[.025,.975]).tolist()
                                                   for a,b in ((1,0),(2,0),(2,1),(1,3))}}
    write_new(OUT/"historical_metrics.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","score","predict"))
    parser.add_argument("--image",type=Path);parser.add_argument("--name")
    args=parser.parse_args();torch.set_num_threads(2)
    if args.phase=="run": run()
    elif args.phase=="score": score()
    else:
        if not (args.image and args.name):
            parser.error("Supply --image and --name")
        spec,nets,encoder=models()
        if args.name not in spec["names"]:
            parser.error("This name is outside the training dictionary")
        with Image.open(args.image) as raw:
            values=predict(ImageOps.exif_transpose(raw).convert("RGB"),nets,encoder)
        print(json.dumps({"name":args.name,"source":str(args.image),"confirmation_required":True,
                          "estimated_g":{k:float(v[spec["names"].index(args.name)]) for k,v in values.items()}},indent=2))
