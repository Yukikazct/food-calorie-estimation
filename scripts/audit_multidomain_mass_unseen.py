"""Recheck a frozen plate-weight candidate on an unseen collection in ECUSTFD."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from transformers import ChineseCLIPModel, Dinov2Model

from foodcal.chinese_portions import PlateLocator, encoder_tokens, plate_box, plate_image
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json
from prepare_multidomain_mass import BASELINE, CLIP, DINO, LOCATOR, OUT, check_protocol, read, rgb_and_hash
from study_multidomain_mass import POOLS, predict, prior_head, representations, selected_model
from train_chinese_portion_menu import error_stats


RAW=ROOT/"data/raw/ecustfd_audit_v1/official_git_metadata"
MANIFEST=ROOT/"data/processed/ecustfd_portion_mass_v1/manifest.csv"
AUDIT=MANIFEST.with_name("verification.json")
EXTERNAL=OUT/"ecustfd_external"


def protocol():
    return {
        "ecust_manifest_sha256":digest_file(MANIFEST), "ecust_verification_sha256":digest_file(AUDIT),
        "study_sha256":digest_file(OUT/"model_protocol.json"), "implementation_sha256":digest_file(Path(__file__)),
        "collection":"ECUSTFD fixed Git revision 59603e70c99807af46df9af3c2c507995fdd0029; local independently source-verified manifest's test groups only. ECUSTFD did not contribute to this study's model fit, selection or calibration.",
        "estimand":"Per-photo sum of official measured food grams. Keep only complete matching weighed annotations, and remove any exact image or cross-source dHash distance <= 5 overlap. Use automatic plate-or-bowl location and the same ellipse mask as the three-source study. Neither reference diameter nor annotated boxes at inference. Physical collection groups retained for group-weighted metrics.",
        "comparison":"Paired MAE for released DFood-TJ crop model, original Nutrition5k frame model and frozen candidate from the three-source study. Report candidate's coverage using the same calibration as before. No new recipe or rejection thresholds."
    }


def freeze():
    EXTERNAL.mkdir(exist_ok=True)
    if (EXTERNAL/"protocol.json").exists():
        raise FileExistsError("ECUSTFD audit already frozen")
    trains=check_protocol()
    if not read(AUDIT)["passed"]:
        raise ValueError("ECUSTFD source did not pass verification")
    source=defaultdict(list)
    with MANIFEST.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                source[row["image_path"]].append(row)
    drops=Counter()
    accepted=[]
    known_hashes={r["sha256"] for r in trains}
    # The collection was prepared independently; the cross-source perceptual check further
    # prevents a publicly redistributed image from accidentally reappearing in our audit.
    source_fingerprints=np.asarray([difference_hash(rgb_and_hash(p)) for p in trains],dtype=np.uint64)
    for path,group in sorted(source.items()):
        first=group[0]
        xml=RAW/first["source_xml"]
        if digest_file(xml)!=first["source_xml_sha256"]:
            raise ValueError("ECUSTFD annotation changed")
        original=ElementTree.fromstring(xml.read_bytes())
        names=Counter(obj.findtext("name") for obj in original.findall("object"))
        names.pop("coin",None)
        if names != Counter(r["class_name"] for r in group):
            drops["incomplete_portion_join"]+=1
            continue
        if any(r["image_sha256"]!=first["image_sha256"] or r["physical_group_id"]!=first["physical_group_id"] for r in group):
            raise ValueError("ECUSTFD photo refers to inconsistent source metadata")
        row={"key":"ecust_"+Path(path).stem,"domain":"ecustfd","group":first["physical_group_id"],
             "path":path,"sha256":first["image_sha256"],"grams":sum(float(r["measured_grams"]) for r in group),
             "food":sorted(names.elements())}
        bits=difference_hash(rgb_and_hash(row))
        if row["sha256"] in known_hashes or np.any(np.bitwise_count(source_fingerprints ^ np.uint64(bits))<=5):
            drops["duplicate_or_cross_source_near_image"]+=1
            continue
        known_hashes.add(row["sha256"])
        accepted.append(row)
    dest=EXTERNAL/"photos.json"
    write_json(dest,accepted)
    write_json(EXTERNAL/"protocol.json",{**protocol(),"photos_sha256":digest_file(dest),"unscored_before_location":dict(drops)})
    print("Frozen",len(accepted),"photos in",len({r["group"] for r in accepted}),"ECUSTFD groups",flush=True)


def evaluate(device):
    recipe=selected_model()
    calibration=read(OUT/"calibration.json")
    lock=read(EXTERNAL/"protocol.json")
    photos=EXTERNAL/"photos.json"
    if (any(lock[k] != v for k,v in protocol().items()) or digest_file(photos)!=lock["photos_sha256"]
            or calibration["selection"]!=digest_file(OUT/"selection.json")):
        raise ValueError("External audit or trained candidate changed")
    if (EXTERNAL/"result.json").exists():
        raise FileExistsError("ECUSTFD audit already evaluated")
    rows=read(photos)
    detector=PlateLocator(model_dir=LOCATOR,device=device)
    models={"clip":ChineseCLIPModel.from_pretrained(CLIP,local_files_only=True).eval().to(device),
            "dino":Dinov2Model.from_pretrained(DINO,local_files_only=True).eval().to(device)}
    original,_=load_mass_checkpoint(BASELINE,device=device)
    plate=prior_head()
    transform=mass_transform()
    located=[]
    cache={"clip":[],"dino":[]}
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            images=[rgb_and_hash(r) for r in batch]
            totals=original(torch.stack([transform(im) for im in images]).to(device)).cpu().tolist()
            plate_pixels=[]
            for row,image,estimate in zip(batch,images,totals,strict=True):
                row["whole"]=float(estimate)
                box=plate_box(image,detector)
                if box is not None:
                    located.append(row)
                    plate_pixels.append(plate_image(image,box))
            if plate_pixels:
                for name,net in models.items():
                    cache[name].append(encoder_tokens(net,plate_pixels,name).cpu().half().float().numpy())
            if start%80==0:
                print("ECUSTFD",min(start+8,len(rows)),"/",len(rows),flush=True)
        arrays={name:np.concatenate(blocks) for name,blocks in cache.items()}
        prior=np.concatenate([plate(x)[0].numpy() for x in torch.from_numpy(arrays["clip"]).split(128)])
    features={"x":representations(arrays["dino"],arrays["clip"]),"prior":prior}
    predictions={arm:predict(features,recipe,arm) for arm in POOLS}
    metrics={}
    for i,row in enumerate(located):
        row["prior"]=float(prior[i])
        row["candidate"]=float(predictions["all"][i])
        row["models"]={arm:float(v[i]) for arm,v in predictions.items()}
        half=calibration["radius"]*row["candidate"]**.5
        row["covered"]=bool(abs(row["candidate"]-row["grams"])<=half)
    choices={"released_crop":[r["prior"] for r in located],"existing_frame":[r["whole"] for r in located],**predictions}
    y=np.array([r["grams"] for r in located])
    g=np.array([r["group"] for r in located])
    for name,values in choices.items():
        metrics[name]=error_stats(y,np.asarray(values),g)
    write_json(EXTERNAL/"result.json",{"n":len(rows),"localized":len(located),"group_count":len({r["group"] for r in rows}),
        "covered":sum(r["covered"] for r in located),"unchanged_recipe":digest_file(OUT/"selection.json"),
        "metrics":metrics,"rows":rows,"protocol":digest_file(EXTERNAL/"protocol.json")})
    print("ECUSTFD LOCATED",len(located),"/",len(rows),"PAIRED", {k:v["mae"] for k,v in metrics.items()},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","evaluate"))
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage=="freeze":
        freeze()
    else:
        evaluate(args.device)
