"""Freeze weighed photo groups and extract the same plate-crop RGB embeddings for each source."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from audit_chinese_plate_transfer import SOURCE as FPB_SOURCE, weighed_photos
from foodcal.chinese_portions import CLIP_SHA, DINO_SHA, PlateLocator, encoder_tokens, plate_box, plate_image
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json


OUT = ROOT / "runs/multidomain_food_mass_v1"
CHINA = ROOT / "runs/chinese_portion_study_v1"
DFOOD = DATASET / "photos.json"
DFOOD_SPLITS = CHINA / "menu/splits.json"
FPB_SPLITS = CHINA / "public_transfer_fpb/protocol.json"
N5K = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
N5K_AUDIT = N5K.with_name("verification_strict_20261112.json")
RAW_DFOOD = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
LOCATOR = ROOT / "models/grounding-dino-tiny"
CLIP = ROOT / "models/chinese-clip-vit-base-patch16"
DINO = ROOT / "models/dinov2-small"
BASELINE = ROOT / "models/food_mass/best.pt"
ROLES = ("train", "development", "calibration", "held_out")
HPHOTO = "manifest.json"


def read(path):
    return json.loads(path.read_text())


def dfood_records():
    source = {r["id"]: r for r in read(DFOOD)}
    for role, ids in read(DFOOD_SPLITS).items():
        for identifier in ids:
            row = source[identifier]
            with np.load(CHINA/"features"/(identifier+".npz"), allow_pickle=False) as rec:
                file_sha = str(rec["source_sha"])
            yield {"key": "dfood_" + identifier, "domain": "dfood", "role": role,
                   "group": "dfood_" + row["patient_group"], "grams": row["grams"],
                   "path": str((RAW_DFOOD/(identifier+".png")).relative_to(ROOT)), "sha256": file_sha}


def fpb_records():
    old = read(FPB_SPLITS)
    if old["source_sha256"] != digest_file(FPB_SOURCE):
        raise ValueError("FPB source changed since the prior audit")
    # Select a development subset from the historic training group only. The older FPB
    # validation and test groups have already been scored by unrelated published models.
    for split in ("train","val","test"):
        photos, _ = weighed_photos(split)
        if split != "train" and photos != old[{"val":"validation","test":"test"}[split]]:
            raise ValueError("FPB held-back groups differ from the published comparison")
        for row in photos:
            group = row["group"]
            if split == "train":
                group_fraction = int(sha256(("fpb-mass-dev-v1:"+group).encode()).hexdigest()[:16],16) / 2**64
                role = "development" if group_fraction < .2 else "train"
            else:
                role = "calibration" if split == "val" else "held_out"
            yield {"key": "fpb_" + Path(row["photo"]).stem, "domain": "fpb", "role": role, "group": group,
                   "grams": row["total"],"path": row["photo"], "sha256": row["sha256"]}


def n5k_records():
    with N5K.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["split"] == "test") != (row["official_split"] == "test"):
                raise ValueError("Nutrition5k official test partition changed")
            role = {"train":"train","val":"development","test":"held_out"}[row["split"]]
            if role == "development":
                # Two disjoint partitions of the project's official-train-derived validation.
                group_hash = sha256(("n5k-mass-cal-v1:"+row["group_id"]).encode()).hexdigest()
                if int(group_hash[:16],16) / 2**64 < .4:
                    role = "calibration"
            yield {"key":"n5k_" + row["dish_id"],"domain":"n5k","role":role,"group":"n5k_"+row["group_id"],
                   "path":row["image_path"],"grams":float(row["total_mass_grams"]),"sha256":row["sha256"]}


def rgb_and_hash(row):
    raw = (ROOT/row["path"]).read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Changed source photo: " + row["key"])
    with Image.open(BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def protocol():
    return {"implementation_sha256":digest_file(Path(__file__)),
            "sources":{str(p.relative_to(ROOT)):digest_file(p) for p in (DFOOD,DFOOD_SPLITS,FPB_SOURCE,FPB_SPLITS,N5K,N5K_AUDIT)},
            "models":{str(p.relative_to(ROOT)):digest_file(p) for p in
                      (DINO/"model.safetensors",CLIP/"pytorch_model.bin",LOCATOR/"model.safetensors",BASELINE,
                       ROOT/"foodcal/chinese_portions.py",ROOT/"foodcal/detection.py")},
            "study":"Frozen collection groups. Use DFood-TJ original split. FPB dev is a group hash slice of its original train; original val is calibration, original test is held_out. Nutrition5k original official test is held out; the existing official-train-derived validation is subdivided by capture group hash for calibration.",
            "images":"Verify every photo SHA-256. Group source partitions remain fixed, and exact files or visually near-identical 64-bit grayscale dHash distance <= 5 are removed across roles, prioritizing held-out, calibration, development, training in that order. Images from separate datasets may represent different camera setups; this sample is not representative of customer photography.",
            "features":"Use the same frozen automatic plate-or-bowl locator, ellipse cutout, image normalization and DINOv2-Small/Chinese-CLIP visual backbone across all sources. Reuse frozen DFood crops from the previous run. Suppress visible backgrounds containing scales, rulers and capture rig marks where the mask excludes them. Report withheld photos separately."}


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    current = protocol()
    protocol_path = OUT/"source_protocol.json"
    dest = OUT/HPHOTO
    if dest.exists() or protocol_path.exists():
        raise FileExistsError("Source study is already frozen")
    if current["models"]["models/dinov2-small/model.safetensors"] != DINO_SHA or current["models"]["models/chinese-clip-vit-base-patch16/pytorch_model.bin"] != CLIP_SHA:
        raise ValueError("Visual encoder weights did not match the prior DFood study")
    records = sorted([*dfood_records(),*fpb_records(),*n5k_records()],
                     key=lambda row: (-ROLES.index(row["role"]), row["domain"],row["key"]))
    groups = defaultdict(set)
    for row in records:
        groups[row["group"]].add(row["role"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("A physical collection group crosses partitions")
    exact, kept, drops = {}, [], []
    fingerprints = defaultdict(list)
    for row in records:
        if not np.isfinite(row["grams"]) or row["grams"] <= 0:
            raise ValueError("Invalid measured mass")
        val = difference_hash(rgb_and_hash(row))
        key, role, domain = row["key"], row["role"], row["domain"]
        conflict = exact.get(row["sha256"])
        if conflict is None:
            earlier = (p for tr, values in fingerprints.items() if tr != role for p in values)
            conflict = next((other for h,other in earlier if (h^val).bit_count()<=5),None)
        if conflict:
            drops.append({"key":key,"sha256":row["sha256"],"reason":"exact_sha_or_cross_role_near_image",
                          "retained":conflict,"domain":domain,"role":role})
        else:
            exact[row["sha256"]] = key
            fingerprints[role].append((val,key))
            kept.append(row)
    if len({r["key"] for r in records}) != len(records):
        raise ValueError("Duplicate photo identifiers")
    current.update({"manifest_size":len(kept),"drops":len(drops)})
    write_json(dest,kept)
    write_json(OUT/"image_drops.json",drops)
    current["manifest_sha256"] = digest_file(dest)
    write_json(protocol_path,current)
    print(dict(Counter(f"{r['domain']}/{r['role']}" for r in kept)),"dropped:",len(drops),flush=True)


def feature_path(row):
    if row["domain"] == "dfood":
        return CHINA/"features"/(row["key"].removeprefix("dfood_")+".npz")
    return OUT/"features"/(row["key"]+".npz")


def check_protocol():
    lock = read(OUT/"source_protocol.json")
    if lock["manifest_sha256"] != digest_file(OUT/HPHOTO):
        raise ValueError("Photo list changed after freezing")
    current = protocol()
    if any(lock[key] != value for key,value in current.items()):
        raise ValueError("Source/extraction code changed after freezing")
    return read(OUT/HPHOTO)


def extract(device, domain, roles):
    from transformers import ChineseCLIPModel, Dinov2Model
    model_paths = {"clip":(ChineseCLIPModel,CLIP),"dino":(Dinov2Model,DINO)}
    source = [r for r in check_protocol() if r["domain"] == domain and (roles == "all" or r["role"] in ROLES[:2])]
    if domain == "dfood":
        raise ValueError("DFood uses the existing frozen plate-crop cache")
    files = OUT/"features"
    files.mkdir(exist_ok=True)
    queue = [r for r in source if not feature_path(r).exists()]
    if not queue:
        print("All requested feature files already exist",flush=True)
        return
    detector = PlateLocator(model_dir=LOCATOR, device=device)
    encoders = {name: cls.from_pretrained(path,local_files_only=True).to(device).eval()
                for name,(cls,path) in model_paths.items()}
    reference,_ = load_mass_checkpoint(BASELINE,device)
    transform = mass_transform()
    with torch.inference_mode():
        for start in range(0,len(queue),8):
            rows = queue[start:start+8]
            images = [rgb_and_hash(row) for row in rows]
            boxes = [plate_box(image,detector) for image in images]
            eligible = [i for i,box in enumerate(boxes) if box is not None]
            old = reference(torch.stack([transform(im) for im in images]).to(device)).cpu().numpy()
            feats = {i:{} for i in range(len(rows))}
            if eligible:
                plate_views = [plate_image(images[i],boxes[i]) for i in eligible]
                for name,model in encoders.items():
                    encoded = encoder_tokens(model,plate_views,name).cpu().numpy()
                    if not np.isfinite(encoded).all():
                        raise ValueError("Nonfinite visual outputs")
                    for i,feature in zip(eligible,encoded,strict=True):
                        feats[i][name] = feature.astype(np.float16)
            for i, row in enumerate(rows):
                path = feature_path(row)
                temp = path.with_suffix(".partial.npz")
                np.savez(temp, source_sha=row["sha256"], plate=np.array(boxes[i] or [],np.float32),
                         deployed_total=old[i], **feats[i])
                temp.replace(path)
            if start % 80 == 0:
                print(domain, min(start+8,len(queue)), "/", len(queue), "locations in latest batch",len(eligible),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","extract"))
    parser.add_argument("--domain",choices=("fpb","n5k"))
    parser.add_argument("--role",choices=("development","all"),default="all")
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        setup()
    elif args.domain:
        extract(args.device,args.domain,args.role)
    else:
        parser.error("--domain is required for extraction")
