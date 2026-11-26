"""Build training-only single-dish crops and four-dish RGB mosaics from weighed DFood photographs."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.context_mass import letterbox_tensor
from evaluate_dfood_region_bags_calibration import CACHE, CHECKED_TABLE, RAW, COMPONENTS, SPLITS, MEALS, digest
from extract_dfood_region_identity_features import OUT as FEATURES
from extract_dfood_nonrice_auto_rois import plate_source
from prepare_dishseg_pilot import difference_hash
from prepare_named_rgb_mass import DINO, MENU, OUT as NAMED, read, write_new
from study_dfood_adapted_mask_portions import OPTIONS, WEIGHTS
from study_dfood_region_height_texture import possible_lcd
from study_flic_portion_depth import masked_crop

OUT = ROOT / "runs/dfood_single_dish_views_v1"
CAL = ROOT / "runs/dfood_region_bags_calibration_v1/worklist.json"
PHOTO_LOCK = ROOT / "runs/chinese_portion_study_v1/feature_protocol.json"
SEED = 26112615


def identities():
    benchmark = {r["photo"]: r for r in read(FEATURES/"auto_plan.json") + read(CAL)}
    fingerprints = []
    for p, r in benchmark.items():
        img = RAW / (p+".png")
        if digest(img) != r["image_sha256"]:
            raise ValueError("Changed comparison image")
        bits, cropped = hashes(r)
        fingerprints.append((r["group"], bits, cropped))
    return fingerprints


def hashes(row):
    with Image.open(RAW/(row["photo"]+".png")) as src:
        bits = difference_hash(ImageOps.exif_transpose(src).convert("RGB"))
    plate = plate_source(row)[0]
    screen = possible_lcd(plate)
    pixels = np.where(screen[:,:,None], (122,117,106), np.asarray(plate)).astype(np.uint8)
    return bits, difference_hash(Image.fromarray(pixels))


def allowed_table_rows(wanted):
    contents = CHECKED_TABLE.read_bytes()
    if hashlib.sha256(contents).hexdigest() != read(PHOTO_LOCK)["photos_sha256"]:
        raise ValueError("Changed release of the original weighed photo table")
    for match in re.finditer(rb'(?m)^  \{\n    "id": "(\d{6})",', contents):
        if match[1].decode() in wanted:
            end = contents.index(b'\n  }', match.end()) + 4
            yield json.loads(contents[match.start():end])


def freeze():
    split = read(SPLITS)
    train = read(NAMED/"dfood/train.json")
    if digest(NAMED/"dfood/train.json") != read(NAMED/"dfood/protocol.json")["train_sha256"]:
        raise ValueError("Training membership changed")
    roles = {p:k for k,ids in split.items() for p in ids}
    meals = read(MEALS)
    groups = {r["group"] for r in train}
    features = read(FEATURES/"protocol.json")["inputs_sha256"]
    if digest(DINO/"model.safetensors") != features[str((DINO/"model.safetensors").relative_to(ROOT))]:
        raise ValueError("DINO descriptor version changed")
    components = {}
    for component, members in read(COMPONENTS).items():
        if {roles.get(p) for p in members} == {"train"} and len({meals.get(p, "").split("-")[0] for p in members}) == 1:
            components.update({p:component for p in members})
    reference = identities()
    candidates = []
    excluded = Counter()
    for row in allowed_table_rows(set(components)):
        p, person = row["id"], row["patient_group"]
        if person not in groups or len(row["portions"]) != 1 or row["raw_rows"] != 1:
            continue
        target, = row["portions"]
        if target["grams"] != row["grams"] or not 0 < target["grams"] <= 5000 or meals[p].split("-")[0] != person:
            raise ValueError("Invalid single-dish supervision")
        cached = CACHE / (p + ".npz")
        if not cached.exists():
            excluded["no_plate_cache"] += 1
            continue
        with np.load(cached, allow_pickle=False) as feat:
            if "plate" not in feat.files:
                excluded["plate_not_located"] += 1
                continue
            box = feat["plate"].tolist()
            sha = str(feat["source_sha"])
        if digest(RAW/(p+".png")) != sha:
            raise ValueError("Single-dish training pixels changed")
        item = {"photo":p, "group":person, "meal":meals[p], "component":components[p], "plate_bbox":box,
                "image_sha256":sha, "food_id":target["food_id"], "grams":target["grams"]}
        b,c = hashes(item)
        if any(g != person and min((b ^ x).bit_count(), (c ^ y).bit_count()) <= 5 for g,x,y in reference):
            excluded["near_other_person_in_existing_cohorts"] += 1
            continue
        candidates.append(dict(item, raw_dhash=b, plate_dhash=c))
    rows = []
    seen = set()
    for r in sorted(candidates,key=lambda r:r["photo"]):
        b,c = r["raw_dhash"],r["plate_dhash"]
        if any(s["group"] != r["group"] and min((b ^ s["raw_dhash"]).bit_count(), (c ^ s["plate_dhash"]).bit_count()) <= 5 for s in candidates):
            excluded["near_additional_other_person"] += 1
            continue
        keys = {r["image_sha256"], ("meal",r["meal"],r["food_id"]), ("component",r["component"])}
        if seen & keys:
            excluded["repeat_capture_of_single_portion"] += 1
            continue
        seen.update(keys)
        rows.append(r)
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"singleton_train.json", rows)
    deps = (Path(__file__), NAMED/"dfood/train.json", NAMED/"dfood/protocol.json", FEATURES/"protocol.json",
            WEIGHTS, DINO/"model.safetensors", PHOTO_LOCK, SPLITS, COMPONENTS, MEALS, CAL, MENU)
    write_new(OUT/"protocol.json",{"source": "https://openaccess.thecvf.com/content/ICCV2021/html/Zhang_MosaicOS_A_Simple_and_Effective_Use_of_Object-Centric_Images_for_ICCV_2021_paper.html",
        "scope":"Only original training people and single-source, one-dish photos. Use an automatically proposed main food foreground "
        "from each single-dish plate; the crop is weak supervision. Build auxiliary 2x2 RGB mosaics from four distinct training "
        "people and dish IDs. Every fold's mosaic pool excludes all its validation people. No invented weight is used as a target. "
        "Net comparisons and all metrics on original mixed meals are specified independently. Reused development and calibration "
        "photos can only exclude visual duplicates. Do not use final images for any selection.",
        "rows":len(rows),"people":len({r["group"] for r in rows}),"dishes":len({r["food_id"] for r in rows}),
        "excluded":dict(excluded), "seed":SEED,"mosaics_per_fold":384,"mosaics_full_fit":512,
        "source_digests":{str(p.relative_to(ROOT)):digest(p) for p in deps},"plan_hash":digest(OUT/"singleton_train.json")})
    print("single-dish photos",len(rows),dict(excluded),flush=True)


def crop_food(im, ellipse, det):
    if det.masks is None:
        return None
    mask_data = det.masks.data.cpu().numpy().astype(bool)
    score = det.boxes.conf.cpu().numpy()
    screen = possible_lcd(im)
    choices = []
    for i, raw in enumerate(mask_data):
        mask = raw & ellipse
        count = int(mask.sum())
        area = count / ellipse.sum()
        if not .012 <= area <= .85 or count < .9*raw.sum() or (mask & screen).sum() > .05*count:
            continue
        clean = mask & ~screen
        y,x = np.nonzero(clean)
        box = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        if len(x)<32 or min(box[2]-box[0],box[3]-box[1])<8:
            continue
        choices.append((score[i]*np.sqrt(area), i, clean, box, float(area)))
    if not choices:
        return None
    _, i, mask, box, area = max(choices,key=lambda v:v[0])
    return masked_crop(im,mask,box),area,float(score[i])


@torch.inference_mode()
def extract():
    from transformers import AutoModel
    manifest = read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in manifest["source_digests"].items()) or digest(OUT/"singleton_train.json")!=manifest["plan_hash"]:
        raise ValueError("Training photo protocol changed")
    os.environ["YOLO_CONFIG_DIR"]=str(OUT/"ultralytics")
    os.environ["YOLO_AUTOINSTALL"]="false"
    from ultralytics import YOLO
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    encoder = AutoModel.from_pretrained(DINO,local_files_only=True).eval()
    segment = YOLO(str(WEIGHTS))
    rows = read(OUT/"singleton_train.json")
    views = []
    excluded = []
    vec = []
    thumbs = OUT/"crops"
    thumbs.mkdir(exist_ok=True)
    for pos in range(0,len(rows),6):
        pack = rows[pos:pos+6]
        plates = [plate_source(r) for r in pack]
        detects = segment.predict([x[0] for x in plates], device="cpu", **OPTIONS)
        tensors = []
        for r,(im,ell,_,_),det in zip(pack,plates,detects,strict=True):
            item = crop_food(im,ell,det)
            if item is None:
                excluded.append(r["photo"])
                continue
            visual,area,conf = item
            path = thumbs/(r["photo"]+".png")
            # The stored full-precision crop is used in training mosaics and can be visually audited.
            visual.save(path)
            views.append({**r,"area":area,"confidence":conf,"crop_sha256":digest(path)})
            tensors.append(letterbox_tensor(visual))
        if tensors:
            emb = normalize(encoder(pixel_values=torch.stack(tensors)).last_hidden_state[:,0],dim=-1)
            vec.append(emb.cpu().numpy().astype(np.float16))
        if pos%96==0:
            print("extracted",pos+len(pack),len(rows),flush=True)
    arrays=np.concatenate(vec)
    with (OUT/"single_vectors.npz").open("xb") as f:
        np.savez_compressed(f, vectors=arrays, photos=np.asarray([r["photo"] for r in views]))
    write_new(OUT/"single_views.json",views)
    write_new(OUT/"crop_receipt.json",{"accepted":len(views),"no_qualifying_proposal":excluded,"plan_hash":manifest["plan_hash"],
        "views_hash":digest(OUT/"single_views.json"),"embeddings_sha256":digest(OUT/"single_vectors.npz")})
    mosaic_features(encoder,views,manifest)


def mosaic_features(encoder, views, spec):
    train = read(NAMED/"dfood/train.json")
    folds = read(NAMED/"dfood/protocol.json")["folds"]
    short = []
    for r in views:
        with Image.open(OUT/"crops"/(r["photo"]+".png")) as src:
            short.append(ImageOps.pad(src.convert("RGB"),(112,112),method=Image.Resampling.BILINEAR,color=(114,114,114)))
    for group_num, held in enumerate(folds+[[]]):
        fit_people = {r["group"] for r in train if r["validation_group"] not in held}
        eligible = [i for i,r in enumerate(views) if r["group"] in fit_people]
        per_food = {}
        for i in eligible:
            per_food.setdefault(views[i]["food_id"],[]).append(i)
        meals,features = [],[]
        rng=np.random.default_rng(SEED+group_num)
        count=spec["mosaics_full_fit"] if not held else spec["mosaics_per_fold"]
        for offset in range(0,count,12):
            inputs=[]
            for _ in range(min(12,count-offset)):
                chosen=[]
                people=set()
                for code in rng.permutation(list(per_food)):
                    usable=[i for i in per_food[code] if views[i]["group"] not in people]
                    if usable:
                        idx=int(rng.choice(usable)); chosen.append(idx);people.add(views[idx]["group"])
                    if len(chosen)==4:
                        break
                if len(chosen)!=4:
                    raise ValueError("Could not construct disjoint four-dish training mosaic")
                tile=Image.new("RGB",(224,224))
                for j,i in enumerate(chosen):
                    tile.paste(short[i],((j%2)*112,(j//2)*112))
                inputs.append(letterbox_tensor(tile))
                meals.append(chosen)
            emb=normalize(encoder(pixel_values=torch.stack(inputs)).last_hidden_state[:,0],dim=-1)
            features.append(emb.cpu().numpy().astype(np.float16))
        with (OUT/f"mosaic_{group_num}.npz").open("xb") as f:
            np.savez_compressed(f, indices=np.array(meals), vectors=np.concatenate(features))
        print("mosaics",group_num,count,flush=True)
    write_new(OUT/"mosaic_receipt.json",{"crops":digest(OUT/"crop_receipt.json"),
        "fold_sha256":[digest(OUT/f"mosaic_{i}.npz") for i in range(len(folds)+1)]})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","extract"))
    (freeze if cli.parse_args().phase=="freeze" else extract)()
