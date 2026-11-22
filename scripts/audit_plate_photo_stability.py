"""Measure how the frozen single-plate service responds to common RGB image changes."""
import argparse
import csv
import io
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from audit_chinese_plate_transfer import describe
from benchmark_foodmass_three_domain import OUT as FPB
from fetch_dfood_portion_images import RAW
from foodcal.chinese_plate import ChinesePlateEstimator
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import STUDY, read

OUT=ROOT/"runs/chinese_portion_study_v2/photo_stability"
DFOOD=STUDY.parent/"depth/held_out_predictions.csv"
MEALS=ROOT/"data/processed/chinese_plate_meals_v1/meals.json"
ARMS=("as_published","jpeg_800","right_angle","loose_frame")


def order(key):
    return sha256(("plate-sensitivity-20261122:"+key).encode()).hexdigest()


def freeze():
    meals=read(MEALS)
    unique={}
    with DFOOD.open() as f:
        for row in csv.DictReader(f):
            photo=row["photo"]
            unique[photo]=(row["anonymous_group"],float(row["actual_total"]))
    records=defaultdict(list)
    per_meal=set()
    for photo in sorted(unique,key=order):
        group,weight=unique[photo]
        if meals.get(photo) in per_meal or len(records[group])>=6:
            continue
        per_meal.add(meals.get(photo))
        path=RAW/"photos"/(photo+".png")
        records[group].append({"id":photo,"group":group,"total":weight,"sha256":digest_file(path),
                              "path":str(path.relative_to(ROOT))})
    groups=defaultdict(list)
    manifest=FPB/"external_manifest.json"
    for row in sorted(read(manifest)["photos"],key=lambda r:order(r["photo"])):
        if len(groups[row["group"]])<2:
            groups[row["group"]].append({"id":row["photo"],"group":row["group"],"total":row["actual"],
                                         "path":row["path"],"sha256":row["sha256"]})
    return {"df": [r for v in records.values() for r in v],
            "fpb":[r for v in groups.values() for r in v],
            "df_association":digest_file(MEALS),"fpb_manifest":digest_file(manifest),
            "implementation":digest_file(Path(__file__)),
            "published_checkpoint":digest_file(ROOT/"models/chinese-plate/config.json"),
            "description":"Diagnostic only. Hash-selected up to six DFood-TJ held-out meals per participant "
                "and two official FPB validation photos per independent group. No thresholds, accuracy claims on "
                "synthetic images, retraining, or model choice. The transforms preserve the actual meal and its known mass.",
            "arms":{"as_published":"full EXIF-oriented RGB", "jpeg_800":"limit longest edge to 800 pixels, "
                "encode JPEG quality 70 in memory","right_angle":"lossless pixel rotation 90 degrees",
                "loose_frame":"center unchanged RGB on neutral #ddd9d2 canvas with dimensions 140% of the source"}}


def transform(image,arm):
    if arm=="right_angle":
        return image.transpose(Image.Transpose.ROTATE_90)
    if arm=="jpeg_800":
        image=image.copy()
        image.thumbnail((800,800),Image.Resampling.LANCZOS)
        jpeg=io.BytesIO()
        image.save(jpeg,format="JPEG",quality=70)
        jpeg.seek(0)
        with Image.open(jpeg) as stored:
            return stored.convert("RGB")
    if arm=="loose_frame":
        result=Image.new("RGB",(round(1.4*image.width),round(1.4*image.height)),(221,217,210))
        result.paste(image,((result.width-image.width)//2,(result.height-image.height)//2))
        return result
    return image


def evaluate(rows):
    estimator=ChinesePlateEstimator(device="mps")
    if not estimator.info()["ready"]:
        raise ValueError("Published model is unavailable")
    for row in rows:
        path=ROOT/row["path"]
        if digest_file(path)!=row["sha256"]:
            raise ValueError("Photograph content changed")
        with Image.open(path) as img:
            image=ImageOps.exif_transpose(img).convert("RGB")
        for arm in ARMS:
            value=estimator.predict(transform(image,arm))["total"]
            row[arm]=value["grams"] if value else None
    base=ARMS[0]
    summary={}
    for arm in ARMS:
        paired=[r for r in rows if r[arm] is not None and r[base] is not None]
        delta=[abs(r[arm]-r[base]) for r in paired]
        summary[arm]={"located":sum(r[arm] is not None for r in rows),
                      "dropped":sum(r[base] is not None and r[arm] is None for r in rows),
                      "paired":len(paired),"paired_original":describe(paired,"total",base),
                      "paired_transformed":describe(paired,"total",arm),
                      "median_absolute_change":float(np.median(delta)) if delta else None,
                      "p90_absolute_change":float(np.quantile(delta,.9)) if delta else None}
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","df","fpb"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=OUT/"protocol.json"
    if args.stage=="freeze":
        proposal=freeze()
        write_json(protocol,proposal)
        print({name:len(proposal[name]) for name in ("df","fpb")})
    else:
        record=read(protocol)
        if record!=freeze():
            raise ValueError("Image diagnostic protocol has changed")
        rows=record[args.stage]
        result=evaluate(rows)
        write_json(OUT/(args.stage+".json"),{"summary":result,"rows":rows,"protocol_sha256":digest_file(protocol)})
        print(result)


if __name__=="__main__":
    torch.set_num_threads(4)
    main()
