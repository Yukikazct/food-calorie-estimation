"""Compare fixed public and local estimators on the same verified FPB camera frames."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import torch

from audit_chinese_plate_transfer import describe
from benchmark_foodmass_three_domain import OUT as EXTERNAL
from benchmark_public_plate_weights import FOLD_HASHES, OmniFood, load_fold, normalized
from foodcal.chinese_plate import ChinesePlateEstimator
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import STUDY, read

OUT=EXTERNAL/"baselines"
ASSESSMENTS=("plate","nutrition5k","transfer","omnifood8k")


def images(rows):
    for row in rows:
        path=ROOT/row["path"]
        if digest_file(path)!=row["sha256"]:
            raise ValueError("Frame hash differs from the manifest")
        with Image.open(path) as img:
            yield row,ImageOps.exif_transpose(img).convert("RGB")


def evaluate(arm, rows):
    trans=mass_transform()
    if arm=="nutrition5k":
        baseline,_=load_mass_checkpoint(ROOT/"models/food_mass/best.pt","mps")
        return {r["photo"]:float(baseline(trans(im).unsqueeze(0).to("mps")).item()) for r,im in images(rows)}
    if arm=="plate":
        plate=ChinesePlateEstimator(device="mps")
        results={}
        for r,im in images(rows):
            found=plate.predict(im)
            results[r["photo"]]=found["total"]["grams"] if found["total"] else None
        return results
    if arm=="omnifood8k":
        with TemporaryDirectory() as tmp:
            baseline=OmniFood("mps",Path(tmp))
            return {r["photo"]:baseline(im) for r,im in images(rows)}
    folds=[]
    for fold in range(len(FOLD_HASHES)):
        baseline=load_fold(fold,"mps")
        entries={}
        for r,im in images(rows):
            x=normalized(im,(448,336),Image.Resampling.BICUBIC).to("mps")
            entries[r["photo"]]=float(baseline(x).item())
        folds.append(entries)
        del baseline
        torch.mps.empty_cache()
    return {r["photo"]:float(np.clip(np.exp(np.mean([f[r["photo"]] for f in folds])),10,1500)) for r in rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=(*ASSESSMENTS,"summary"))
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest=EXTERNAL/"external_manifest.json"
    rows=read(manifest)["photos"]
    seal={"source":digest_file(manifest),"script":digest_file(Path(__file__)),
          "forward":digest_file(Path(__file__).with_name("benchmark_public_plate_weights.py")),
          "plate_config":digest_file(ROOT/"models/chinese-plate/config.json"),
          "nutrition5k_weights":digest_file(ROOT/"models/food_mass/best.pt")}
    if args.arm!="summary":
        results=evaluate(args.arm,rows)
        if any(value is not None and not math.isfinite(value) for value in results.values()):
            raise ValueError("Non-finite baseline output")
        write_json(OUT/(args.arm+".json"),{"predictions":results,"protocol":seal})
        return
    for arm in ASSESSMENTS:
        record=read(OUT/(arm+".json"))
        if record["protocol"]!=seal:
            raise ValueError("Baseline protocols changed")
        for r in rows:
            r[arm]=record["predictions"][r["photo"]]
    three=read(EXTERNAL/"external.json")
    protocol=EXTERNAL/"external_protocol.json"
    if three["protocol_sha256"]!=digest_file(protocol) or read(protocol)["photos"]!=read(manifest)["photos"]:
        raise ValueError("Changed three-domain output or inputs")
    for r,a in zip(rows,three["rows"],strict=True):
        if a["sha256"]!=r["sha256"] or a["actual"]!=r["actual"]:
            raise ValueError("Unpaired official baseline")
        r["three_domain"]=a["estimated_grams"]
    frames=[{**r,"total":r["actual"]} for r in rows]
    located=[r for r in frames if r["plate"] is not None]
    arms=(*ASSESSMENTS,"three_domain")
    report={"photos":len(frames),"groups":len({r["group"] for r in frames}),"located":len(located),
            "all":{arm:describe(frames,"total",arm) for arm in arms if arm!="plate"},
            "paired_on_located":{arm:describe(located,"total",arm) for arm in arms},"rows":frames}
    write_json(OUT/"comparison.json",report)
    print({key:value for key,value in report.items() if key!="rows"})


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
