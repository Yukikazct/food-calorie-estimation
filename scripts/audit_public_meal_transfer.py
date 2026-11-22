"""Check a fixed published whole-meal model on disjoint, weighed FPB collection groups."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from audit_chinese_plate_transfer import SOURCE, describe, weighed_photos
from benchmark_public_plate_weights import FOLD_HASHES, load_fold, normalized
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import STUDY, read

OUT = STUDY.parent / "public_transfer_fpb"


def plan():
    validation,dev_duplicates=weighed_photos("val")
    test,test_duplicates=weighed_photos("test")
    for key in ("group","sha256"):
        if {r[key] for r in validation} & {r[key] for r in test}:
            raise ValueError("FPB development and test overlap")
    source=read(STUDY.parent/"fpb_transfer/protocol.json")
    if source["photos"]!=validation or source["source_sha256"]!=digest_file(SOURCE):
        raise ValueError("The existing FPB validation set changed")
    return {"validation":validation,"test":test,"duplicate_images_removed":[dev_duplicates,test_duplicates],
            "implementation":digest_file(Path(__file__)),"forward":digest_file(Path(__file__).with_name("benchmark_public_plate_weights.py")),
            "source_sha256":digest_file(SOURCE),"folds":FOLD_HASHES,"goal":"RGB-only whole-meal mass including frames without a localizable plate. "
            "Keep five released Nutrition5k-only weights and preprocessing fixed; no FPB fine-tuning. Candidate must lower "
            "both per-image and physical-group-balanced MAE by >=10% vs current general whole-meal model on DFood-TJ development "
            "and FPB validation. Confirm on disjoint FPB test groups before even offering the general option. "
            "Evaluate release once; do not change thresholds or weights based on test."}


def gate(m,b):
    return all(m[key] <= .90*b[key] for key in ("mae","patient_mae"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","validation","test"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="plan":
        write_json(OUT/"protocol.json",plan())
        return
    protocol=read(OUT/"protocol.json")
    if (protocol["source_sha256"]!=digest_file(SOURCE) or protocol["implementation"]!=digest_file(Path(__file__))
            or protocol["forward"]!=digest_file(Path(__file__).with_name("benchmark_public_plate_weights.py"))):
        raise ValueError("Public total mass protocol changed")
    if args.stage=="test" and not (OUT/"validation.json").is_file():
        raise ValueError("Complete the fixed validation comparison first")
    rows=protocol[args.stage]
    maps=[]
    for fold in range(5):
        cache=OUT/(args.stage+f"_fold{fold}.json")
        if not cache.exists():
            model=load_fold(fold,"mps")
            values={}
            for r in rows:
                if digest_file(ROOT/r["photo"])!=r["sha256"]:
                    raise ValueError("Changed FPB photo")
                with Image.open(ROOT/r["photo"]) as im:
                    rgb=ImageOps.exif_transpose(im).convert("RGB")
                x=normalized(rgb,(448,336),Image.Resampling.BICUBIC).to("mps")
                values[r["sha256"]]=float(model(x).item())
            write_json(cache,values)
            del model
            torch.mps.empty_cache()
        maps.append(read(cache))
        print(args.stage, "fold",fold+1,"/ 5",flush=True)
    baseline,_=load_mass_checkpoint(ROOT/"models/food_mass/best.pt","mps")
    trans=mass_transform()
    for r in rows:
        with Image.open(ROOT/r["photo"]) as im:
            rgb=ImageOps.exif_transpose(im).convert("RGB")
        r["old"]=float(baseline(trans(rgb).unsqueeze(0).to("mps")).item())
        r["public"]=float(np.clip(np.exp(np.mean([v[r["sha256"]] for v in maps])),10,1500))
    new,old=(describe(rows,"total",key) for key in ("public","old"))
    dev=read(STUDY.parent/"published/transfer_development_mps/result.json")["metrics"]
    dbase=read(STUDY.parent/"depth/development_metrics.json")["total_baselines"]["deployed"]
    passed=gate(new,old) and gate(dev,dbase)
    if args.stage=="test":
        passed=passed and read(OUT/"validation.json")["passed"]
    write_json(OUT/(args.stage+".json"),{"public":new,"original":old,"dfood_development":[dev,dbase],
               "passed":passed,"protocol":digest_file(OUT/"protocol.json"),"rows":rows})
    print(new,old,passed)


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
