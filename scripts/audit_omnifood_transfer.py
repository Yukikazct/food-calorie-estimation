"""Compare the authors' fixed OmniFood mass head on both FPB group splits."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from PIL import Image, ImageOps

from audit_chinese_plate_transfer import describe
from audit_public_meal_transfer import OUT as FPB, gate
from benchmark_public_plate_weights import OmniFood
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import STUDY, read

OUT=STUDY.parent/"published/omni_fpb"


def run(stage):
    OUT.mkdir(exist_ok=True)
    plan={"fpb_protocol":digest_file(FPB/"protocol.json"),"forward":digest_file(Path(__file__).with_name("benchmark_public_plate_weights.py")),
          "implementation":digest_file(Path(__file__)),
          "gate":"Fixed published Chinese model evaluated against the same original general Nutrition5k service and all weighed frames. "
                 "Require >=10% lower per-image and group-balanced MAE on both DFood-TJ development and FPB validation, then FPB test. "
                 "No threshold selection, FPB calibration, cropping or side information."}
    if stage=="validation":
        write_json(OUT/"protocol.json",plan)
    elif read(OUT/"protocol.json")!=plan or not (OUT/"validation.json").is_file():
        raise ValueError("Missing original OmniFood validation comparison")
    rows=read(FPB/"protocol.json")[stage]
    with TemporaryDirectory() as package:
        model=OmniFood("mps",Path(package))
        for i,row in enumerate(rows):
            path=ROOT/row["photo"]
            if digest_file(path)!=row["sha256"]:
                raise ValueError("Changed photo")
            with Image.open(path) as im:
                row["omni"]=model(ImageOps.exif_transpose(im).convert("RGB"))
            if (i+1)%50==0:
                print(stage,i+1,"/",len(rows),flush=True)
    # Baseline has the very same photo/frame weights, with no changes to its preprocessing.
    baseline=read(FPB/(stage+".json"))
    for row,old in zip(rows,baseline["rows"],strict=True):
        if old["sha256"]!=row["sha256"] or old["total"]!=row["total"]:
            raise ValueError("Unpaired FPB baseline")
        row["old"]=old["old"]
    new=describe(rows,"total","omni")
    old=describe(rows,"total","old")
    development=read(STUDY.parent/"published/omni_development_mps/result.json")["metrics"]
    passed=gate(new,old) and gate(development,baseline["dfood_development"][1])
    if stage=="test":
        passed=passed and read(OUT/"validation.json")["passed"]
    write_json(OUT/(stage+".json"),{"model":new,"original":old,"passed":passed,"rows":rows,"protocol":digest_file(OUT/"protocol.json")})
    print(new,old,passed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validation","test"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        run(args.stage)
