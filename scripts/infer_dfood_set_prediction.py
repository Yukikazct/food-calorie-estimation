"""Run the fixed set-prediction head on one original RGB meal photograph."""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.chinese_portions import PlateLocator, plate_box
from infer_dfood_region_bags import (LOCATOR, DOI, OPTIONS, DINO, WEIGHTS, OUT as PRIOR, encode, prep_plate,
                                    possible_lcd, masked_crop, regions)
from prepare_named_rgb_mass import digest, read
from study_dfood_set_prediction import OUTPUT, estimate


class PlateFeatures:
    def __init__(self):
        os.environ.setdefault("YOLO_CONFIG_DIR",str(PRIOR/"ultralytics_config"))
        os.environ["YOLO_AUTOINSTALL"]="false"
        from ultralytics import YOLO
        spec=read(PRIOR/"model.json")
        if any(digest(ROOT/p)!=h for p,h in spec["sha256"].items()):
            raise ValueError("A released RGB model or gallery changed")
        self.detector=YOLO(str(WEIGHTS))
        self.encoder=AutoModel.from_pretrained(DINO,local_files_only=True).eval()
        self.locator=PlateLocator(model_dir=LOCATOR,device="cpu")

    @torch.inference_mode()
    def extract(self, image):
        box=plate_box(image,self.locator)
        if box is None:
            return None
        plate,ellipse,bounds=prep_plate(image,box)
        detected=self.detector.predict([plate],device="cpu",rect=False,**OPTIONS)[0]
        screen=possible_lcd(plate)
        whole_image=Image.fromarray(np.where(screen[:,:,None],(122,117,106),np.asarray(plate)).astype(np.uint8))
        whole=encode(self.encoder,[whole_image])
        views=[]
        for mask in regions(detected,ellipse,bounds)[1]:
            clean=mask&~screen
            if clean.sum()<32 or clean.sum()<.95*mask.sum():
                continue
            y,x=np.nonzero(clean)
            views.append(masked_crop(plate,clean,[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]))
        values=torch.zeros((1,max(1,len(views)),384))
        visible=torch.zeros(values.shape[:2],dtype=torch.bool)
        for j in range(0,len(views),12):
            features=encode(self.encoder,views[j:j+12])
            values[0,j:j+len(features)]=features
            visible[0,j:j+len(features)]=True
        return box,values,visible,whole


def run(path, out, encoder):
    with Image.open(path) as raw:
        image=ImageOps.exif_transpose(raw).convert("RGB")
    features=encoder.extract(image)
    result={"input_sha256":digest(path),"located":features is not None,"candidates":[],"confirmation_required":True,
            "estimated_kcal_preview":None,"nutrition_source":DOI}
    if features is None:
        return result
    box,regions_,mask,whole=features
    codes,weights,_,scores,threshold=estimate(out,regions_,mask,whole)
    menu={r["id"]:r for r in read(PRIOR/"menu.json")}
    dishes=[]
    for idx in np.argsort(-scores[0],kind="stable"):
        if scores[0,idx]<threshold:
            break
        code=int(codes[idx])
        mass=float(weights[0,idx]); density=menu[code]["kcal_per_100g"]
        dishes.append({"food_id":code,"name":menu[code]["name"],"score":float(scores[0,idx]),
                       "estimated_g":mass,"kcal_per_100g":density,"estimated_kcal_preview":mass*density/100,
                       "requires_confirmation":True})
    return result | {"candidates":dishes,"plate_box":box,"automatic_regions":int(mask.sum()),
                     "estimated_kcal_preview":sum(r["estimated_kcal_preview"] for r in dishes) if dishes else None}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("--model",type=Path,default=OUTPUT)
    args=cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    print(json.dumps(run(args.image,args.model,PlateFeatures()),ensure_ascii=False,indent=2))
