"""Estimate grams on CPU from an RGB dish image and a supplied English ingredient name."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.clip_named_mass import (encode_names, file_digest, neighbors_for, normalize_name,
                                     predict_batch, scene_from_image)

DEFAULT=ROOT/"runs/clip_named_portions_v1"


def infer(image_path, ingredient, model_dir=DEFAULT):
    name=normalize_name(ingredient)
    spec=json.loads((model_dir/"model.json").read_text())
    path=model_dir/"model.npz"
    if file_digest(path)!=spec["model_sha256"] or file_digest(ROOT/"foodcal/clip_named_mass.py")!=spec["algorithm_sha256"]:
        raise ValueError("Deployable CPU weights or inference implementation changed.")
    with np.load(path,allow_pickle=False) as handle:
        model=dict(handle)
    known=np.flatnonzero(model["names"]==name)
    embedding=model["text"][known[0]] if len(known) else encode_names([name])[0]
    with Image.open(image_path) as raw:
        if raw.width*raw.height>20_000_000:
            raise ValueError("Use an image of at most 20 megapixels.")
        scene=scene_from_image(ImageOps.exif_transpose(raw).convert("RGB"))
    values=predict_batch(model,scene[None,:],[name],embedding[None,:],[(0,0)])
    ids,weights,cosine=neighbors_for(name,embedding,model)
    return {"name":name,"training_name":bool(len(known)),"known_present_is_input":True,
            "grams_estimate":float(values["fixed_blend"][0]),"mass_source":"experimental_named_rgb_clip_dino",
            "confirmed":False,"device":"cpu","model_sha256":spec["model_sha256"],
            "neighbors":[{"training_name":str(model["names"][i]),"text_cosine":float(c),"weight":float(w)}
                         for i,c,w in zip(ids,cosine,weights,strict=True)],
            "note":"Only supply an ingredient known to be present. The nearest training names are semantic analogies. "
                   "The estimate is an experimental reference requiring portion review."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--model-dir",type=Path,default=DEFAULT)
    args=parser.parse_args()
    torch.set_num_threads(2)
    try:
        output=infer(args.image,args.name,args.model_dir)
    except (OSError,ValueError,RuntimeError) as error:
        parser.exit(2,f"{error}\n")
    print(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
