"""Replay the published DPF graph and its own RGB-D transforms for all 48 untouched Café 2 plates."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from evaluate_dpf_food_mass import DEPTH, FILES, WEIGHTS, author_module, digest, normalized_depth
from prepare_named_rgb_mass import read, write_new

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/nutrition5k_cafe2_native_meal_v1"


@torch.inference_mode()
def main():
    if os.environ.get("OMP_NUM_THREADS") != "2":
        raise ValueError("Replay with OMP_NUM_THREADS=2")
    torch.set_num_threads(2)
    expected = read(OUT / "dpf_lock.json")
    path = OUT / "dpf_predictions.jsonl"
    if expected["predictions_sha256"] != digest(path):
        raise ValueError("There is no valid original DPF prediction lock")
    for source,sha in FILES.items():
        if digest(source) != sha:
            raise ValueError(f"Author release checksum differs for {source}")
    native = author_module("nutrition5k_pkg/models/dpf_nutrition.py")
    transforms = author_module("nutrition5k_pkg/data/transforms.py")
    rgb_transform = transforms.get_dpf_rgb_transform()
    depth_transform = transforms.get_dpf_depth_transform()
    keys = ("calories","mass","fat","carb","protein")
    model = native.DPFNutritionNet(list(keys),pretrained=False)
    weights = torch.load(WEIGHTS,map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(weights,strict=True)
    model.eval()
    depth = AutoModelForDepthEstimation.from_pretrained(DEPTH,local_files_only=True).eval()
    processor = AutoImageProcessor.from_pretrained(DEPTH,local_files_only=True,use_fast=False)
    predicted = {r["photo"]:r for s in path.read_text().splitlines() if (r:=json.loads(s))}
    rows = []
    for image in read(OUT/"input_images.json"):
        p = ROOT / image["path"]
        if digest(p) != image["image_sha256"]:
            raise ValueError("Café2 source pixels changed")
        with Image.open(p) as disk:
            rgb = ImageOps.exif_transpose(disk).convert("RGB")
        data = processor(images=rgb,return_tensors="pt")
        result = processor.post_process_depth_estimation(depth(**data),target_sizes=[(rgb.height,rgb.width)])[0]
        output = model(rgb_transform(rgb)[None],depth_transform(normalized_depth(result))[None])
        reference = predicted[image["photo"]]
        diffs = {k:abs(float(output[k])-reference["native_heads"][k]) for k in keys}
        rows.append({"photo":image["photo"],"differences":diffs})
    maxima = {k:max(r["differences"][k] for r in rows) for k in keys}
    if max(maxima.values())>1.e-4:
        raise ValueError(f"Author transforms and application pipeline disagree: {maxima}")
    result = {"scope":"Independent original checkpoint, published network graph and author's own RGB/depth transforms; no meal labels loaded.",
              "samples":len(rows),"device":"cpu","torch_threads":torch.get_num_threads(),"max_abs_difference_by_head":maxima,
              "raw_lock_sha256":digest(OUT/"dpf_lock.json"),"author_files_sha256":{str(p.relative_to(ROOT)):h for p,h in FILES.items()},
              "rows":rows}
    receipt=OUT/"author_dpf_replay.json"
    if receipt.exists():
        if read(receipt)!=result:raise ValueError("The previous reference replay differs")
    else:
        write_new(receipt,result)
    print("Original DPF all-photo and five-head replay",maxima)


if __name__=="__main__":
    main()
