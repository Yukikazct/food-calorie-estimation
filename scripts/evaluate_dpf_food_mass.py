"""Evaluate the released CalBro DPF model against weighed RGB meals on this Mac."""
import argparse
import csv
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
import time

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/direct_mass_models_v1/external"
SOURCE = BASE / "dpf-src"
WEIGHTS = BASE / "T0MYYY--dpf-nutrition/dpf_nutrition_food2k.pt"
DEPTH = ROOT / "models/depth-anything-v2-small"
STUDY = ROOT / "runs/chinese_portion_study_v1/menu"
PREVIOUS = ROOT / "runs/chinese_portion_study_v2/foodmass_three_domain"
RAW = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
FILES = {
    WEIGHTS: "609fe5230c153be4143b83fbc476e7d1b864743772993aad8955abb4623a6b67",
    SOURCE / "nutrition5k_pkg/models/dpf_nutrition.py": "f58fdb7d2bec2e489d20c9054d7f160434bf483e20a4e3ace3ce185663a34cc5",
    SOURCE / "nutrition5k_pkg/data/transforms.py": "c98af743221e9ac6812a8e88055b3fb33382d7a72ec92ad5c2f0c044e644a04a",
    SOURCE / "scripts/generate_dpf_depth_cache.py": "8780dc0af74c9742cbef69973cac35bedb07ae708938646577e14c5373577272",
    DEPTH / "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def author_module(file):
    path = SOURCE / file
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalized_depth(result):
    # The author's cache builder explicitly passes mode I;16. Pillow 13 infers
    # that same mode from uint16 and rejects the formerly accepted argument.
    values = result["predicted_depth"].detach().float().cpu().numpy().squeeze()
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    values = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
    return Image.fromarray(np.clip(values * 65535.0, 0, 65535).astype(np.uint16))


def inputs():
    output = []
    photos = {r["id"]: r for r in read(ROOT / "data/processed/chinese_portions_v2/photos.json")}
    with (STUDY / "development_predictions.csv").open() as stream:
        rows = {r["photo"]: r for r in csv.DictReader(stream)}
    previous = {r["photo"]: r["estimated_grams"] for r in read(PREVIOUS / "development.json")["rows"]}
    for photo in read(STUDY / "splits.json")["development"]:
        row = rows[photo]
        assert photos[photo]["grams"] == float(row["actual_total"])
        path = RAW / (photo + ".png")
        output.append({"photo": photo, "path": str(path.relative_to(ROOT)), "sha256": digest(path),
                       "dataset": "DFood-TJ development", "group": row["anonymous_group"], "actual": float(row["actual_total"]),
                       "plate": float(row["estimated_total"]), "nutrition5k": float(row["existing_total"]),
                       "three_domain": previous[photo]})
    for row in read(PREVIOUS / "baselines/comparison.json")["rows"]:
        assert digest(ROOT / row["path"]) == row["sha256"] and row["actual"] == row["total"]
        output.append({**{k: row[k] for k in ("photo","group","actual","path","sha256","plate","nutrition5k","three_domain")},
                       "dataset": "FPB external"})
    return output


def statistics(rows, key):
    values = [(r[key] - r["actual"], r["group"]) for r in rows if r.get(key) is not None]
    if not values:
        return {"n": 0}
    errors = [abs(e) for e, _ in values]
    grouped = defaultdict(list)
    for e, g in values:
        grouped[g].append(abs(e))
    return {"n":len(errors), "groups":len(grouped), "mae":mean(errors), "median_absolute_error":median(errors),
            "group_balanced_mae":mean(mean(v) for v in grouped.values()), "bias":mean(e for e,_ in values),
            "p90_absolute_error":float(np.quantile(errors, .9))}


def assess(rows, column):
    result = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset]
        paired = [r for r in group if r["plate"] is not None]
        measures = (column,"plate","nutrition5k","three_domain")
        result[dataset] = {"all_photos": {k:statistics(group,k) for k in measures},
                           "same_located_photos": {k:statistics(paired,k) for k in measures},
                           "nonpositive_predictions":sum(r[column] <= 0 for r in group)}
    return result


def build_predictor(device):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    for path, expected in FILES.items():
        if digest(path) != expected:
            raise ValueError("Unexpected artifact revision: " + str(path))
    model_module = author_module("nutrition5k_pkg/models/dpf_nutrition.py")
    transforms = author_module("nutrition5k_pkg/data/transforms.py")
    rgb_tf, depth_tf = transforms.get_dpf_rgb_transform(), transforms.get_dpf_depth_transform()
    scale = model_module.DPFNutritionNet(["calories","mass","fat","carb","protein"],pretrained=False)
    state = torch.load(WEIGHTS,map_location="cpu",weights_only=True,mmap=True)
    scale.load_state_dict(state,strict=True)
    scale.eval().to(device)
    processor = AutoImageProcessor.from_pretrained(DEPTH,local_files_only=True,use_fast=False)
    depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH,local_files_only=True).eval().to(device)
    def predict(rgb):
        inp = processor(images=rgb,return_tensors="pt").to(device)
        depth = depth_model(**inp)
        depth = processor.post_process_depth_estimation(depth,target_sizes=[(rgb.height,rgb.width)])[0]
        prediction = scale(rgb_tf(rgb)[None].to(device), depth_tf(normalized_depth(depth))[None].to(device))
        return float(prediction["mass"].item())
    return predict, len(state)


def run(output, device):
    photos = inputs()
    protocol = {"model": "T0MYYY/dpf-nutrition", "revision": "05850dd44c18c12e2af4bfd7ff17e570164ea098",
                "code_revision":"ed37fbefd5582e7963c08c2815761ab4566cd838","ready_weights":str(WEIGHTS.relative_to(ROOT)),
                "license":"CC-BY-NC-4.0", "weight_and_source_digests":{str(p.relative_to(ROOT)):h for p,h in FILES.items()},
                "input": "Whole RGB photograph, no dish names, masks, scales or true depth. Offline Depth Anything V2 Small, original float32 depth postprocessing to original resolution, original 16-bit min/max quantization and 336x448 RGB-D transforms. Raw model mass in grams.",
                "evaluation": "Fixed released Food2K DPF and all 482 development photos, including all meals without filtering by detection. Also compare on the prior independent FPB benchmark of 108 source-verified photos. No fitting. Consider held-out DFood evaluation for a release only if 5% lower paired development MAE than the active plate model and improved participant-balanced MAE. FPB descriptive only; report full denominators.",
                "device":device, "photos": photos}
    output.mkdir(parents=True, exist_ok=True)
    fixed = output/"protocol.json"
    if fixed.exists() and read(fixed) != protocol:
        raise ValueError("Existing protocol differs")
    fixed.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+"\n")
    predict, weight_count = build_predictor(device)
    journal = output/"rows.jsonl"
    done = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    if len(done)>len(photos) or any(any(r[k] != v for k,v in row.items()) for r,row in zip(done,photos)):
        raise ValueError("Journal does not match input order")
    start = time.monotonic()
    with torch.inference_mode(), journal.open("a") as stream:
        for index, row in enumerate(photos[len(done):], len(done)+1):
            with Image.open(ROOT/row["path"]) as source:
                rgb = source.convert("RGB")
            grams = predict(rgb)
            if not np.isfinite(grams):
                raise RuntimeError("Non-finite weight prediction")
            measured = {**row,"dpf":grams}
            stream.write(json.dumps(measured,ensure_ascii=False)+"\n")
            stream.flush()
            done.append(measured)
            if index % 20 == 0:
                print(index,len(photos),round(time.monotonic()-start,1),flush=True)
    results = assess(done, "dpf")
    compare=results["DFood-TJ development"]["same_located_photos"]
    gate = compare["dpf"]["mae"] <= .95*compare["plate"]["mae"] and compare["dpf"]["group_balanced_mae"] < compare["plate"]["group_balanced_mae"]
    (output/"result.json").write_text(json.dumps({"metrics": results,"paired_development_passed":gate,
            "weights_strict_keys":weight_count,"torch":torch.__version__,"protocol_sha256":digest(fixed),
            "predictions_sha256":digest(journal)},indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=BASE/"dpf_evaluation")
    parser.add_argument("--device",choices=("cpu","mps"),default="mps")
    options = parser.parse_args()
    torch.set_num_threads(4)
    run(options.output,options.device)
