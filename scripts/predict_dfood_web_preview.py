"""Adapt a frozen single-photo set prediction and optional presence question to the web preview."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from infer_dfood_set_prediction import OUTPUT, PRIOR, PlateFeatures
from prepare_named_rgb_mass import read, write_new
from study_dfood_set_prediction import load_models


def preview_rows(codes, scores, threshold, rank, grams, people, menu, include_review):
    candidates = []
    best_choice = None
    question = None
    for j in np.argsort(-scores, kind="stable"):
        score = float(scores[j])
        reported = score >= threshold
        if not reported and not include_review:
            break
        same_dish = rank[grams[rank, j] > 0]
        _, first = np.unique(people[same_dish], return_index=True)
        peers = grams[same_dish[np.sort(first)[:9]], j]
        if not len(peers):
            raise ValueError("A frozen dish has no reference people")
        if not reported and len(peers) < 9:
            continue
        code = int(codes[j])
        recipe = menu[code]
        point = float(np.median(peers))
        row = {"class_name":f"dfood_{code:03d}", "name":recipe["name"], "estimated_g":point, "reference_people":len(peers)}
        if include_review and len(peers)==9:
            row["reference_range_g"] = [float(peers.min()), float(peers.max())]
        if reported:
            candidates.append(row)
        else:
            # Training-selected question ranks only below-threshold names with nine distinct reference people.
            priority = (score * (point * (recipe["kcal_per_100g"] / 100.)), score, -code)
            if best_choice is None or priority > best_choice:
                best_choice, question = priority, row
    result = {"located":True, "candidates":candidates}
    if include_review and question is not None:
        result["presence_question"] = question
    return result


@torch.inference_mode()
def preview(image, include_review=False):
    extractor = PlateFeatures()
    with Image.open(image) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
    features = extractor.extract(rgb)
    if features is None:
        return {"located":False, "candidates":[]}
    _,regions,mask,whole = features
    spec,model,base,share,threshold = load_models(OUTPUT)
    scores = share * model.probabilities(regions,mask,whole).numpy() + (1-share) * base(regions,mask,whole).sigmoid().numpy()
    menu = {r["id"]:r for r in read(PRIOR/"menu.json")}
    with np.load(PRIOR/"references.npz", allow_pickle=False) as gallery:
        codes = gallery["codes"]
        if list(codes) != spec["codes"]:
            raise ValueError("Dish label order changed")
        # The whole-plate image descriptor, ranks and gallery are shared by the preview, peer ranges and question.
        rank = np.argsort(-(whole.numpy() @ gallery["vec"].astype(np.float32).T)[0], kind="stable")
        return preview_rows(codes, scores[0], threshold, rank, gallery["grams"], gallery["people"], menu, include_review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict"])
    parser.add_argument("image", type=Path)
    parser.add_argument("--include-review", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    write_new(args.output, preview(args.image, args.include_review))
