"""Shadow-test the frozen DFood research reranker on the public commercial study photos."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageOps
import torch

from benchmark_commercial_meal_photos import OUT as PREVIOUS, inputs
from infer_dfood_set_prediction import PlateFeatures
from replay_dfood_augmented_menu import masses_for
from score_nutrients_2024_commercial_pairing import APPS, check_local, energy_score, score as score_pairs
from study_dfood_local_rerank import (
    MENU, OUT, ROOT, SET, check_frozen_output, digest, load_reranker, menu_identity, proposals, put, read, rerank, save_lock,
)
from study_dfood_set_prediction import load_models

DEFAULT_OUTPUT = OUT / "commercial_shadow"
METHODS = ("dfood_baseline", "dfood_rerank")


def predict(output, training):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = inputs()
    previous_path = PREVIOUS / "dfood.jsonl"
    if digest(previous_path) != read(PREVIOUS / "dfood_lock.json")["sha256"]:
        raise ValueError("Previous DFood shadow benchmark changed")
    with previous_path.open() as previous:
        old = list(map(json.loads, previous))
    codes, local, (method, _, share, threshold) = load_reranker(training)
    spec, net, base, mix, baseline_threshold = load_models(SET)
    if spec["codes"] != codes.tolist():
        raise ValueError("Local and baseline dish identifiers differ")
    extractor = PlateFeatures()
    output.mkdir(parents=True, exist_ok=False)
    put(output / "protocol.json", {
        "method": "Same published 22 RGB photographs as the earlier commercial app study replay, in original order. "
                  "Record local meal values even when the proposed menu is incomplete. Empty menus count as abstentions. "
                  "Both are pre-confirmation research estimates, not final user-verified energy. Read published app results "
                  "and reference energy only after freezing outputs. No commercial API requests or parameter selection.",
        "baseline_sha256": digest(previous_path),
        "training_lock_sha256": digest(training / "training_lock.json"),
        "settings": {"method": method, "weight": share, "threshold": threshold},
    })
    density = {item["id"]: item["kcal_per_100g"] for item in read(MENU)}
    predictions = []
    for index, (row, control) in enumerate(zip(rows, old, strict=True), start=1):
        path = ROOT / row["path"]
        if digest(path) != row["sha256"] or (row["photo"], row["sha256"]) != (control["photo"], control["sha256"]):
            raise ValueError("RGB image or previous DFood benchmark alignment changed")
        with Image.open(path) as image:
            features = extractor.extract(ImageOps.exif_transpose(image).convert("RGB"))
        menus = {method: [] for method in METHODS}
        if features is not None:
            _, regions, mask, whole = features
            with torch.inference_mode():
                baseline = mix * net.probabilities(regions, mask, whole).numpy() + (1. - mix) * base(regions, mask, whole).sigmoid().numpy()
                challenger = rerank(baseline, local(regions, mask).numpy(), method, share)
            weight_codes, grams = masses_for(whole)
            if weight_codes.tolist() != codes.tolist():
                raise ValueError("Reference grams and local dish identifiers differ")
            for key, score, cut in zip(METHODS, (baseline, challenger), (baseline_threshold, threshold), strict=True):
                menus[key] = proposals(codes, score[0], grams[0], cut)
        if (features is not None) != control["located"] or menu_identity(menus[METHODS[0]]) != menu_identity(control["items"]):
            raise ValueError(f"Original RGB baseline does not match frozen prior result for {row['photo']}")
        quantities = {}
        for key, menu in menus.items():
            quantities[key] = {
                "meal_g": sum(item["estimated_g"] for item in menu) if menu else None,
                "meal_kcal": sum(item["estimated_g"] * density[item["food_id"]] / 100 for item in menu) if menu else None,
                "items": menu,
            }
        if quantities[METHODS[0]]["meal_kcal"] != control["kcal"]:
            raise ValueError(f"Baseline nutrition calculation changed for {row['photo']}")
        predictions.append({"photo": row["photo"], "sha256": row["sha256"], "methods": quantities})
        print(f"Commercial photo {index}/{len(rows)}", flush=True)
    put(output / "predictions.json", predictions)
    put(output / "pairing_receipt.json", {"predictions_sha256": digest(output / "predictions.json")})
    save_lock(output, "prediction_lock.json", ("protocol.json", "predictions.json", "pairing_receipt.json"))


def score(output):
    check_frozen_output(output, "prediction_lock.json", ("protocol.json", "predictions.json", "pairing_receipt.json"))
    local, methods = check_local(output / "predictions.json", output / "pairing_receipt.json")
    joined, all_results = score_pairs(local, methods)
    paired = {}
    for role, included in (("all", joined), ("mixed", [r for r in joined if r["panel"] == "B"])):
        fixed = [r for r in included if r["reference_kcal"] is not None and all(r["energy"][a] is not None for a in APPS)]
        result = energy_score(fixed, (*APPS, *METHODS), (*APPS, *METHODS))
        result["IDs_with_four_app_values"] = [r["photo"] for r in fixed]
        result["missing_local_on_common_app_set"] = {m: [r["photo"] for r in fixed if r["energy"][m] is None] for m in METHODS}
        paired[role] = result
        print(role, {key: result[key] for key in ("paired_n", "kcal", "missing_local_on_common_app_set")}, flush=True)
    descriptions = {"fixed_commercial_sets": paired, "other_pairing_views": all_results}
    put(output / "metrics.json", descriptions)
    put(output / "paired_photos.json", joined)
    save_lock(output, "score_lock.json", ("prediction_lock.json", "metrics.json", "paired_photos.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--training", type=Path, default=OUT)
    args = parser.parse_args()
    if args.phase == "predict":
        predict(args.output.resolve(), args.training.resolve())
    else:
        score(args.output.resolve())
