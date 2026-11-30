"""Preview the validated public DFood plate study on one local RGB image."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from confirm_dfood_public_plate_crop import BASE, DATA, DETECTOR, OPTIONS, OUTPUT, protocol_for
from extract_dfood_public_plate_features import PlateLocator, detector_identity, encode_single_rgb_batch, photo_view
from extract_dfood_public_plate_rect_features import rectangle_view
from score_dfood_energy_loss import digest, read
from study_dfood_public_plate_crop import load_heads


@torch.inference_mode()
def preview(path, run):
    protocol = protocol_for(run)
    result = run / "metrics.json"
    lock = read(run / "score_lock.json")
    if digest(result) != lock["metrics_sha256"] or not read(result)["eligible"]:
        raise ValueError("Single-photo preview requires a study that passed the sealed holdout")
    if detector_identity(DETECTOR) != protocol["detector"]:
        raise ValueError("The public plate detector assets changed")
    geometry = protocol["geometry"]
    row = {"photo": path.name, "path": str(path), "image_sha256": digest(path)}
    baseline = read(BASE / "model.json")
    codes = baseline["codes"]
    heads = load_heads(BASE, len(codes))
    heads["energy_weighted"] = heads["baseline"]
    features = study.encode([row], "cpu")
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        _, mass = study.infer(heads, features, gallery["vectors"], gallery["grams"], gallery["people"])
    masses = mass[0]

    detector = PlateLocator(model_dir=DETECTOR, device="cpu")
    view, observation = photo_view(row, detector)
    if geometry == "rectangle":
        view, observation = rectangle_view(row, observation)
    encoder = study.verified_encoder("cpu")
    tokens = torch.from_numpy(encode_single_rgb_batch([view], encoder, "cpu").astype(np.float32))
    regions = tokens[:, 1:]
    cropped = (regions, torch.ones(regions.shape[:2], dtype=torch.bool), tokens[:, 0])
    heads = load_heads(OPTIONS[geometry] / "candidate", len(codes))
    scores = ((heads["region"](*cropped).sigmoid() + heads["baseline"].probabilities(*cropped)) * .5)[0].numpy()
    nutrients = {item["id"]: item for item in read(DATA / "menu.json")}
    proposals = []
    for j in np.argsort(-scores, kind="stable"):
        if scores[j] < baseline["threshold"] or masses[j] <= 0:
            continue
        entry = nutrients[codes[j]]
        amount = float(masses[j])
        proposals.append({"food_id": codes[j], "name": entry["name"], "score": float(scores[j]),
                          "estimated_g": amount, "kcal_per_100g_reference": entry["kcal_per_100g"],
                          "estimated_kcal": amount * entry["kcal_per_100g"] / 100})
    return {
        "input_sha256": row["image_sha256"], "geometry": geometry, "plate_box": observation["plate_box"],
        "scope": "Research preview from a public DFood-TJ meal study; review the actual dish and grams",
        "confirmation_required": True, "nutrition_source": "https://doi.org/10.57760/sciencedb.28012",
        "candidates": proposals,
        "estimated_kcal_preview": sum(item["estimated_kcal"] for item in proposals) if proposals else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--study", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with redirect_stdout(sys.stderr):
        result = preview(args.photo.resolve(), args.study.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
