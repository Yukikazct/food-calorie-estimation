"""Add the published whole-image DPF weight head to the frozen Singapore Atlas readout."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

from PIL import Image, ImageOps
import torch

from evaluate_dpf_food_mass import FILES, build_predictor
from study_singapore_atlas_portion_geometry import ROOT, SOURCE, digest, interval, metrics, read, save

ATLAS = ROOT / "runs/singapore_atlas_portion_geometry_v1"
OUT = ATLAS / "dpf_comparator"


def setup(output, device):
    plan = read(ATLAS / "protocol.json")
    fixed = {}
    for stage in ("develop", "final"):
        result = read(ATLAS / f"{stage}.json")
        path = ATLAS / f"{stage}_predictions.json"
        if digest(path) != result["predictions_sha256"] or digest(ATLAS / "protocol.json") != result["protocol_sha256"]:
            raise ValueError("A previously frozen atlas readout changed")
        fixed[str(path.relative_to(ROOT))] = result["predictions_sha256"]
        fixed[str((ATLAS / f"{stage}.json").relative_to(ROOT))] = digest(ATLAS / f"{stage}.json")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "protocol.json", {
        "atlas_prediction_hashes": fixed,
        "atlas_protocol": digest(ATLAS / "protocol.json"),
        "implementation": digest(Path(__file__)),
        "device": device, "atlas_roles": {key: plan[key] for key in ("development", "final")},
        "checkpoint": "T0MYYY/dpf-nutrition at 05850dd44c18c12e2af4bfd7ff17e570164ea098",
        "assets_sha256": {str(path.relative_to(ROOT)): wanted for path, wanted in FILES.items()},
        "scope": "Same one RGB image with exactly one plated food or drink. Published DPF meal mass "
                 "uses full RGB and inferred relative depth; it is trained on Nutrition5k-style captures. "
                 "No source tableware metadata or other photo enters DPF. Local atlas size estimator "
                 "used developed tableware priors. This is a posthoc fixed comparator; no model "
                 "results or atlas choices are revised based on this comparison.",
        "calibration": "Fit one optional multiplicative scalar from the 53 development series only. "
                       "Take the median actual/predicted ratio per series then median across series. "
                       "Retain raw DPF and this prospective adaptation separately in scoring.",
    })


def predict(output):
    plan = read(output / "protocol.json")
    if any(digest(ROOT / path) != expected for path, expected in plan["atlas_prediction_hashes"].items()):
        raise ValueError("Frozen atlas predictions changed")
    if (plan["implementation"] != digest(Path(__file__))
            or plan["atlas_protocol"] != digest(ATLAS / "protocol.json")):
        raise ValueError("Frozen comparator changed")
    photos = read(SOURCE / "photos.json")
    predict_grams, _ = build_predictor(plan["device"])
    result = {}
    completed = 0
    for role, keys in plan["atlas_roles"].items():
        ids = sorted(key for key, row in photos.items() if row["series_group"] in keys)
        result[role] = {}
        with torch.inference_mode():
            for key in ids:
                entry = photos[key]
                path = ROOT / entry["image_path"]
                if digest(path) != entry["image_sha256"]:
                    raise ValueError("A weighed image was changed")
                with Image.open(path) as raw:
                    rgb = ImageOps.exif_transpose(raw).convert("RGB")
                grams = predict_grams(rgb)
                if not math.isfinite(grams):
                    raise ValueError("Nonfinite published estimate")
                result[role][key] = grams
                completed += 1
                if completed % 40 == 0:
                    print("Processed", completed, "photos", flush=True)
    save(output / "raw_predictions.json", result)


def score(output):
    plan = read(output / "protocol.json")
    if any(digest(ROOT / path) != expected for path, expected in plan["atlas_prediction_hashes"].items()):
        raise ValueError("Frozen atlas predictions changed")
    raw = read(output / "raw_predictions.json")
    bounds = defaultdict(list)
    for row in read(ATLAS / "develop_predictions.json")["single_photo"]:
        predicted = raw["development"][row["photo"]]
        if predicted > 0.:
            bounds[row["series"]].append(row["grams"] / predicted)
    calib = median(median(series) for series in bounds.values())
    rows = []
    for row in read(ATLAS / "final_predictions.json")["single_photo"]:
        raw_grams = raw["final"][row["photo"]]
        rows.append({key: row[key] for key in ("photo", "series", "grams", "image_area_grams", "tableware_median")}
                    | {"dpf_raw": raw_grams, "dpf_scaled": raw_grams * calib})
    arms = ("tableware_median", "image_area_grams", "dpf_raw", "dpf_scaled")
    results = {arm: metrics(rows, arm) for arm in arms}
    save(output / "paired_final_predictions.json", rows)
    save(output / "result.json", {
        "scored": len(rows), "fitted_multiplier": calib, "calibration_series": len(bounds), "metrics": results,
        "local_minus_dpf_ci_95": {arm: interval(rows, "image_area_grams", arm) for arm in arms[2:]},
        "frozen_photo_predictions_sha256": digest(output / "raw_predictions.json"),
        "protocol_sha256": digest(output / "protocol.json"), "posthoc": True, "deployed": False,
    })
    print({arm: round(result["mae"], 3) for arm, result in results.items()}, "multiplier", calib)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "predict", "score"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        setup(args.output, args.device)
    else:
        {"predict": predict, "score": score}[args.stage](args.output)
