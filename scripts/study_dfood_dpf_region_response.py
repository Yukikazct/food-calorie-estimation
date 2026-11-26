"""Test DPF's response to masking an automatic rice region in its plate context."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
import torch

from evaluate_dpf_food_mass import FILES, build_predictor
from study_dfood_dpf_rice_calibration import paired_interval
from study_dfood_rice_broad_anchor import create_anchor, fitted
from study_dfood_rim_view_consistency import read_plate_box
from study_dfood_rgb_rice_localization import (
    DISK, HISTORY, OUT as ROI, PLATES, ROOT, cohort, digest, fit_heatmap, heatmap,
    read, read_features, region, save, stable, summary,
)

OUT = ROOT / "runs/dfood_dpf_region_response_v1"
PREVIOUS = ROOT / "runs/dfood_dpf_rice_calibration_v1"
BASE = "same_dish_median"
ALPHAS = (.1, .5, 2.)
ARMS = {
    "area_only": ("log_area",),
    "whole_dpf": ("log_whole",),
    "area_and_whole": ("log_area", "log_whole"),
    "region_response": ("signed_delta",),
    "area_and_response": ("log_area", "signed_delta"),
    "area_whole_and_response": ("log_area", "log_whole", "signed_delta"),
}
CANDIDATES = tuple(arm for arm in ARMS if "response" in arm)


def freeze(roles, device):
    earlier = read(PREVIOUS / "protocol.json")
    earlier_out = read(PREVIOUS / "result.json")
    if (digest(PREVIOUS / "protocol.json") != earlier_out["protocol_sha256"]
            or digest(PREVIOUS / "features.json") != earlier_out["input_features_sha256"]
            or digest(ROI / "rgb_patches.npz") != earlier["roi_cache_sha256"]):
        raise ValueError("Earlier weighed ROI comparison has changed")
    paths = (Path(__file__), Path(__file__).with_name("study_dfood_dpf_rice_calibration.py"),
             Path(__file__).with_name("evaluate_dpf_food_mass.py"),
             Path(__file__).with_name("study_dfood_rice_broad_anchor.py"),
             Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
             Path(__file__).with_name("study_dfood_rim_view_consistency.py"),
             PREVIOUS / "protocol.json", PREVIOUS / "result.json", PREVIOUS / "features.json",
             HISTORY / "cohort_receipt.json", HISTORY / "cohort_train.jsonl",
             *FILES)
    layout = {name: sorted(r["source_photo"] for r in roles[name]) for name in earlier["arm_roles"]}
    if layout != earlier["arm_roles"]:
        raise ValueError("Previously isolated development roles changed")
    for key, expected in earlier["photo_cache_sha256"].items():
        if digest(PLATES / (key + ".npz")) != expected:
            raise ValueError("A frozen detector crop changed")
    return {
        "question": "Does the response of a released whole-image DPF head to concealing the "
                    "automatic rice region give information for this dish's weighed grams "
                    "beyond automatic mask area, pretrained whole-plate prediction and menu medians?",
        "scope": "Exactly the earlier verified DFood-TJ mixed-tray rice targets. Given true rice "
                 "identity but no current weights, plate weight, metric scale, or manual test mask. "
                 "Single actual source photo, model perturbation only. Development-research reuse.",
        "preprocessing": "Reuse independently fit fixed DINO localization and plate bbox. Preserve aspect. "
                         "Keep the central ellipse, repaint its exterior in both images, and use "
                         "a deterministic Telea inpaint inside the predicted rice support for "
                         "the perturbed image. The inpaint is not a capture or a ground-truth "
                         "empty plate. Predict twice with the same fixed official DPF method.",
        "inputs": "Log mask area, log full prediction, or asinh((full prediction − perturbed prediction)/100). "
                  "Response may be negative and is a feature, not an estimated measured gram value. "
                  "Fit each arm in the same visual cohort with a regularized log residual above the "
                  "broader same-dish training median. Predictions clipped to [.5,2] of anchor. "
                  "Without an appropriate visual input fall back to same-dish training median.",
        "threshold": "Select response arm and strengths only in five participant-separated fitting "
                     "folds. Require 65% visual coverage, both row and participant developers' MAE "
                     ">=5% better than every separately fixed control, and a paired participant "
                     "CI upper endpoint below zero versus area alone and same-dish median. "
                     "No final test labels, no deployment.",
        "device": device, "alpha_choices": list(ALPHAS), "arms": {k:list(v) for k,v in ARMS.items()},
        "files": {str(p.relative_to(ROOT)): digest(p) for p in paths},
    }


def masked_pair(image, box, scores, cutoff, mask):
    cx = (math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3]))
    rgb = image.crop(cx)
    rgb.thumbnail((560, 560), Image.Resampling.LANCZOS)
    width, height = rgb.size
    y, x = np.ogrid[:height, :width]
    ellipse = ((2 * (x + .5) / width - 1) ** 2 + (2 * (y + .5) / height - 1) ** 2 <= .98 ** 2)
    support = binary_dilation(mask) & (scores >= cutoff / 2.) & DISK
    alpha = np.asarray(Image.fromarray(support.astype(np.uint8) * 255).resize(rgb.size, Image.Resampling.NEAREST))
    alpha = np.where(ellipse, alpha, 0).astype(np.uint8)
    original = np.array(rgb)
    original[~ellipse] = (164, 163, 158)
    scale = min(1., 180. / max(width, height))
    low = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(original, low, interpolation=cv2.INTER_AREA)
    smallmask = cv2.resize(alpha, low, interpolation=cv2.INTER_NEAREST)
    inpainted = cv2.inpaint(small, smallmask, 3., cv2.INPAINT_TELEA)
    filler = cv2.resize(inpainted, rgb.size, interpolation=cv2.INTER_CUBIC)
    counter = np.where(alpha[:, :, None] != 0, filler, original)
    return Image.fromarray(original), Image.fromarray(counter), float((alpha != 0).sum() / ellipse.sum())


def infer(roles, spec, output):
    if (output / "features.json").exists():
        raise FileExistsError("Feature extraction already complete")
    caches = read_features(ROI)
    options = read(ROI / "result.json")
    mask_fit = [row for row in roles["mask_train"] if row["source_photo"] in caches
                and caches[row["source_photo"]][2].sum() >= 3]
    head = fit_heatmap(mask_fit, caches, options["roi_ridge"])
    predict, count = build_predictor(spec["device"])
    rows = sorted(roles["mass_train"] + roles["mass_development"], key=lambda r: r["source_photo"])
    path = output / "journal.jsonl"
    saved = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [r["photo"] for r in saved] != [r["source_photo"] for r in rows[:len(saved)]]:
        raise ValueError("Existing inference receipt belongs to another cohort")
    with path.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for i, row in enumerate(rows[len(saved):], len(saved)+1):
            key = row["source_photo"]
            src = caches.get(key)
            entry = {"photo": key, "mask_fraction": None, "area": None, "full": None, "counter": None}
            if src is not None:
                scores = heatmap(src, head)
                current = region(scores, options["roi_cutoff"])
                if current is not None:
                    photo, box = read_plate_box(key)
                    whole, occluded, fraction = masked_pair(photo, box, scores, options["roi_cutoff"], current[0])
                    y1, y2 = predict(whole), predict(occluded)
                    if not all(math.isfinite(y) for y in (y1, y2)):
                        raise ValueError("Nonfinite released DPF estimate")
                    entry.update(mask_fraction=fraction, area=current[1], full=y1, counter=y2)
            saved.append(entry)
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stream.flush()
            if i % 40 == 0 or i == len(rows):
                print("Responses", i, "/", len(rows), flush=True)
    save(output / "features.json", {"rows": saved, "checkpoint_strict_keys": count,
                                    "protocol_sha256": digest(output / "protocol.json")})


def assemble(roles, evidence):
    features = {r["photo"]: r for r in evidence["rows"]}
    previous = read(PREVIOUS / "features.json")["rows"]
    output = {}
    for role in ("mass_train", "mass_development"):
        result = []
        for row in roles[role]:
            key = row["source_photo"]
            feat = features[key]
            values = {}
            if feat["area"] is not None:
                values["log_area"] = math.log(feat["area"])
                if abs(previous[key]["log_area"] - values["log_area"]) > 1e-9:
                    raise ValueError("The current region differs from the earlier exact control")
                if feat["full"] > 0:
                    values["log_whole"] = math.log(feat["full"])
                signed = feat["full"] - feat["counter"]
                values.update(signed_delta=math.asinh(signed / 100.), numerical_delta=signed)
            result.append(row | values)
        output[role] = result
    return output


def foreground(row):
    return all(key in row for key in ("log_area", "log_whole", "signed_delta"))


def forecast(rows, models, anchors):
    output = []
    for row in rows:
        rice, old = row["food_id"], anchors[row["food_id"]]
        result = {key: row[key] for key in ("source_photo", "group", "meal", "food_id", "grams")}
        result.update({BASE: old, "covered": foreground(row), "numerical_delta":row.get("numerical_delta")})
        for arm, (centers, coefficients) in models.items():
            fields = ARMS[arm]
            shifted = 0.
            if all(field in row for field in fields):
                shifted = (np.asarray([row[field] for field in fields]) - centers[rice]) @ coefficients
            result[arm] = float(old * np.exp(np.clip(shifted, -math.log(2.), math.log(2.))))
        output.append(result)
    return output


def evaluate(roles, output):
    cache = read(output / "features.json")
    if cache["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("Feature stage changed")
    data = assemble(roles, cache)
    train, dev = (data[role] for role in ("mass_train", "mass_development"))
    broad = [json.loads(line) for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines()]
    scores = {arm: {p: [] for p in ALPHAS} for arm in ARMS}
    groups = sorted({row["group"] for row in train}, key=lambda g: stable("masked-dpf/" + g))
    for fold in range(5):
        withheld = set(groups[fold::5])
        fit = [row for row in train if row["group"] not in withheld and foreground(row)]
        check = [row for row in train if row["group"] in withheld]
        anchors = create_anchor([r for r in broad if r["person"] not in withheld])
        for p in ALPHAS:
            models = {arm: fitted(fit, fields, anchors, p) for arm, fields in ARMS.items()}
            predictions = forecast(check, models, anchors)
            for arm in ARMS:
                scores[arm][p].extend(predictions)
    cv = {arm: {p: summary(rows, arm) for p, rows in entries.items()} for arm, entries in scores.items()}
    def key(arm, p):
        return (cv[arm][p]["participant_mae_g"], cv[arm][p]["mae_g"], p)
    penalties = {arm: min(ALPHAS, key=lambda p: key(arm, p)) for arm in ARMS}
    chosen = min(CANDIDATES, key=lambda arm: (key(arm, penalties[arm]), arm))
    anchors = create_anchor(broad)
    fit = [row for row in train if foreground(row)]
    models = {arm:fitted(fit, fields, anchors, penalties[arm]) for arm, fields in ARMS.items()}
    predictions = forecast(dev, models, anchors)
    ctl = (BASE, "area_only", "whole_dpf", "area_and_whole")
    results = {arm: summary(predictions, arm) for arm in (BASE, *ARMS)}
    diagnostic = [r for r in predictions if r["covered"]]
    deltas = {arm: paired_interval(predictions, chosen, arm) for arm in ctl}
    passed = (len(diagnostic) >= .65 * len(predictions) and len(diagnostic) >= 40
              and len({r["group"] for r in diagnostic}) >= 8
              and all(deltas[arm][1] < 0 for arm in (BASE, "area_only"))
              and all(results[chosen][key] <= .95 * results[arm][key] for arm in ctl
                      for key in ("mae_g", "participant_mae_g")))
    save(output / "predictions.json", predictions)
    report = {"selected": chosen, "penalties": penalties, "training_cv": cv, "development": results,
              "coverage": {"training": len(fit), "development": len(diagnostic)},
              "decimal_response_nonpositive": sum(r["numerical_delta"] <= 0 for r in diagnostic),
              "bootstrap_error_difference_95": deltas, "gate_passed": bool(passed),
              "final_scored": False, "deployed": False,
              "prediction_sha256": digest(output / "predictions.json"),
              "features_sha256": digest(output / "features.json"),
              "protocol_sha256": digest(output / "protocol.json")}
    save(output / "result.json", report)
    print("Selected", chosen, "passed", passed, "covers", len(diagnostic))
    print({arm: [round(v["mae_g"], 2), round(v["participant_mae_g"], 2)] for arm, v in results.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "infer", "evaluate"))
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    roles = cohort()
    fixed = freeze(roles, args.device)
    if args.phase == "freeze":
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", fixed)
    elif read(args.output / "protocol.json") != fixed:
        raise ValueError("Frozen visual experiment changed")
    elif args.phase == "infer":
        infer(roles, fixed, args.output)
    else:
        evaluate(roles, args.output)
