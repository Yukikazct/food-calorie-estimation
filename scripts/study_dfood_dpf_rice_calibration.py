"""Calibrate the released DPF head on automatic regions of weighed DFood rice."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
import torch

from evaluate_dpf_food_mass import FILES, build_predictor
from study_dfood_rice_broad_anchor import create_anchor, fitted
from study_dfood_rgb_rice_localization import (
    DISK, GRID, HISTORY, OUT as ROI, PLATES, ROOT, cohort, digest, fit_heatmap, heatmap,
    read, read_features, region, save, stable, summary,
)
from study_dfood_rim_view_consistency import read_plate_box

OUT = ROOT / "runs/dfood_dpf_rice_calibration_v1"
BASE = "same_dish_median"
ROLES = ("mask_train", "mass_train", "mass_development")
INPUTS = ("plate", "crop")
COLORS = ((164, 163, 158), (164, 163, 158))
PENALTIES = (.1, .5, 2.)
ARMS = {
    "area_only": ("log_area",),
    "plate_dpf_residual": ("log_plate_dpf",),
    "crop_dpf_residual": ("log_crop_dpf",),
    "area_plate_dpf": ("log_area", "log_plate_dpf"),
    "area_crop_dpf": ("log_area", "log_crop_dpf"),
}
FROZEN_CANDIDATES = ("plate_dpf_scaled", "crop_dpf_scaled",
                     "plate_dpf_residual", "crop_dpf_residual", "area_plate_dpf", "area_crop_dpf")
RATIO_CAP = math.log(2.)


def protocol(roles, device):
    origin = read(ROI / "result.json")
    if digest(ROI / "rgb_patches.npz") != origin["features_sha256"]:
        raise ValueError("The frozen DFood automatic region features changed")
    hashes = read(ROI / "protocol.json")["plate_feature_receipts"]
    keys = {row["source_photo"] for role in ROLES for row in roles[role]}
    roles_keys = {role: sorted(row["source_photo"] for row in roles[role]) for role in ROLES}
    if any(digest(PLATES / (key + ".npz")) != hashes[key] for key in keys):
        raise ValueError("A frozen source crop or image changed")
    base = (
        Path(__file__), Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
        Path(__file__).with_name("study_dfood_rim_view_consistency.py"),
        Path(__file__).with_name("study_dfood_rice_broad_anchor.py"),
        Path(__file__).with_name("evaluate_dpf_food_mass.py"),
        ROI / "protocol.json", ROI / "result.json", HISTORY / "cohort_receipt.json", HISTORY / "cohort_train.jsonl",
        *(path for path in FILES),
    )
    return {
        "question": "Can a locally calibrated published DPF image/depth mass estimate improve "
                    "grams for an automatic rice region from a single mixed-plate DFood image?",
        "scope": "DFood-TJ mixed trays with verified white or mixed-grain rice identity provided. "
                 "Use the existing weigh/ROI research roles; development only. No other dish or tray "
                 "weights, previous personal measurement, true rim, scale or mask enter prediction.",
        "isolation": "Use the earlier pinned DINO automatic rice head with the earlier frozen "
                     "ridge/cutoff. Fit only verified manual mask training participants. The region "
                     "training participants never enter regression fitting, and neither set "
                     "contains development participants, shared meals or audited foreground repeats. "
                     "Regression anchors come from the broader training-only exact-dish medians. "
                     "Select all DPF calibrations/penalties in five participant folds within mass fit.",
        "input": "For each photo use the original detector's plate crop, retaining aspect ratio, and "
                 "the existing DINO rice patch mask. Keep only the dominant connected automatic "
                 "region and the allowed one-patch soft rim. Paint all other pixels with fixed "
                 "neutral gray, including frame where a scale might appear. Use exactly the same "
                 "masked pixels in the plate-scale frame and a crop with 15% padding on both "
                 "sides of the region's longest span. Reuse unmodified upstream DPF and "
                 "Depth Anything forward, full float grams. No claim of metric height.",
        "compare": "Fixed raw DPF, by-rice training ratio multiplier (median ratio per person then "
                   "median across people), and robust log-mass correction of broad train median. "
                   "For fitting model arms require shared usable area and both DPF views. "
                   "Use input relative mask area alone, either DPF alone, and area plus each DPF. "
                   "All calibrated means fall back to broad same-rice median without a valid crop. "
                   "Report raw DPF numerical failures and conditional results separately.",
        "criteria": "Candidate selected by training-fold person-equal then aggregate MAE. Require "
                    "minimum 40 dev meals and eight participants, >=65% common visual coverage, "
                    "at least 5% improvement over both broad same-rice median and area-only on "
                    "aggregate and person-equal MAE, and paired bootstrap upper bound strictly "
                    "below zero versus both. Do not access existing held-out labels regardless.",
        "penalties": list(PENALTIES), "output_correction_limit": [.5, 2.],
        "device": device, "paths_sha256": {str(path.relative_to(ROOT)): digest(path) for path in base},
        "roi_cache_sha256": origin["features_sha256"], "photo_cache_sha256": {key: hashes[key] for key in sorted(keys)},
        "arm_roles": roles_keys,
    }


def crop_inputs(image, box, scores, cutoff, chosen):
    region_mask, normalized = chosen
    keep = binary_dilation(region_mask) & (scores >= cutoff / 2.) & DISK
    rectangle = [math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])]
    cropped = image.crop(rectangle)
    cropped.thumbnail((600, 600), Image.Resampling.LANCZOS)
    gate = Image.fromarray(keep.astype(np.uint8) * 255).resize(cropped.size, Image.Resampling.NEAREST)
    if gate.getbbox() is None:
        raise ValueError("Accepted coarse appearance has no pixels")
    left, top, right, bottom = gate.getbbox()
    padding = int(round(.15 * max((right - left), (bottom - top))))
    masked = Image.composite(cropped, Image.new("RGB", cropped.size, COLORS[0]), gate)
    close = masked.crop((max(0, left - padding), max(0, top - padding),
                         min(masked.width, right + padding), min(masked.height, bottom + padding)))
    return masked, close, normalized


def infer(roles, plan, output):
    if (output / "features.json").exists():
        raise FileExistsError("Already predicted")
    cached = read_features(ROI)
    params = read(ROI / "result.json")
    train = [row for row in roles["mask_train"] if row["source_photo"] in cached
             and cached[row["source_photo"]][2].sum() >= 3]
    if len(train) != params["roi_training_targets"]:
        raise ValueError("The earlier fixed mask fitting count changed")
    head = fit_heatmap(train, cached, params["roi_ridge"])
    predict, key_count = build_predictor(plan["device"])
    job = sorted(roles["mass_train"] + roles["mass_development"], key=lambda row: row["source_photo"])
    path = output / "journal.jsonl"
    existing = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    if [row["photo"] for row in existing] != [row["source_photo"] for row in job[:len(existing)]]:
        raise ValueError("Resume order does not match the frozen mission")
    result = {row["photo"]: row for row in existing}
    with path.open("a", encoding="utf-8") as handle, torch.inference_mode():
        for idx, row in enumerate(job[len(existing):], start=len(existing) + 1):
            key = row["source_photo"]
            output_row = {"photo": key, "log_area": None, "plate_dpf": None, "crop_dpf": None}
            if key in cached:
                area = heatmap(cached[key], head)
                proposal = region(area, params["roi_cutoff"])
                if proposal is not None:
                    rgb, box = read_plate_box(key)
                    wide, narrow, fraction = crop_inputs(rgb, box, area, params["roi_cutoff"], proposal)
                    output_row.update(log_area=math.log(fraction), input_sizes=[list(wide.size), list(narrow.size)])
                    for arm, prepared in zip(INPUTS, (wide, narrow), strict=True):
                        number = predict(prepared)
                        output_row[arm + "_dpf"] = number if np.isfinite(number) else None
            result[key] = output_row
            handle.write(json.dumps(output_row, allow_nan=False) + "\n")
            handle.flush()
            if idx % 40 == 0 or idx == len(job):
                print("DPF estimated", idx, "/", len(job), flush=True)
    save(output / "features.json", {"rows": result, "weights_strict_keys": key_count,
                                    "protocol_sha256": digest(output / "protocol.json")})


def measured(data, source_features):
    rows = []
    for row in data:
        keys = source_features[row["source_photo"]]
        values = {k: keys[k] for k in ("log_area", "plate_dpf", "crop_dpf")}
        for arm in INPUTS:
            value = values[arm + "_dpf"]
            if value is not None and value > 0.:
                values["log_" + arm + "_dpf"] = math.log(value)
        rows.append(row | values)
    return rows


def both_valid(row):
    return row["log_area"] is not None and all("log_" + arm + "_dpf" in row for arm in INPUTS)


def ratio_calibration(rows):
    output = {}
    for arm in INPUTS:
        groups = defaultdict(list)
        for row in rows:
            groups[row["food_id"], row["group"]].append(row["grams"] / row[arm + "_dpf"])
        kinds = {food for food, _ in groups}
        output[arm] = {food: median(median(values) for (key, _), values in groups.items() if key == food)
                       for food in kinds}
    return output


def infer_weights(rows, anchor, fits, scale):
    result = []
    for row in rows:
        rice, base = row["food_id"], anchor[row["food_id"]]
        pred = {"photo": row["source_photo"], "meal": row["meal"], "group": row["group"],
                "food_id": rice, "grams": row["grams"], BASE: base, "covered": both_valid(row)}
        for arm in INPUTS:
            gram = row[arm + "_dpf"]
            pred[arm + "_dpf_raw"] = gram
            pred[arm + "_dpf_scaled"] = gram * scale[arm][rice] if gram is not None and gram > 0. else base
        for arm, (centers, beta) in fits.items():
            fields = ARMS[arm]
            if all(row.get(field) is not None for field in fields):
                difference = (np.asarray([row[field] for field in fields]) - centers[rice]) @ beta
                pred[arm] = base * float(np.exp(np.clip(difference, -RATIO_CAP, RATIO_CAP)))
            else:
                pred[arm] = base
        result.append(pred)
    return result


def paired_interval(rows, method, ref):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(abs(row[method] - row["grams"]) - abs(row[ref] - row["grams"]))
    keys = sorted(grouped)
    total = np.asarray([sum(grouped[key]) for key in keys])
    size = np.asarray([len(grouped[key]) for key in keys])
    pick = np.random.default_rng(20261125).integers(0, len(keys), (5000, len(keys)))
    return np.quantile(total[pick].sum(axis=1) / size[pick].sum(axis=1), [.025, .975]).tolist()


def evaluate(roles, output):
    features = read(output / "features.json")
    if features["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("Changed predictor protocol")
    train, dev = (measured(roles[r], features["rows"]) for r in ("mass_train", "mass_development"))
    original = [json.loads(line) for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines()]
    calib_methods = [arm + "_dpf_scaled" for arm in INPUTS]
    arms = (BASE, *calib_methods, *ARMS)
    outcomes = {arm: {p: [] for p in (PENALTIES if arm in ARMS else (0.,))} for arm in arms}
    people = sorted({row["group"] for row in train}, key=lambda key: stable("dpf-calib/" + key))
    for fold in range(5):
        unbinned = set(people[fold::5])
        fit = [row for row in train if row["group"] not in unbinned and both_valid(row)]
        check = [row for row in train if row["group"] in unbinned]
        anchor = create_anchor([row for row in original if row["person"] not in unbinned])
        scale = ratio_calibration(fit)
        for p in PENALTIES:
            weights = {arm: fitted(fit, fields, anchor, p) for arm, fields in ARMS.items()}
            predictions = infer_weights(check, anchor, weights, scale)
            for arm in ARMS:
                outcomes[arm][p].extend(predictions)
            if p == PENALTIES[0]:
                for arm in (BASE, *calib_methods):
                    outcomes[arm][0.].extend(predictions)
    cv = {arm: {p: summary(rows, arm) for p, rows in by_penalty.items()} for arm, by_penalty in outcomes.items()}
    def ordering(arm, p):
        return (cv[arm][p]["participant_mae_g"], cv[arm][p]["mae_g"], p)
    selected = {arm: min(cv[arm], key=lambda p: ordering(arm, p)) for arm in arms}
    choice = min(FROZEN_CANDIDATES, key=lambda arm: (ordering(arm, selected[arm]), arm))
    fit = [row for row in train if both_valid(row)]
    anchor = create_anchor(original)
    models = {arm: fitted(fit, fields, anchor, selected[arm]) for arm, fields in ARMS.items()}
    scale = ratio_calibration(fit)
    rows = infer_weights(dev, anchor, models, scale)
    complete = [row for row in rows if row["covered"]]
    both = (BASE, *calib_methods, *ARMS, *(arm + "_dpf_raw" for arm in INPUTS))
    ordinary = {arm: summary(rows, arm) for arm in arms}
    comparison = {arm: summary(complete, arm) for arm in both}
    thresholds = (BASE, "area_only")
    deltas = {key: paired_interval(rows, choice, key) for key in thresholds}
    gate = (len(complete) >= .65 * len(rows) and len(complete) >= 40
            and len({row["group"] for row in complete}) >= 8
            and all(deltas[key][1] < 0. and all(ordinary[choice][m] <= .95 * ordinary[key][m]
                for m in ("mae_g", "participant_mae_g")) for key in thresholds))
    save(output / "predictions.json", rows)
    receipt = {
        "training_targets": len(train), "training_shared_visual": len(fit), "development_targets": len(rows),
        "development_shared_visual": len(complete), "candidate": choice, "penalties": selected, "training_cv": cv,
        "training_factors": scale,
        "fits": {arm: {"center": {key: value.tolist() for key, value in centers.items()}, "beta": coef.tolist()}
                  for arm, (centers, coef) in models.items()},
        "all_development": ordinary, "common_automatic_visual_development": comparison,
        "subgroup": {food: {arm: summary([r for r in rows if r["food_id"] == food], arm) for arm in arms}
                     for food in sorted({row["food_id"] for row in rows})},
        "delta_mae_95_g": deltas, "gate_passed": bool(gate), "holdout_opened": False, "deployed": False,
        "protocol_sha256": digest(output / "protocol.json"), "input_features_sha256": digest(output / "features.json"),
        "predictions_sha256": digest(output / "predictions.json"),
    }
    save(output / "result.json", receipt)
    print("Selected", choice, "gate", bool(gate), "scored", len(rows), "common visual", len(complete))
    print({key: [round(values["mae_g"], 2), round(values["participant_mae_g"], 2)]
           for key, values in ordinary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "infer", "evaluate"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, default=OUT)
    opts = parser.parse_args()
    roles = cohort()
    torch.set_num_threads(4)
    spec = protocol(roles, opts.device)
    if opts.stage == "freeze":
        opts.output.mkdir(parents=True, exist_ok=False)
        save(opts.output / "protocol.json", spec)
    elif read(opts.output / "protocol.json") != spec:
        raise ValueError("Frozen identity changed")
    elif opts.stage == "infer":
        infer(roles, spec, opts.output)
    else:
        evaluate(roles, opts.output)
