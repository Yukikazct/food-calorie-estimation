"""Evaluate an RGB rice contour on anonymously blocked LeFood-Set before photos."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes, label


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/lefood_rice_pairs_v1"
OUT = ROOT / "runs/lefood_rgb_rice_area_v1"
WINDOW = 15
PENALTIES = (.05, .25, 1.)
GEOMETRY = {"area": ("log_area",), "shape": ("log_area", "log_width", "log_height", "log_roughness")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def samples():
    audit = read(SOURCE / "audit.json")
    for name in ("photos.json", "answer_key.json"):
        if digest(SOURCE / name) != audit["output_sha256"][name]:
            raise ValueError("Frozen source receipt changed")
    records = read(SOURCE / "photos.json")
    output = {}
    for key, record in records.items():
        if key != record["physical_pair_group"]:
            raise ValueError("Source pair identity changed")
        served, later = record["served"], record["leftover"]
        files = [Path(r["image_path"]).name for r in (served, later)]
        match = [re.fullmatch(r"(\d+)_(\d+)_DSC_\d+_(bef|aft)\.JPG", p, flags=re.I) for p in files]
        if not all(match) or match[0].groups()[:2] != match[1].groups()[:2] or (
                match[0][3].lower(), match[1][3].lower()) != ("bef", "aft"):
            raise ValueError("Photo filenames do not agree on the same meal")
        batch = match[0][1]
        order = int(match[0][2])
        output[key] = {**served, "pair": key, "batch": batch, "meal_number": order,
                       "block": (order - 1) // WINDOW}
    decoded = [r[phase]["exif_oriented_rgb_sha256"] for r in records.values() for phase in ("served", "leftover")]
    if len(output) != 78 or len(set(decoded)) != 156 or {r["batch"] for r in output.values()} != {"001"}:
        raise ValueError("Unexpected source rice batch or repeated pixels")
    return output


def plan(rows):
    paths = [Path(__file__), SOURCE / "audit.json", SOURCE / "photos.json", SOURCE / "answer_key.json"]
    return {
        "question": "Does normalized segmented rice area or contour shape improve on the same-food median under the documented LeFood-Set fixed-camera study setup?",
        "scope": "Use only the verified before RGB photograph, known food Nasi, author table before weight in grams. The exact plate tare procedure is not documented. After images and after weights never enter extraction or scoring. The one source batch lacks stable participant IDs.",
        "segmentation": "Resize to width 420, retain aspect. Use central field, neutral plate annulus background for LAB b and local L texture, a yellow seed and corroborating high-frequency rice texture, fixed opening/closing and one central connected component. Area normalized by image pixels, reflects the consistently framed plate in this domain only. No annotated masks or images from the answer table are used.",
        "splitting": "Partition anonymous meal numbers into consecutive 15-number blocks within batch. Leave each block out once and embargo both adjacent-numbered blocks from the corresponding fit. Nested training-only blocked replay chooses regularization strength and one positive shape candidate. The physical before/after pair is never split across roles.",
        "methods": "Fold training median, group-balanced robust regression on log area, and robust regression on log area, width, height and perimeter roughness. Predict a log correction from the fold training median, with nonnegative area coefficient. For uncovered photos use the same median fallback and separately report paired visual coverage and metrics. Tune known parameters only on inner fold training blocks.",
        "penalties": list(PENALTIES),
        "gate": "Require 85% mask coverage and at least 5% improvement versus the class median on both per-row and group-equal absolute error. Cross-validated study within one fixed capture batch; no external performance or deployment.",
        "input_sha256": {p.resolve().relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "blocks": {r["pair"]: [r["batch"], r["block"]] for r in rows.values()},
    }


def frame(row):
    path = ROOT / row["image_path"]
    if digest(path) != row["image_sha256"]:
        raise ValueError(f"Source image hash changed: {row['pair']}")
    with Image.open(path) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        if rgb.size != (row["width"], row["height"]):
            raise ValueError("Source image dimensions changed")
        return np.asarray(rgb.resize((420, round(420 * rgb.height / rgb.width)), Image.Resampling.LANCZOS))


def estimate_mask(rgb):
    h, w = rgb.shape[:2]
    y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    radius = (x / .97)**2 + ((y + .02) / .96)**2
    search = radius <= .64**2
    annulus = (radius >= .66**2) & (radius <= .84**2)
    light, _, yellow = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).transpose(2, 0, 1)
    color = cv2.GaussianBlur(yellow, (0, 0), 1.4)
    center = float(np.median(color[annulus]))
    noise = float(np.median(np.abs(color[annulus] - center)))
    high = max(3.0, 2.8 * noise)
    delta = color - center
    detail = np.abs(light - cv2.GaussianBlur(light, (0, 0), 2.0))
    texture = cv2.GaussianBlur(detail, (0, 0), 2.0)
    texture_min = max(1.3, 1.8 * float(np.median(texture[annulus])))
    seed = search & (delta >= high)
    support = search & ((delta >= .65 * high) | ((delta >= .3 * high) & (texture >= texture_min)))
    support = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    support = cv2.morphologyEx(support, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    components, count = label(support)
    choices = []
    for part in range(1, count + 1):
        mask = (components == part)
        strong = int((seed & mask).sum())
        if mask.sum() < .008 * h * w or strong < .20 * mask.sum():
            continue
        score = strong * max(.1, 1 - float(radius[mask].mean()))
        choices.append((score, part))
    if not choices:
        return None
    mask = binary_fill_holes(components == max(choices)[1])
    fraction = float(mask.mean())
    if not .012 <= fraction <= .28:
        return None
    yy, xx = np.where(mask)
    buffer = mask.astype(np.uint8)
    contours, _ = cv2.findContours(buffer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = max(cv2.arcLength(c, True) for c in contours)
    return mask, {
        "log_area": math.log(fraction),
        "log_width": math.log((xx.max() - xx.min() + 1) / w),
        "log_height": math.log((yy.max() - yy.min() + 1) / h),
        "log_roughness": math.log(perimeter / math.sqrt(mask.sum())),
        "background_lab_b": center, "yellow_seed_threshold": high,
    }


def extract(rows, output):
    features = {}
    for key, item in rows.items():
        solution = estimate_mask(frame(item))
        if solution is not None:
            features[key] = solution[1]
    save(output / "features.json", features)
    print(f"Returned regions for {len(features)}/{len(rows)} before photos")


def fit(rows, fields, penalty):
    anchor = median(r["grams"] for r in rows)
    available = [r for r in rows if r.get("features") is not None]
    groups = defaultdict(list)
    for row in available:
        groups[row["block"]].append(row)
    weights = np.asarray([1 / len(groups[r["block"]]) for r in available])
    weights /= weights.sum()
    features = np.asarray([[row["features"][key] for key in fields] for row in available])
    centers = np.median(features, axis=0)
    xx = features - centers
    scales = np.maximum(np.sqrt(weights @ xx**2), .05)
    xx /= scales
    yy = np.log([r["grams"] / anchor for r in available])
    beta = np.zeros(len(fields))
    for _ in range(10):
        error = np.abs(yy - xx @ beta)
        w = weights * np.minimum(1., math.log(1.25) / np.maximum(1e-6, error))
        covariance = xx.T @ (w[:, None] * xx) + penalty * np.eye(len(fields))
        signal = xx.T @ (w * yy)
        beta = np.linalg.solve(covariance, signal)
        if beta[0] < 0:
            beta[0] = 0
            if len(fields) > 1:
                beta[1:] = np.linalg.solve(covariance[1:, 1:], signal[1:])
    return anchor, centers, beta / scales


def prediction(row, fields, estimator):
    baseline, center, beta = estimator
    if row.get("features") is None:
        return float(baseline)
    x = np.asarray([row["features"][key] for key in fields]) - center
    return float(baseline * np.exp(np.clip(x @ beta, -math.log(2.5), math.log(2.5))))


def summarize(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["block"]].append(abs(row["grams"] - row[key]))
    errors = [v for values in groups.values() for v in values]
    return {"n": len(rows), "blocks": len(groups), "mae_g": mean(errors), "block_mae_g": mean(map(mean, groups.values())),
            "p90_abs_error_g": float(np.quantile(errors, .9)), "bias_g": mean(row[key] - row["grams"] for row in rows)}


def split(rows, block):
    return [r for r in rows if abs(r["block"] - block) > 1], [r for r in rows if r["block"] == block]


def select(train):
    blocks = sorted({row["block"] for row in train})
    modes = {(method, penalty): [] for method in GEOMETRY for penalty in PENALTIES}
    for block in blocks:
        within, check = split(train, block)
        for (method, penalty), output in modes.items():
            fields = GEOMETRY[method]
            candidate = fit(within, fields, penalty)
            output.extend(dict(r, pred=prediction(r, fields, candidate)) for r in check)
    errors = {mode: summarize(rows, "pred")["block_mae_g"] for mode, rows in modes.items()}
    penalties = {a: min(PENALTIES, key=lambda p: errors[a, p]) for a in GEOMETRY}
    selected = min(GEOMETRY, key=lambda a: errors[a, penalties[a]])
    return selected, penalties


def score(images, output):
    features = read(output / "features.json")
    answers = read(SOURCE / "answer_key.json")
    rows = []
    for key, sample in images.items():
        if answers[key]["served_sha256"] != sample["image_sha256"]:
            raise ValueError("Before-image and author weight key disagree")
        rows.append({"pair": key, "block": sample["block"], "grams": answers[key]["served_weight_g"],
                     "features": features.get(key)})
    forecasts = []
    for block in sorted({row["block"] for row in rows}):
        train, test = split(rows, block)
        chosen, penalties = select(train)
        fits = {arm: fit(train, fields, penalties[arm]) for arm, fields in GEOMETRY.items()}
        for row in test:
            arms = {arm: prediction(row, fields, fits[arm]) for arm, fields in GEOMETRY.items()}
            forecasts.append({**row, "same_food_median": median(t["grams"] for t in train), **arms,
                              "selected": arms[chosen], "selected_name": chosen, "trained_on_blocks": sorted({t["block"] for t in train}),
                              "chosen_penalties": penalties})
    methods = ("same_food_median", "area", "shape", "selected")
    common = [r for r in forecasts if r["features"] is not None]
    complete = {a: summarize(forecasts, a) for a in methods}
    paired = {a: summarize(common, a) for a in methods}
    gate = (len(common) >= .85 * len(rows)
            and all(complete["selected"][key] <= .95 * complete["same_food_median"][key]
                    for key in ("mae_g","block_mae_g")))
    result = {
        "complete_with_median_fallback": complete, "paired_visual_coverage": len(common),
        "common_mask_covered": paired, "scope_targets": len(rows), "blocks": len({r["block"] for r in rows}),
        "rows_by_selected_method": {a: sum(r["selected_name"] == a for r in forecasts) for a in GEOMETRY},
        "gate_passed": bool(gate), "deployed": False, "features_sha256": digest(output / "features.json"),
        "protocol_sha256": digest(output / "protocol.json"),
    }
    save(output / "predictions.json", forecasts)
    result["predictions_sha256"] = digest(output / "predictions.json")
    save(output / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "extract", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = samples()
    current = plan(rows)
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "protocol.json", current)
    elif current != read(args.output / "protocol.json"):
        raise ValueError("Fixed protocol or source changed")
    elif args.stage == "extract":
        extract(rows, args.output)
    else:
        score(rows, args.output)
