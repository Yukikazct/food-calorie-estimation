"""Date-disjoint RGB course localization on the fixed-camera FLIC canteen trays."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.context_mass import letterbox_tensor
from foodcal.fpb import sha256_file
from prepare_fpb_instance_mass import atomic_json
from study_flic_portion_depth import DINO, DINO_SHA, SEED, ref_key

SOURCE = ROOT / "data/processed/flic_v1_full_rgb_v1"
RAW = ROOT / "data/raw/flic_v1"
OUT = ROOT / "runs/flic_rgb_course_localization_v2"
CLASS_SPEC = {
    "first": ("First_full_pixels", (50, 183, 250)),
    "second": ("Second_gull_pixels", (184, 61, 245)),
    "side": ("Side_full_pixels", (170, 240, 209)),
}
COURSES = tuple(CLASS_SPEC)
GRID = (12, 16)
CUTOFFS = (.20, .35, .50)
RIDGES = (.005, .03)
SCREEN = (230, 380, 420, 480)
ARMS = ("position_template", "dino_patch_xy")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_manifest(source):
    audit = read(source / "audit.json")
    for asset, wanted in audit["output_sha256"].items():
        if sha256_file(source / asset) != wanted:
            raise ValueError(f"FLIC audited artifact changed: {asset}")
    plan_path = source / "source_plan.json"
    if audit["source_plan_sha256"] != sha256_file(plan_path):
        raise ValueError("FLIC frozen source plan changed")
    plan = read(plan_path)
    table = RAW / "FLIC_grams.csv"
    if sha256_file(table) != plan["source_tables_sha256"][table.name]:
        raise ValueError("FLIC source course-pixel table changed")
    photos = read(source / "photos.json")
    masks = read(source / "answer_key.json")
    if set(photos) != set(masks) or len(photos) != len({p["meal_group"] for p in photos.values()}):
        raise ValueError("RGB and course masks do not match unique servings")
    days = sorted({row["capture_day"] for row in photos.values()}, key=ref_key)
    final_start = max(4, round(.23 * len(days)))
    final, development = days[:final_start], days[final_start:]
    with table.open(newline="", encoding="utf-8-sig") as stream:
        pixels = {r["Filename_full"]: {col: int(r[col]) for col, _ in CLASS_SPEC.values()}
                  for r in csv.DictReader(stream) if r["Date"] in development}
    rows = []
    for key, row in sorted(photos.items()):
        if row["capture_day"] not in development:
            continue
        source_mask = masks[key]
        if source_mask["image_sha256"] != row["image_sha256"] or key not in pixels:
            raise ValueError("Photo, segmentation annotation and source course file disagree")
        label = {course: pixels[key][col] for course, (col, _) in CLASS_SPEC.items()}
        rows.append({"key": key, **row, "mask_path": source_mask["mask_path"],
                     "mask_sha256": source_mask["mask_sha256"], "counts": label})
    return rows, development, final


def protocol(source, days, final, device):
    dependencies = [Path(__file__), ROOT / "foodcal/context_mass.py",
                    DINO / "config.json", DINO / "model.safetensors", RAW / "FLIC_grams.csv",
                    *(source / name for name in ("source_plan.json", "photos.json", "answer_key.json", "audit.json"))]
    digest = {str(path.relative_to(ROOT)): sha256_file(path) for path in dependencies}
    if digest[str((DINO / "model.safetensors").relative_to(ROOT))] != DINO_SHA:
        raise ValueError("Unverified frozen patch encoder")
    return {
        "input_hashes": digest, "source": str(source.relative_to(ROOT)), "device": device,
        "scope": "Automatic visible first, second and side course mask from one RGB FLIC tray, no menu, QR "
                 "value, course mass or ground-truth region as inputs. No final-date photographs or masks opened.",
        "split_seed": SEED, "development_dates": days, "untouched_final_dates": final,
        "folds": "Five outer date groups via frozen date ordering modulo five. Four inner date groups within each "
                 "outer training set select ridge and class thresholds. No outer predictions participate in choice.",
        "ground_truth": "Match each official first/second/side palette color against original per-course pixel table. "
                        "A zero count confirmed by the RGB mask is absent. A discrepancy is withheld for that "
                        "course and its tray is excluded from model fit. Weights, including pooled weights, are unused.",
        "redaction": "Redact the fixed x230:420 y380:480 equipment display before photo feature extraction. "
                     "Detect QR corners on the raw RGB (do not decode), expand by 20% plus 7 pixels and "
                     "redact with a flat RGB fill. Abstain when the patch pipeline cannot verify QR localization. "
                     "Exclude development cross-date exact decoded RGB duplicates for both models.",
        "methods": {
            "position_template": "Per-pixel occupancy-probability template estimating only course location and shape "
                                 "from training dates; day-balanced, no query RGB features.",
            "dino_patch_xy": "Frozen DINOv2-S 12x16 patch window with Gaussian spatial basis and patch color. "
                             "Fit patch-level least-squares occupancy for three courses by date-balanced ridge.",
        },
        "candidate_grid": {"cutoffs": list(CUTOFFS), "ridges": list(RIDGES), "inner": 4},
        "selection": "On inner groups, use average date-level course score. Visible courses use coarse pixel "
                     "IoU, absent courses count 1 only for a negative prediction. Tune each threshold, then "
                     "choose the ridge with highest mean of the three class scores, smaller ridge on ties.",
        "coverage": "Report all admitted development images. Main paired masks use photos passing redaction and "
                    "duplicate checks, and valid source course labels. Report failures and positive-course misses "
                    "again counting RGB abstention across all evaluation targets. Scores at 640x480 after "
                    "bilinear occupancy threshold, no manually drawn box or course placement at inference.",
        "screen_box_xyxy": list(SCREEN), "coarse_grid_yx": list(GRID),
    }


def inspect_rgb(row, detector):
    path = ROOT / row["image_path"]
    if sha256_file(path) != row["image_sha256"]:
        raise ValueError(f"Frozen FLIC RGB changed: {row['key']}")
    with Image.open(path) as source:
        if source.size != (640, 480) or source.mode != "RGB":
            raise ValueError(f"Unexpected FLIC format: {row['key']}")
        pixels = np.asarray(source).copy()
    image_hash = sha256(pixels.tobytes()).hexdigest()
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    qr = None
    # Rotate 90 degrees as a last recovery for detector orientation sensitivity.
    variants = ((gray, 1., False), (cv2.resize(gray, None, fx=1.5, fy=1.5), 1.5, False),
                (cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), 1., True))
    for array, scale, rotated in variants:
        found, points = detector.detect(array)
        if not found:
            continue
        corners = points.reshape(-1, 2) / scale
        if rotated:
            corners = np.column_stack((corners[:, 1], (pixels.shape[0] - 1) - corners[:, 0]))
        center = corners.mean(axis=0)
        expanded = center + 1.2 * (corners - center)
        x0, y0 = np.maximum(0, np.floor(expanded.min(0)).astype(int) - 7)
        x1, y1 = np.minimum([pixels.shape[1], pixels.shape[0]], np.ceil(expanded.max(0)).astype(int) + 8)
        if 24 <= x1 - x0 <= 155 and 24 <= y1 - y0 <= 155:
            qr = [int(k) for k in (x0, y0, x1, y1)]
            break
    if qr is None:
        return image_hash, None, None
    for x0, y0, x1, y1 in (qr, SCREEN):
        pixels[y0:y1, x0:x1] = (114, 114, 114)
    return image_hash, qr, Image.fromarray(pixels)


def letterbox_patch_xy():
    yy, xx = np.meshgrid((np.arange(12) + .5) / 12, (np.arange(16) + .5) / 16, indexing="ij")
    centers = np.asarray([(x, y) for x in np.linspace(0, 1, 6) for y in np.linspace(0, 1, 5)])
    loc = np.stack((xx.reshape(-1), yy.reshape(-1)), axis=1)
    basis = np.exp(-.5 * ((loc[:, None, :] - centers) ** 2).sum(axis=-1) / .11 ** 2)
    return np.column_stack((np.ones(len(loc)), loc, basis)).astype(np.float32)


def encode(rows, device):
    import torch
    from torch.nn.functional import normalize
    from transformers import Dinov2Model

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    detector = cv2.QRCodeDetector()
    dino = Dinov2Model.from_pretrained(DINO, local_files_only=True).to(device).eval()
    by_pixels, redactions, images = defaultdict(list), {}, []
    for index, row in enumerate(rows):
        rgb_hash, qr, image = inspect_rgb(row, detector)
        by_pixels[rgb_hash].append(index)
        redactions[row["key"]] = {"qr_box": qr, "rgb_pixels_sha256": rgb_hash}
        images.append(image)
    duplicate = {i for group in by_pixels.values() if len({rows[i]["capture_day"] for i in group}) > 1 for i in group}
    active = [index for index, image in enumerate(images) if index not in duplicate and image is not None]
    features = []
    spatial = letterbox_patch_xy()
    with torch.inference_mode():
        for start in range(0, len(active), 16):
            temps = [images[i] for i in active[start:start + 16]]
            tensor = torch.stack([letterbox_tensor(im) for im in temps]).to(device)
            tokens = dino(pixel_values=tensor).last_hidden_state[:, 1:].reshape(-1, 16, 16, 384)
            # Fixed aspect-preserving 224x168 content is centered within 224x224; padding is exactly two patch rows.
            local = normalize(tokens[:, 2:14].reshape(-1, 192, 384), dim=-1).float().cpu().numpy()
            colors = np.asarray([cv2.resize(np.asarray(im), (16, 12), interpolation=cv2.INTER_AREA) for im in temps])
            colors = colors.reshape(-1, 192, 3).astype(np.float32) / 127.5 - 1.
            basics = np.broadcast_to(spatial, (len(temps), *spatial.shape))
            features.extend(np.concatenate((basics, colors, 3. * local), axis=-1).astype(np.float32))
    if not features or not np.isfinite(features).all():
        raise ValueError("Empty or invalid patch cache")
    status = ["cross_date_pixel_repeat" if i in duplicate else
              "qr_not_localized" if image is None else "predicted" for i, image in enumerate(images)]
    return np.asarray(features), np.array(active), status, redactions


def course_masks(rows, redactions):
    full, regions, status = [], [], []
    for row in rows:
        path = ROOT / row["mask_path"]
        if sha256_file(path) != row["mask_sha256"]:
            raise ValueError(f"Frozen FLIC mask changed: {row['key']}")
        with Image.open(path) as annotation:
            colors = np.asarray(annotation)
        if colors.shape != (480, 640, 3):
            raise ValueError("Unexpected mask dimensions")
        all_masks = np.asarray([np.all(colors == color, axis=-1) for _, color in CLASS_SPEC.values()])
        truth_count = all_masks.sum(axis=(1, 2))
        usable = [row["counts"][course] == int(count) for course, count in zip(COURSES, truth_count, strict=True)]
        region = np.asarray([cv2.resize(m.astype(np.float32), (16, 12), interpolation=cv2.INTER_AREA)
                             for m in all_masks]).reshape(3, -1).T
        redacted = np.zeros(colors.shape[:2], dtype=bool)
        qr = redactions[row["key"]]["qr_box"]
        for x0, y0, x1, y1 in ((SCREEN, qr) if qr is not None else (SCREEN,)):
            redacted[y0:y1, x0:x1] = True
        full.append(np.packbits(all_masks.reshape(3, -1), axis=1))
        regions.append(region)
        status.append({"actual_area_pixels": truth_count.tolist(), "can_score": usable,
                       "masked_true_food_pixels": (all_masks & redacted).sum(axis=(1, 2)).tolist()})
    return np.asarray(full), np.asarray(regions), status


def per_day_sufficient(features, targets, days, usable):
    daily = {}
    for day in sorted(set(days)):
        select = (days == day) & usable
        x, y = features[select], targets[select]
        if not len(x):
            continue
        design = x.reshape(-1, x.shape[-1])
        outcome = y.reshape(-1, y.shape[-1])
        daily[day] = (x.shape[0], x.shape[1], y.mean(axis=0),
                      (design.T @ design).astype(np.float64) / len(design),
                      (design.T @ outcome).astype(np.float64) / len(design))
    return daily


def forecast(fit_days, daily, matrix, arm, ridge=None):
    subsets = [daily[day] for day in fit_days if day in daily]
    if not subsets:
        raise ValueError("No valid training-tray masks")
    if arm == "position_template":
        template = np.mean([part[2] for part in subsets], axis=0)
        return np.broadcast_to(template, (*matrix.shape[:2], len(COURSES))).copy()
    normal = np.mean([part[3] for part in subsets], axis=0)
    cross = np.mean([part[4] for part in subsets], axis=0)
    penalty = np.eye(normal.shape[0]) * ridge
    penalty[0, 0] = 0.
    head = solve(normal + penalty, cross, assume_a="pos")
    return matrix @ head


def mean_day_skill(predicted, target, groups, known, threshold):
    binary = predicted >= threshold
    actual_area = target.sum(axis=1)
    pred_area = binary.sum(axis=1)
    tiny = pred_area < 2
    binary[tiny] = False
    pred_area[tiny] = 0
    intersection = (binary * target).sum(axis=1)
    values = np.divide(intersection, actual_area + pred_area - intersection,
                       out=np.zeros_like(actual_area, dtype=np.float64), where=actual_area + pred_area > 0)
    values[(actual_area == 0) & (pred_area == 0)] = 1.
    return float(np.mean([values[known & (groups == day)].mean() for day in sorted(set(groups[known]))]))


def choose(days, daily, features, targets, known, fit_days, arm):
    choices = []
    fitting = np.isin(days, fit_days)
    fit_features, fit_targets, fit_known, fit_when = features[fitting], targets[fitting], known[fitting], days[fitting]
    for ridge in ((None,) if arm == "position_template" else RIDGES):
        estimates = np.empty_like(fit_targets)
        for part in range(4):
            held = set(fit_days[part::4])
            held_mask = np.isin(fit_when, list(held))
            estimates[held_mask] = forecast([d for d in fit_days if d not in held], daily,
                                            fit_features[held_mask], arm, ridge)
        selections = []
        for j in range(len(COURSES)):
            contenders = [(mean_day_skill(estimates[:, :, j], fit_targets[:, :, j], fit_when,
                                          fit_known[:, j], cutoff), cutoff) for cutoff in CUTOFFS]
            selections.append(max(contenders, key=lambda key: (key[0], key[1])))
        choices.append((mean([skill for skill, _ in selections]), ridge, selections))
    skill, ridge, cutoffs = max(choices, key=lambda x: (x[0], -(x[1] or 0.)))
    return {"ridge": ridge, "thresholds": [item[1] for item in cutoffs], "inner_date_skill": skill}


def expand_prediction(occupancy, threshold):
    plane = occupancy.reshape(GRID).astype(np.float32)
    if int((plane >= threshold).sum()) < 2:
        return np.zeros((480, 640), dtype=bool)
    return cv2.resize(plane, (640, 480), interpolation=cv2.INTER_LINEAR) >= threshold


def dated_forecasts(features, active, rows, regions, course_infos, development):
    days = np.array([rows[index]["capture_day"] for index in active])
    target = regions[active]
    known = np.asarray([course_infos[index]["can_score"] for index in active])
    daily = per_day_sufficient(features, target, days, known.all(axis=1))
    outputs = np.zeros((len(ARMS), len(active), 192, len(COURSES)), dtype=np.float32)
    cuts = np.zeros((len(ARMS), len(active), len(COURSES)), dtype=np.float32)
    splits, covered = [], np.zeros(len(active), dtype=int)
    for fold in range(5):
        held = development[fold::5]
        fit = [day for day in development if day not in set(held)]
        assert not set(held) & set(fit)
        selected = np.isin(days, held)
        covered += selected
        settings = {}
        for i, arm in enumerate(ARMS):
            settings[arm] = choose(days, daily, features, target, known, fit, arm)
            outputs[i, selected] = forecast(fit, daily, features[selected], arm, settings[arm]["ridge"])
            cuts[i, selected] = settings[arm]["thresholds"]
        splits.append({"fold": fold, "fit_dates": fit, "out_of_fold_dates": held,
                       "train_photos": int(sum(day not in held for day in days)),
                       "evaluation_photos": int(selected.sum()), "settings": settings})
        print("Finished fold", fold + 1, "/", 5, flush=True)
    if not (covered == 1).all() or not np.isfinite(outputs).all():
        raise ValueError("Date folds did not predict each RGB tray exactly once")
    return outputs, cuts, splits


def per_image(rows, cache, active, screen, clinical, full, probabilities, cutoffs):
    by_global = {idx: i for i, idx in enumerate(active)}
    records = []
    for i, row in enumerate(rows):
        info = clinical[i]
        for j, course in enumerate(COURSES):
            base = {"photo": row["key"], "date": row["capture_day"], "course": course,
                    "rgb_status": cache[i], "qr_box": screen[row["key"]]["qr_box"],
                    "actual_pixels": info["actual_area_pixels"][j],
                    "source_valid": info["can_score"][j], "redacted_pixels_true": info["masked_true_food_pixels"][j]}
            truth = np.unpackbits(full[i, j]).reshape(480, 640).astype(bool)
            guesses = {}
            for method, name in enumerate(ARMS):
                prediction = (expand_prediction(probabilities[method, by_global[i], :, j], cutoffs[method, by_global[i], j])
                              if i in by_global else np.zeros_like(truth))
                union = int((prediction | truth).sum())
                guesses[name] = {"pixel_iou": int((prediction & truth).sum()) / union if union else None,
                                 "area_pixels": int(prediction.sum())}
            records.append(base | {"estimates": guesses})
    return records


def summarize(rows):
    report = {}
    for course in COURSES:
        rating = [r for r in rows if r["course"] == course and r["source_valid"]]
        positive = [r for r in rating if r["actual_pixels"] > 0]
        paired = [r for r in positive if r["rgb_status"] == "predicted"]
        absent = [r for r in rating if not r["actual_pixels"]]
        usable_absent = [r for r in absent if r["rgb_status"] == "predicted"]
        coverage = {"true_present": len(positive), "true_absent": len(absent), "paired_present": len(paired),
                    "paired_absent": len(usable_absent), "paired_dates": len({r["date"] for r in paired}),
                    "discarded_bad_color_pixel_count": sum(not r["source_valid"] for r in rows if r["course"] == course),
                    "redacted_gt_fraction_median": median(r["redacted_pixels_true"] / r["actual_pixels"] for r in paired),
                    "redacted_gt_over_5_percent": sum(r["redacted_pixels_true"] / r["actual_pixels"] > .05 for r in paired)}
        results = {}
        for arm in ARMS:
            metric = [r["estimates"][arm]["pixel_iou"] for r in paired]
            date_iou = defaultdict(list)
            rel_area = []
            for r, iou in zip(paired, metric, strict=True):
                date_iou[r["date"]].append(iou)
                rel_area.append(abs(r["estimates"][arm]["area_pixels"] - r["actual_pixels"]) / r["actual_pixels"])
            results[arm] = {"mean_iou_including_all_abstentions": mean(r["estimates"][arm]["pixel_iou"] for r in positive),
                            "mean_iou_paired": mean(metric), "median_iou_paired": median(metric),
                            "day_macro_iou_paired": mean(map(mean, date_iou.values())),
                            "misses_in_all_positive": sum(not r["estimates"][arm]["area_pixels"] for r in positive),
                            "misses_when_analyzed": sum(not r["estimates"][arm]["area_pixels"] for r in paired),
                            "very_low_iou_below_0_1": sum(iou < .1 for iou in metric),
                            "false_regions_among_known_absent": sum(bool(r["estimates"][arm]["area_pixels"]) for r in usable_absent),
                            "median_area_relative_error_paired": median(rel_area),
                            "p90_area_relative_error_paired": float(np.quantile(rel_area, .90))}
        report[course] = coverage | {"results": results}
    return report


def run(source, output, device):
    rows, development, final = prepare_manifest(source)
    plan = protocol(source, development, final, device)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "protocol.json", plan)
    features, active, status, redactions = encode(rows, device)
    atomic_json(output / "photo_coverage.json", {"rows": len(rows), "counts": dict(Counter(status)),
                    "photos": {row["key"]: {"status": status[i], **redactions[row["key"]]} for i, row in enumerate(rows)}})
    full, regions, info = course_masks(rows, redactions)
    probabilities, cutoffs, records = dated_forecasts(features, active, rows, regions, info, development)
    atomic_json(output / "crossfit_folds.json", records)
    with (output / "frozen_probability_maps.npz").open("xb") as stream:
        np.savez_compressed(stream, probabilities=probabilities, cutoffs=cutoffs,
                            ids=np.array([rows[idx]["key"] for idx in active]))
    predictions = per_image(rows, status, active, redactions, info, full, probabilities, cutoffs)
    atomic_json(output / "predictions.json", predictions)
    result = summarize(predictions)
    atomic_json(output / "result.json", {"evaluation": result, "development_photos": len(rows),
                "analyzed_photos": len(active), "development_dates": len(development),
                "untouched_final_dates": len(final), "abstentions": dict(Counter(status)),
                "deployed": False, "protocol_sha256": sha256_file(output / "protocol.json"),
                "predictions_sha256": sha256_file(output / "predictions.json")})
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve(), args.device)
