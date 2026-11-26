"""Freeze and confirm the existing automatic-area FLIC portion method on unused trays."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from study_dfood_roi_depth_mass import ROOT, digest, read, save
from study_flic_rgb_course_localization import CLASS_SPEC, COURSES

SOURCE = ROOT / "data/processed/flic_v1_full_rgb_v1"
PAIRS = ROOT / "data/processed/flic_v1_leftover_pairs_v1"
PLATE = ROOT / "runs/flic_portion_depth_v3"
LOCATOR = ROOT / "runs/flic_rgb_course_localization_v2"
OUT = ROOT / "runs/flic_automatic_area_final_v1"
METHOD = "automatic_area_with_median_fallback"
MEDIAN = "train_course_median"
STAGES = ("development", "final")


def freeze(output):
    source = read(PLATE / "protocol.json")
    photos = read(SOURCE / "photos.json")
    previous_meals = {r["meal_group"] for r in read(PAIRS / "photos.json").values()}
    old = read(LOCATOR / "area_grams_exploratory.json")
    if (old["final_dates_opened"] != 0 or set(source["fit_days"]) & set(source["final_days"])
            or old["paired"] < .65 * old["sources"] or any(
                old["all_paired"]["automatic_rgb_area"][metric]
                > .95 * old["all_paired"]["course_date_weighted_median"][metric]
                for metric in ("mae_g", "day_macro_mae_g")
            )):
        raise ValueError("Area method did not pass the paired development comparison")
    files = [
        Path(__file__), SOURCE / "photos.json", SOURCE / "audit.json", PAIRS / "photos.json",
        PLATE / "protocol.json", PLATE / "development_inputs.json", PLATE / "development_truth.json",
        LOCATOR / "protocol.json", LOCATOR / "area_grams_exploratory.json", LOCATOR / "area_grams_protocol.json",
        ROOT / "runs/flic_leftover_area_test_v1/protocol.json",
        ROOT / "runs/flic_leftover_area_test_v1/predictions.json",
    ]
    for label in ("development_inputs", "development_truth"):
        if digest(PLATE / (label + ".json")) != source[label + "_sha256"]:
            raise ValueError("Frozen development reference file changed")
    prior_rows = read(ROOT / "runs/flic_leftover_area_test_v1/predictions.json")
    for row in prior_rows:
        if photos[row["photo"]]["meal_group"] not in previous_meals:
            raise ValueError("An earlier scored meal is missing from the exclusion")
    withheld = set(source["final_days"])
    candidates = {key: {name: row[name] for name in ("image_path", "image_sha256", "capture_day",
                                                    "meal_group", "width", "height")}
                  for key, row in photos.items() if row["capture_day"] in withheld
                  and row["meal_group"] not in previous_meals}
    ignored = sorted(key for key, row in photos.items() if row["capture_day"] in withheld
                     and row["meal_group"] in previous_meals)
    if len(ignored) != 15 or len(candidates) != 90:
        raise ValueError("Unexpected membership after excluding previously scored trays")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "inference_images.json", candidates)
    plan = {
        "scope": "One actual fixed-camera FLIC tray RGB, automatic first/second/side course regions. "
                 "No manual query region, course weights, tray weights or photographs after eating enter inference. "
                 "Primary weight metrics condition on a source-verified weighed course, and replace missing "
                 "regions with its development course median. The separate automatic-miss metric includes zero "
                 "for missed weighed courses, and visual false positives are audited on source-confirmed absence.",
        "dates": {stage: source[key] for stage, key in zip(STAGES, ("fit_days", "final_days"), strict=True)},
        "exclusion": "Exclude each prior paired-leftover final meal from the entire present final scoring, "
                     "even if its after image or individual course had not been used. Do not inspect new "
                     "final pixel masks or measured grams until automatic area predictions are frozen.",
        "excluded_photos": ignored, "source_holdout_photos": 105, "inference_photos": len(candidates),
        "input_sha256": digest(output / "inference_images.json"),
        "paths_sha256": {str(path.relative_to(ROOT)): digest(path) for path in files},
        "calibration": "Unchanged development area handoff. Fit each course on positive measured development "
                       "grams and source-verified training-mask areas. Balance capture days. For each course use "
                       "weighted medians of log area and grams, a positive log-area/weight slope via eight "
                       "Huber IRLS steps at radius .25, ridge .05 per day, clip slope to [0,1] and input "
                       "area log-ratio to ±1.25. Automatic final areas alone replace ground-truth training areas "
                       "as inference input. No selection on final metrics.",
        "record": "Report exact weighed-target cases, paired usable cases, separate copy of the same-arm "
                  "errors conditional on automatic area, and all-course result with fallback. "
                  "Separately report automatic masses with misses zero, and automatic proposals on "
                  "verified empty class slots. Unknown weight cases are not treated as empty.",
        "success": "Coverage at least 65% of weighed targets, at least 40 retained trays, and at least "
                   "5% lower sample and day-macro MAE vs the day-weighted course median, with "
                   "upper participant-date grouped 95% endpoint of the all-target error "
                   "difference below zero. No deployment change.",
        "source_final_truth_hashes": {label: source[label + "_sha256"] for label in ("final_inputs", "final_truth")},
    }
    save(output / "protocol.json", plan)


def check_plan(output):
    plan = read(output / "protocol.json")
    if (digest(output / "inference_images.json") != plan["input_sha256"] or any(
            digest(ROOT / path) != sha for path, sha in plan["paths_sha256"].items()
    )):
        raise ValueError("Frozen plan changed")
    return plan


def training_models(plan):
    images, truth = (read(PLATE / ("development_" + key + ".json")) for key in ("inputs", "truth"))
    if set(images) != set(truth) or any(row["capture_day"] not in plan["dates"]["development"] for row in images.values()):
        raise ValueError("Training reference is out of role")
    models = {}
    for course in COURSES:
        keys = [key for key in sorted(images) if course in truth[key]]
        days = [images[key]["capture_day"] for key in keys]
        count = Counter(days)
        weight = np.asarray([1 / count[day] for day in days])
        grams = np.asarray([truth[key][course] for key in keys])
        area = np.log([images[key]["courses"][course]["mask_pixels"] for key in keys])
        def date_weighted_median(values):
            order = np.argsort(values, kind="stable")
            index = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
            return float(values[order[index]])
        size_center = date_weighted_median(area)
        grams_center = date_weighted_median(grams)
        x, y = area - size_center, np.log(grams / grams_center)
        slope = 0.
        for _ in range(8):
            adjusted = weight * np.minimum(1., .25 / np.maximum(np.abs(y - slope * x), 1e-9))
            slope = float(np.clip((adjusted * x * y).sum() / ((adjusted * x**2).sum() + .05 * weight.sum()), 0., 1.))
        models[course] = {"median": grams_center, "log_area": size_center, "slope": slope, "training": len(keys)}
    return models


def metric(rows, key):
    by_day = defaultdict(list)
    for row in rows:
        by_day[row["day"]].append(abs(row["grams"] - row[key]))
    errors = [e for values in by_day.values() for e in values]
    return {"courses": len(errors), "trays": len({row["photo"] for row in rows}), "dates": len(by_day),
            "mae_g": mean(errors), "day_macro_mae_g": mean(map(mean, by_day.values())),
            "p90_g": float(np.quantile(errors, .90))}


def interval(rows, method, ref):
    groups = defaultdict(list)
    for row in rows:
        groups[row["day"]].append(abs(row["grams"] - row[method]) - abs(row["grams"] - row[ref]))
    dates = sorted(groups)
    sizes = np.asarray([len(groups[day]) for day in dates])
    sums = np.asarray([sum(groups[day]) for day in dates])
    index = np.random.default_rng(20261125).integers(0, len(sizes), (5000, len(sizes)))
    return np.quantile(sums[index].sum(1) / sizes[index].sum(1), [.025, .975]).tolist()


def score(output, automatic_path):
    if (output / "result.json").exists():
        raise FileExistsError("Final score already calculated")
    plan = check_plan(output)
    local = read(output / "inference_images.json")
    extraction = read(automatic_path.parent / "protocol.json")
    rows = read(automatic_path)
    if extraction.get("inference_images_sha256") != plan["input_sha256"] or rows.keys() != local.keys():
        raise ValueError("Final automatic proposals do not cover the frozen RGB population")
    extraction_hash = digest(automatic_path)
    for key, photo in local.items():
        predicted = rows[key]
        if (photo["image_sha256"] != predicted["image_sha256"] or set(predicted["areas"]) != set(COURSES)
                or digest(ROOT / photo["image_path"]) != photo["image_sha256"]):
            raise ValueError("Final proposal or image digest changed")
        width, height = photo["width"], photo["height"]
        if any(type(area) is not int or area < 0 or area > width * height
               or area and predicted["status"] != "predicted" for area in predicted["areas"].values()):
            raise ValueError("Unusable final automatic proposal dimensions or state")
    for label, expected in plan["source_final_truth_hashes"].items():
        if digest(PLATE / (label + ".json")) != expected:
            raise ValueError("Frozen held-out truth source changed")
    save(output / "outcome_access.json", {"automatic_areas_sha256": extraction_hash,
                                         "protocol_sha256": digest(output / "protocol.json")})
    answers = read(PLATE / "final_truth.json")
    source = read(SOURCE / "answer_key.json")
    annotations = read(PLATE / "final_inputs.json")
    models = training_models(plan)
    predictions, absent = [], defaultdict(Counter)
    for key, item in local.items():
        photo_info = source[key]
        if item["image_sha256"] != photo_info["image_sha256"] or annotations[key]["image_sha256"] != item["image_sha256"]:
            raise ValueError("Truth and RGB photo are not the same released item")
        mask = ROOT / photo_info["mask_path"]
        if digest(mask) != photo_info["mask_sha256"]:
            raise ValueError("Held-out mask source changed")
        with Image.open(mask) as decoded:
            colors = np.asarray(decoded.convert("RGB"))
        for course in COURSES:
            hinted_area = rows[key]["areas"][course]
            true_pixels = int(np.all(colors == CLASS_SPEC[course][1], axis=2).sum())
            if not true_pixels:
                absent[course]["mask_absence"] += 1
                absent[course]["false_positive"] += int(bool(hinted_area))
            if course not in answers[key]:
                continue
            actual_area = annotations[key]["courses"][course]["mask_pixels"]
            grams = answers[key][course]
            if true_pixels != actual_area or grams <= 0:
                raise ValueError("Source independently audited grams do not match released mask")
            params = models[course]
            med = params["median"]
            visual = float(med * np.exp(params["slope"] * np.clip(
                np.log(hinted_area) - params["log_area"], -1.25, 1.25))) if hinted_area else None
            predictions.append({"photo": key, "day": item["capture_day"], "course": course, "grams": grams,
                                "source_mask_pixels": actual_area, "automatic_area_pixels": hinted_area,
                                "detector_status": rows[key]["status"], MEDIAN: med, METHOD: visual if visual is not None else med,
                                "automatic_only_misses_zero": visual if visual is not None else 0.})
    arms = (MEDIAN, METHOD, "automatic_only_misses_zero")
    paired = [row for row in predictions if row["automatic_area_pixels"]]
    report = {key: metric(predictions, key) for key in arms}
    delta = interval(predictions, METHOD, MEDIAN)
    enough = len(paired) >= .65 * len(predictions) and len({r["photo"] for r in paired}) >= 40
    gate = enough and delta[1] < 0 and all(report[METHOD][metric] <= .95 * report[MEDIAN][metric]
                                          for metric in ("mae_g", "day_macro_mae_g"))
    save(output / "predictions.json", predictions)
    save(output / "result.json", {
        "metrics": report, "matched_automatic": {key: metric(paired, key) for key in arms[:2]},
        "by_course": {c: {arm: metric([r for r in predictions if r["course"] == c], arm) for arm in arms}
                      for c in COURSES},
        "covered_courses": len(paired), "eligible_courses": len(predictions), "missing": len(predictions)-len(paired),
        "detector_status_by_tray": dict(Counter(row["status"] for row in rows.values())),
        "absent_course_masks": absent, "training_models": models,
        "ordinary_MAE_delta_95_g": delta, "gate_passed": bool(gate), "deployed": False,
        "protocol_sha256": digest(output / "protocol.json"), "automatic_areas_sha256": extraction_hash,
        "predictions_sha256": digest(output / "predictions.json"),
    })
    print("Coverage", len(paired), "/", len(predictions), "MAE", {k: v["mae_g"] for k, v in report.items()},
          "gate", bool(gate), "delta", delta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--automatic", type=Path)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze(args.output)
    elif args.automatic is None:
        cli.error("Pass the separately frozen automatic area JSON")
    else:
        score(args.output, args.automatic)
