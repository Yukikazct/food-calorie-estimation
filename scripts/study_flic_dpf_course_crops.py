"""Compare frozen DPF course crops with automatic RGB area on development dates."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import time

import cv2
import numpy as np
from PIL import Image
import torch

from evaluate_dpf_food_mass import FILES, build_predictor, digest
from study_flic_rgb_course_localization import ARMS as LOCALIZERS, COURSES, ROOT, SCREEN, expand_prediction


LOCALIZATION = ROOT / "runs/flic_rgb_course_localization_v2"
WEIGHED = ROOT / "runs/flic_portion_depth_v2"
OUT = ROOT / "runs/flic_dpf_course_crops_v1"
METHODS = ("course_median", "automatic_area", "dpf_public", "dpf_calibrated")
SEED = "flic-dpf-course-crops-v1:"
BOOTSTRAP_REPS = 4000


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    contents = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path.exists():
        if path.read_text() != contents:
            raise ValueError(f"Frozen file changed: {path}")
    else:
        temp = path.with_suffix(".pending")
        temp.write_text(contents)
        temp.replace(path)


def rect(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return [x, y, x + w, y + h] if w and h else None


def check_rect(box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480):
        raise ValueError(f"Invalid native FLIC rectangle: {box}")
    return [int(v) for v in box]


def make_plan(output):
    paths = {key: root / filename for key, root, filename in (
        ("locator", LOCALIZATION, "protocol.json"), ("folds", LOCALIZATION, "crossfit_folds.json"),
        ("coverage", LOCALIZATION, "photo_coverage.json"), ("maps", LOCALIZATION, "frozen_probability_maps.npz"),
        ("locator_predictions", LOCALIZATION, "predictions.json"), ("area", LOCALIZATION, "area_grams_predictions.json"),
        ("locator_audit", LOCALIZATION, "independent_verification.json"), ("weight_plan", WEIGHED, "protocol.json"),
        ("inputs", WEIGHED, "development_inputs.json"), ("weights", WEIGHED, "development_truth.json"),
    )}
    sums = {key: digest(path) for key, path in paths.items()}
    locator, weight, prior_audit = (read(paths[k]) for k in ("locator", "weight_plan", "locator_audit"))
    days = set(locator["development_dates"])
    final = set(locator["untouched_final_dates"])
    if (len(days) != 17 or len(final) != 5 or days & final or days != set(weight["fit_days"])
            or final != set(weight["final_days"]) or sums["maps"] != prior_audit["maps_sha256"]
            or not prior_audit["verified"] or prior_audit["fold_dates_cross_verified"] != len(days)
            or sums["inputs"] != weight["development_inputs_sha256"]
            or sums["weights"] != weight["development_truth_sha256"]
            or list(SCREEN) != locator["screen_box_xyxy"]):
        raise ValueError("Frozen FLIC source, maps or date split failed verification")
    folds = read(paths["folds"])
    fold_by_day = {d: r for r in folds for d in r["out_of_fold_dates"]}
    if (set(fold_by_day) != days or sum(len(r["out_of_fold_dates"]) for r in folds) != len(days)
            or any(set(r["fit_dates"]) != days - set(r["out_of_fold_dates"]) for r in folds)):
        raise ValueError("Date folds are not an exact out-of-fold partition")
    rgb_audit = read(paths["coverage"])["photos"]
    inputs, masses = read(paths["inputs"]), read(paths["weights"])
    if set(inputs) != set(rgb_audit) or set(inputs) != set(masses):
        raise ValueError("FLIC development manifests disagree")
    prior = {(row["photo"], row["course"]): row for row in read(paths["locator_predictions"])}
    areas = {(row["photo"], course): row for course, rows in read(paths["area"]).items() for row in rows}
    with np.load(paths["maps"], allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()
        arm = LOCALIZERS.index("dino_patch_xy")
        probabilities = arrays["probabilities"][arm]
        cutoffs = arrays["cutoffs"][arm]
    index = {name: i for i, name in enumerate(ids)}
    if len(index) != len(ids) or set(index) != {p for p, r in rgb_audit.items() if r["status"] == "predicted"}:
        raise ValueError("Saved OOF map photo IDs differ from reviewed RGB coverage")

    targets, jobs = [], {}
    for photo, source in sorted(inputs.items()):
        day = source["capture_day"]
        if day not in days or not photo.startswith(day + "_"):
            raise ValueError("Unexpected photo date outside development")
        fold = fold_by_day[day]
        qr = rgb_audit[photo]["qr_box"]
        if qr is not None:
            check_rect(qr)
        if (photo in index) != (qr is not None) or set(masses[photo]) != set(source["courses"]):
            raise ValueError("Recipe, weights or redaction do not align")
        for course, annotation in source["courses"].items():
            target_key = (photo, course)
            j = COURSES.index(course)
            audit = prior[target_key]
            area_prior = areas[target_key]
            if (audit["date"] != day or area_prior["date"] != day or not audit["source_valid"]
                    or audit["actual_pixels"] != annotation["mask_pixels"] or not audit["actual_pixels"]
                    or audit["qr_box"] != qr or area_prior["base_measured_grams"] != masses[photo][course]
                    or masses[photo][course] <= 0):
                raise ValueError(f"Unverified FLIC portion identity: {target_key}")
            targets.append({"photo": photo, "date": day, "course": course, "fold": fold["fold"],
                            "auto_box": None, "training_box": None,
                            "mass_g": masses[photo][course], "course_median": area_prior["course_date_weighted_median"],
                            "automatic_area": area_prior["automatic_rgb_area"], "automatic_area_px": 0,
                            "auto_status": "qr_not_localized"})
            if photo not in index:
                continue
            i = index[photo]
            if not np.isclose(cutoffs[i, j], fold["settings"]["dino_patch_xy"]["thresholds"][j]):
                raise ValueError("Map threshold differs from the enclosing date fold")
            mask = expand_prediction(probabilities[i, :, j], cutoffs[i, j])
            pixels = int(mask.sum())
            if pixels != audit["estimates"]["dino_patch_xy"]["area_pixels"] or bool(pixels) != (area_prior["automatic_rgb_area"] is not None):
                raise ValueError(f"Auto mask reconstruction disagrees: {target_key}")
            auto, oracle = rect(mask), check_rect(annotation["bbox_xyxy"])
            target = targets[-1]
            target.update({"auto_status": "proposed" if auto else "missing_automatic_region", "automatic_area_px": pixels})
            for variant, box in (("auto_box", auto), ("training_box", oracle)):
                if box is None:
                    continue
                box = check_rect(box)
                job_id = photo + "/" + ",".join(map(str, box))
                target[variant] = job_id
                jobs.setdefault(job_id, {"photo": photo, "course": course, "date": day, "fold": fold["fold"],
                                         "image_path": source["image_path"], "image_sha256": source["image_sha256"],
                                         "rgb_pixels_sha256": rgb_audit[photo]["rgb_pixels_sha256"], "qr_box": qr, "box": box})

    if len(targets) != 650 or sum(bool(r["auto_box"]) for r in targets) != 616 or len(areas) != len(targets):
        raise ValueError("Development weighed target or detected region denominator changed")
    output.mkdir(parents=True, exist_ok=True)
    save(output / "protocol.json", {
        "model": "T0MYYY/dpf-nutrition at 05850dd44c18c12e2af4bfd7ff17e570164ea098",
        "model_files": {str(path.relative_to(ROOT)): digest_value for path, digest_value in FILES.items()},
        "source_hashes": {str(path.relative_to(ROOT)): sums[key] for key, path in paths.items()},
        "predictor_sha256": digest(ROOT / "scripts/evaluate_dpf_food_mass.py"), "extractor_sha256": digest(Path(__file__)),
        "development_dates": sorted(days), "sealed_dates": sorted(final), "date_folds": folds,
        "source": "Only previously audited development inputs and 650 scale-weighed courses. No final images, masks or labels.",
        "crop": "Original tight axis-aligned bounding rectangle of the full selected mask, no extra padding, no mask fill. "
                "Exactly the same released DPF preprocessing including predicted relative depth for both crop roles. "
                "Before cropping, obscure the saved QR box and fixed electronic screen with RGB 114. Never decode either.",
        "query": "Use only frozen held-date DINO+position auto mask in the outer date fold. The area arm replays the same "
                 "auto mask from the original frozen mass handoff, which fits robust log mass on true train-date mask areas.",
        "calibration": "Within each outer fold and class, fit one scale by taking the median of the within-day medians of "
                       "weighed grams divided by positive raw DPF grams. Fit from audited source rectangles on training dates only; "
                       "the other folds' auto masks could depend on held-day segmentation labels. Apply the factor to raw "
                       "automatic-query crop grams as emitted, including nonpositive raw predictions. No date or dish input to DPF.",
        "fallback": "When a query has no frozen automatic region, the area and DPF reporting policy backs off to the training "
                    "class median. Primary paired comparisons use all located, scale-weighed portions, without IoU filtering.",
        "interval": f"Paired absolute-error differences in grams by resampling whole development dates {BOOTSTRAP_REPS} times.",
        "pilot": "Optional CPU smoke, not a performance sample. Within fixed groups hash order is independent of weights.",
        "target_counts": {"weighed": len(targets), "automatic": sum(bool(r["auto_box"]) for r in targets),
                          "training_box": sum(bool(r["training_box"]) for r in targets), "unique_dpf_crops": len(jobs)},
    })
    save(output / "targets.json", targets)
    save(output / "crop_plan.json", jobs)
    print(json.dumps(read(output / "protocol.json")["target_counts"]), flush=True)


def open_crop(source):
    path = ROOT / source["image_path"]
    if path.name != source["photo"] or digest(path) != source["image_sha256"]:
        raise ValueError(f"Source photo changed: {source['photo']}")
    with Image.open(path) as photo:
        if photo.mode != "RGB" or photo.size != (640, 480):
            raise ValueError("Unexpected FLIC source image")
        pixels = np.asarray(photo).copy()
    if sha256(pixels.tobytes()).hexdigest() != source["rgb_pixels_sha256"]:
        raise ValueError(f"Decoded source pixels changed: {source['photo']}")
    for rectangle in (source["qr_box"], SCREEN):
        x0, y0, x1, y1 = check_rect(rectangle)
        pixels[y0:y1, x0:x1] = 114
    x0, y0, x1, y1 = source["box"]
    return Image.fromarray(pixels[y0:y1, x0:x1])


def rank(value):
    return sha256((SEED + value).encode()).hexdigest()


def inference(output, device, pilot):
    plan_path = output / "crop_plan.json"
    jobs = read(plan_path)
    if pilot:
        targets = read(output / "targets.json")
        options = defaultdict(set)
        test_folds = set(sorted({row["fold"] for row in targets}, key=lambda v: rank(str(v)))[:2])
        for row in targets:
            if row["fold"] in test_folds:
                for variant in ("auto_box", "training_box"):
                    if row[variant]:
                        options[row["fold"], row["course"], variant].add(row[variant])
        ids = {min(values, key=rank) for values in options.values()}
    else:
        ids = set(jobs)
    ordered = sorted(ids, key=rank)
    journal = output / ("pilot_predictions.jsonl" if pilot else "dpf_predictions.jsonl")
    save(journal.with_suffix(".protocol.json"), {"device": device, "torch": str(torch.__version__), "pilot": pilot,
                                                 "plan_sha256": digest(plan_path), "ids": ordered})
    prior = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [row["crop"] for row in prior] != ordered[:len(prior)]:
        raise ValueError("Saved DPF predictions differ from the frozen crop order")
    if len(prior) == len(ordered):
        return
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    predict, keys = build_predictor(device)
    tic = time.monotonic()
    with torch.inference_mode(), journal.open("a") as stream:
        for position, crop_id in enumerate(ordered[len(prior):], len(prior) + 1):
            grams = predict(open_crop(jobs[crop_id]))
            if not np.isfinite(grams):
                raise RuntimeError(f"Nonfinite DPF estimate for {crop_id}")
            stream.write(json.dumps({"crop": crop_id, "raw_grams": grams}) + "\n")
            stream.flush()
            if position % 25 == 0 or position == len(ordered):
                print(f"{position}/{len(ordered)} crops, {time.monotonic() - tic:.1f}s, {keys} checkpoint keys", flush=True)


def metrics(rows, arm):
    grouped, values = defaultdict(list), []
    for row in rows:
        err = abs(row[arm] - row["mass_g"])
        values.append(err)
        grouped[row["date"]].append(err)
    return {"mae_g": mean(values), "date_macro_mae_g": mean(map(mean, grouped.values())),
            "median_ae_g": median(values), "p90_ae_g": float(np.quantile(values, .9))}


def intervals(rows, method, baseline):
    differences = defaultdict(list)
    for row in rows:
        actual = row["mass_g"]
        differences[row["date"]].append(abs(row[method] - actual) - abs(row[baseline] - actual))
    totals = np.asarray([(sum(deltas), len(deltas)) for _, deltas in sorted(differences.items())])
    sampled = totals[np.random.default_rng(42).integers(0, len(totals), size=(BOOTSTRAP_REPS, len(totals)))]
    sums = sampled.sum(axis=1)
    return {"mae_difference_g_ci95": np.quantile(sums[:, 0] / sums[:, 1], [.025, .975]).tolist(),
            "date_macro_mae_difference_g_ci95": np.quantile((sampled[:, :, 0] / sampled[:, :, 1]).mean(axis=1),
                                                               [.025, .975]).tolist()}


def score(output):
    targets, jobs, protocol = (read(output / f"{k}.json") for k in ("targets", "crop_plan", "protocol"))
    journal = output / "dpf_predictions.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    raw = {r["crop"]: r["raw_grams"] for r in rows}
    if len(rows) != len(raw) or set(raw) != set(jobs) or not all(np.isfinite(gram) for gram in raw.values()):
        raise ValueError("Complete, valid DPF predictions required for the frozen comparison")
    fit = {}
    for fold in protocol["date_folds"]:
        allowed = set(fold["fit_dates"])
        for course in COURSES:
            ratios = defaultdict(list)
            for row in targets:
                value = raw.get(row["training_box"])
                if row["date"] in allowed and row["course"] == course and value is not None and value > 0:
                    ratios[row["date"]].append(row["mass_g"] / value)
            fit[fold["fold"], course] = {"factor": median(map(median, ratios.values())),
                                        "dates": len(ratios), "portions": sum(map(len, ratios.values()))}
    for row in targets:
        located = row["auto_box"] is not None
        raw_value = raw[row["auto_box"]] if located else None
        row["dpf_public"] = raw_value
        row["dpf_calibrated"] = raw_value * fit[row["fold"], row["course"]]["factor"] if located else None

    report = {}
    comparisons = (("dpf_public", "automatic_area"), ("dpf_calibrated", "automatic_area"),
                   ("dpf_calibrated", "dpf_public"), ("dpf_calibrated", "course_median"))
    for course in ("all", *COURSES):
        all_rows = [row for row in targets if course == "all" or row["course"] == course]
        paired = [row for row in all_rows if row["auto_box"]]
        policy = [row if row["auto_box"] else row | {arm: row["course_median"] for arm in METHODS} for row in all_rows]
        report[course] = {"weighed_portions": len(all_rows), "paired_portions": len(paired),
                          "paired_dates": len({r["date"] for r in paired}), "auto_status": dict(Counter(r["auto_status"] for r in all_rows)),
                          "nonpositive_dpf_public": sum(r["dpf_public"] <= 0 for r in paired),
                          "paired": {arm: metrics(paired, arm) for arm in METHODS},
                          "fallback_policy": {arm: metrics(policy, arm) for arm in METHODS},
                          "paired_differences": {a + "_minus_" + b: intervals(paired, a, b) for a, b in comparisons}}
    save(output / "scored_rows.json", targets)
    result = {"development": report, "calibration": {f"{i}/{c}": value for (i, c), value in fit.items()},
              "final_dates_opened": 0, "protocol_sha256": digest(output / "protocol.json"),
              "dpf_predictions_sha256": digest(journal), "scored_rows_sha256": digest(output / "scored_rows.json")}
    save(output / "result.json", result)
    print(json.dumps(result["development"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "infer", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--pilot", action="store_true", help="Run only the small image inference smoke sample")
    args = parser.parse_args()
    if args.stage == "plan":
        make_plan(args.output)
    elif args.stage == "infer":
        inference(args.output, args.device, args.pilot)
    else:
        score(args.output)
