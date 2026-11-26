"""Measure whether plate alignment stabilizes actual single-photo rice weights."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from study_dfood_rice_broad_anchor import create_anchor, crossfit, fitted
from study_dfood_rgb_rice_localization import (
    DISK, GRID, HISTORY, OUT as ROI_RUN, PLATES, ROOT, cohort, digest, fit_heatmap,
    observed, read, read_features, save, stable, summary,
)
from study_dfood_rim_view_consistency import OUT as VIEW_RUN, read_plate_box, rim_estimate

OUT = ROOT / "runs/dfood_rim_mass_calibration_v1"
PENALTIES = (.1, .5, 2.)
ARMS = {
    "image_area": ("log_image_area",),
    "box_area": ("log_box_area",),
    "rim_area": ("log_rim_area",),
    "rim_area_aspect": ("log_rim_area", "log_rim_aspect"),
}
FALLBACK = "same_food_median"
MODEL_ROLES = ("mask_train", "mass_train", "mass_development")
CROP_FRACTION = DISK.sum() / GRID**2
CORRECTION_LIMIT = math.log(2.)


def protocol(data):
    roi = read(ROI_RUN / "result.json")
    if digest(ROI_RUN / "rgb_patches.npz") != roi["features_sha256"]:
        raise ValueError("The frozen rice ROI feature file changed")
    views = read(VIEW_RUN / "result.json")
    if (digest(VIEW_RUN / "frames.json") != views["saved_frames_sha256"]
            or digest(VIEW_RUN / "pairs.json") != views["saved_pairs_sha256"]
            or digest(VIEW_RUN / "protocol.json") != views["protocol_sha256"]):
        raise ValueError("The fixed same-meal comparison changed")
    files = (
        Path(__file__), Path(__file__).with_name("study_dfood_rim_view_consistency.py"),
        Path(__file__).with_name("study_dfood_rice_broad_anchor.py"),
        Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
        HISTORY / "cohort_receipt.json", HISTORY / "cohort_train.jsonl", HISTORY / "cohort_development.jsonl",
        ROI_RUN / "result.json", ROI_RUN / "protocol.json", VIEW_RUN / "protocol.json", VIEW_RUN / "result.json",
    )
    past = read(ROI_RUN / "protocol.json")["plate_feature_receipts"]
    ids = sorted({r["source_photo"] for role in MODEL_ROLES for r in data[role]})
    ids = sorted(set(ids) | set(read(VIEW_RUN / "frames.json")))
    hashes = {key: digest(PLATES / f"{key}.npz") for key in ids}
    if any(past[key] != hashes[key] for role in MODEL_ROLES for row in data[role]
           if (key := row["source_photo"])):
        raise ValueError("A frozen DFood plate box input changed")
    return {
        "question": "Does dividing the same automatic rice region by an image, plate box, or fitted plate "
                    "rim improve grams, as distinct from improving area repeatability?",
        "scope": "Original DFood-TJ development participants. Known rice type in a weighed mixed meal. "
                 "Single RGB inference; no known full meal grams, past measured grams, metric reference or "
                 "true segmentation supplied. No held-out scoring or deployment.",
        "isolation": "Use already audited meal, participant, near-image and foreground separation. "
                     "Fit DINO rice segmentation with the previous training-only parameters. "
                     "For selection, each held participant fold is excluded from all of its feature "
                     "fitting; fit-region predictions on remaining participants are cross-fitted again. "
                     "For development, weight calibration sees only training participants.",
        "geometry": "Start with the identical soft automatic DINO region area. Divide by source "
                    "image area, original detector's plate box area or gradient-consensus ellipse area. "
                    "An additional ellipse arm provides the foreshortening proxy minor/major axis ratio "
                    "computed in image pixels. This is projected geometry, without metric scale or homography.",
        "comparison": "Tune penalty by fitting-participant macro MAE, then portion MAE, for every arm. "
                      "For a controlled comparison, fit every arm on the same rows with both ROI and "
                      "acceptable ellipse. At prediction, the image/box arms emit their own estimate if "
                      "ROI is available, the ellipse arms fall back to the matched box method without "
                      "an ellipse, and any missing ROI falls back to the full training same-rice median. "
                      "Compare both all rows and ellipse-covered rows. Use the same constrained log "
                      "residual head from the earlier rice-area study and a correction factor in [.5, 2].",
        "diagnostics": "Measure predicted gram jitter on existing frozen same-rice, same-meal "
                       "two-view rows separately. On distinct same-person, same-rice development "
                       "meals compare predicted changes against the first recorded measurement. Also "
                       "report direction and change MAE for >=20g absolute real changes.",
        "gate": "One ellipse arm chosen by training only. It needs at least 40 dev meals, 8 people, "
                "65% ellipse coverage, at least 5% lower ordinary and person MAEs than both the "
                "training median and matched box, and below-zero upper clustered interval "
                "for ordinary error difference against both on all rows.",
        "ridge": list(PENALTIES),
        "inputs": {str(path.relative_to(ROOT)): digest(path) for path in files},
        "region_cache_sha256": roi["features_sha256"],
        "plate_cache_hashes": hashes,
    }


def image_geometry(keys, protocol_spec, output):
    old = read(VIEW_RUN / "frames.json")
    data = {}
    for index, key in enumerate(keys, start=1):
        if digest(PLATES / f"{key}.npz") != protocol_spec["plate_cache_hashes"][key]:
            raise ValueError("Changed image metadata")
        image, box = read_plate_box(key)
        rim = old[key]["rim"] if key in old else rim_estimate(image, box, key)
        width, height = math.ceil(box[2]) - math.floor(box[0]), math.ceil(box[3]) - math.floor(box[1])
        row = {"image_area": image.width * image.height, "box_area": width * height,
               "rim_status": rim["status"]}
        if rim["status"] == "fit":
            angle = math.radians(rim["ellipse"][2])
            basis = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            transformed = np.diag(rim["plate_wh"]) @ basis @ np.diag(rim["ellipse"][1])
            major, minor = np.linalg.svd(transformed, compute_uv=False)
            row.update(rim_area=rim["area_pixels"], aspect=float(minor / major))
        data[key] = row
        if index % 100 == 0:
            print("Read rim geometry", index, "/", len(keys), flush=True)
    save(output / "geometry.json", {"rows": data, "protocol_sha256": digest(output / "protocol.json")})


def feature_row(relative_box_area, metadata):
    area = relative_box_area * metadata["box_area"]
    inputs = {
        "log_image_area": math.log(area / metadata["image_area"]),
        "log_box_area": math.log(relative_box_area),
    }
    if "rim_area" in metadata:
        inputs.update(log_rim_area=math.log(area / metadata["rim_area"]),
                      log_rim_aspect=math.log(metadata["aspect"]))
    return inputs


def with_geometry(observations, geometry):
    result = {}
    for row in observations:
        key = row["source_photo"]
        relative_box_area = math.exp(row["log_area"]) * CROP_FRACTION
        result[key] = {**row, **feature_row(relative_box_area, geometry[key])}
    return result


def predictions_for(rows, observation, broad, fits):
    predictions = []
    for row in rows:
        key, rice = row["source_photo"], row["food_id"]
        base = broad[rice]
        inputs = observation.get(key)
        result = {"photo": key, "group": row["group"], "meal": row["meal"], "food_id": rice,
                  "grams": row["grams"], "ordinal": row.get("ordinal"),
                  "has_roi": inputs is not None, "has_rim": inputs is not None and "log_rim_area" in inputs,
                  FALLBACK: base}
        for arm, (centers, beta) in fits.items():
            fields = ARMS[arm]
            if inputs is None:
                result[arm] = base
            elif arm.startswith("rim_") and not result["has_rim"]:
                result[arm] = result["box_area"]
            else:
                delta = (np.asarray([inputs[field] for field in fields]) - centers[rice]) @ beta
                result[arm] = float(base * np.exp(np.clip(delta, -CORRECTION_LIMIT, CORRECTION_LIMIT)))
        predictions.append(result)
    return predictions


def paired_interval(rows, method, reference):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(abs(row["grams"] - row[method]) - abs(row["grams"] - row[reference]))
    counts = np.array([len(groups[key]) for key in sorted(groups)])
    sums = np.array([sum(groups[key]) for key in sorted(groups)])
    drawn = np.random.default_rng(20261125).integers(0, len(groups), (5000, len(groups)))
    return np.quantile(sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1), [.025, .975]).tolist()


def configs_for(train, annotated, feature_rows, origin, geometry, original):
    trials = {arm: {p: [] for p in PENALTIES} for arm in ARMS}
    people = sorted({row["group"] for row in train}, key=lambda key: stable(f"rim-calibrate/{key}"))
    for count in range(5):
        held = set(people[count::5])
        fit_rows = [row for row in train if row["group"] not in held]
        check = [row for row in train if row["group"] in held]
        roi_fit = [row for row in annotated if row["group"] not in held]
        observed_fit = with_geometry(crossfit(fit_rows, roi_fit, feature_rows, origin, 4), geometry)
        common = [row for row in observed_fit.values() if "log_rim_area" in row]
        baseline = create_anchor([row for row in original if row["person"] not in held])
        roi_head = fit_heatmap(roi_fit, feature_rows, origin["roi_ridge"])
        observed_check = with_geometry(observed(check, feature_rows, roi_head, origin["roi_cutoff"]), geometry)
        for penalty in PENALTIES:
            fits = {arm: fitted(common, fields, baseline, penalty) for arm, fields in ARMS.items()}
            results = predictions_for(check, observed_check, baseline, fits)
            for arm in ARMS:
                trials[arm][penalty].extend(results)
    stats = {arm: {p: summary(rows, arm) for p, rows in values.items()} for arm, values in trials.items()}
    chosen = {arm: min(values, key=lambda p: (values[p]["participant_mae_g"], values[p]["mae_g"], p))
              for arm, values in stats.items()}
    best = min(("rim_area", "rim_area_aspect"),
               key=lambda arm: (stats[arm][chosen[arm]]["participant_mae_g"], stats[arm][chosen[arm]]["mae_g"], arm))
    return stats, chosen, best


def changes(rows, methods):
    by_person = defaultdict(list)
    for row in rows:
        if row["ordinal"] is not None:
            by_person[row["group"], row["food_id"]].append(row)
    cases = []
    for track in by_person.values():
        first, *history = sorted(track, key=lambda row: row["ordinal"])
        for current in history:
            real = current["grams"] - first["grams"]
            if real:
                cases.append({"photo": current["photo"], "first": first["photo"], "group": current["group"],
                              "meal": current["meal"], "difference_g": real,
                              **{name: current[name] - first[name] for name in methods}})
    return cases


def change_scores(rows, methods):
    return {method: {"count": len(rows), "participants": len({r["group"] for r in rows}),
                     "mae_g": mean(abs(row[method] - row["difference_g"]) for row in rows),
                     "correct_sign": sum(row[method] * row["difference_g"] > 0 for row in rows)}
            for method in methods}


def view_jitter(rows, geometry, broad, fits, roi_values):
    current = {row["photo"]: row for row in rows}
    earlier_pair = read(VIEW_RUN / "pairs.json")
    areas = read(VIEW_RUN / "frames.json")
    results = []
    for pair in earlier_pair:
        main = current[pair["photo"]]
        other = pair["alternate"]
        if (main["group"], main["meal"], main["food_id"]) != (pair["group"], pair["meal"], pair["food_id"]):
            raise ValueError("Mismatch between the frozen serving and zero-change view")
        if dict(pair["grams_signature"])[main["food_id"]] != main["grams"]:
            raise ValueError("Zero-change source has mismatched weighed signatures")
        primary, secondary = (areas[pair[name]]["area_over_plate_box"] for name in ("photo", "alternate"))
        if primary is None or secondary is None or pair["photo"] not in roi_values:
            continue
        if not math.isclose(feature_row(primary, geometry[pair["photo"]])["log_box_area"],
                            roi_values[pair["photo"]]["log_box_area"], abs_tol=1e-6):
            raise ValueError("Plate and rice region reference inputs are inconsistent")
        alt_row = dict(main, source_photo=other)
        observation = {other: feature_row(secondary, geometry[other])}
        alternative, = predictions_for([alt_row], observation, broad, fits)
        results.append({"photo": main["photo"], "alternate": other, "group": main["group"], "meal": main["meal"],
                        "has_both_rims": main["has_rim"] and alternative["has_rim"],
                        "absolute_jitter": {arm: abs(main[arm] - alternative[arm]) for arm in ARMS}})
    return results


def evaluate(data, output, spec):
    if (output / "result.json").exists():
        raise FileExistsError("Study already evaluated")
    evidence = read(output / "geometry.json")
    if evidence["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("Changed geometry protocol")
    geometry = evidence["rows"]
    origin = read(ROI_RUN / "result.json")
    feature_rows = read_features(ROI_RUN)
    annotated = [r for r in data["mask_train"] if r["source_photo"] in feature_rows
                 and feature_rows[r["source_photo"]][2].sum() >= 3]
    train, development = data["mask_train"] + data["mass_train"], data["mass_development"]
    original = [json.loads(line) for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines()]
    cv_results, selected, primary = configs_for(train, annotated, feature_rows, origin, geometry, original)
    broad = create_anchor(original)
    observed_fit = with_geometry(crossfit(train, annotated, feature_rows, origin, 5), geometry)
    region = fit_heatmap(annotated, feature_rows, origin["roi_ridge"])
    observed_test = with_geometry(observed(development, feature_rows, region, origin["roi_cutoff"]), geometry)
    common_fit = [row for row in observed_fit.values() if "log_rim_area" in row]
    fits = {arm: fitted(common_fit, fields, broad, selected[arm]) for arm, fields in ARMS.items()}
    predictions = predictions_for(development, observed_test, broad, fits)
    covered = [row for row in predictions if row["has_rim"]]
    methods = (FALLBACK, *ARMS)
    all_scores = {arm: summary(predictions, arm) for arm in methods}
    same_case_scores = {arm: summary(covered, arm) for arm in methods}
    paired = {arm: paired_interval(predictions, primary, arm) for arm in ("box_area", FALLBACK)}
    gate = (len(covered) >= .65 * len(predictions) and len({r["meal"] for r in covered}) >= 40
            and len({r["group"] for r in covered}) >= 8 and all(interval[1] < 0. for interval in paired.values())
            and all(all_scores[primary][key] <= .95 * all_scores[control][key]
                    for control in paired for key in ("mae_g", "participant_mae_g")))
    varying = changes(predictions, methods)
    jitter = view_jitter(predictions, geometry, broad, fits, observed_test)
    out = {
        "coverage": {"training_roi": len(observed_fit), "training_rim": len(common_fit),
                     "development_total": len(predictions), "development_roi": len(observed_test),
                     "development_rim": len(covered), "development_participants": len({r["group"] for r in predictions}),
                     "rim_frame_status": dict(Counter(geometry[row["photo"]]["rim_status"] for row in predictions))},
        "selected": primary, "penalties": selected, "training_cv": cv_results,
        "fits": {arm: {"centers": {key: center.tolist() for key, center in centers.items()},
                       "beta": beta.tolist()} for arm, (centers, beta) in fits.items()},
        "all_development": all_scores, "ellipse_covered_development": same_case_scores,
        "paired_mae_delta_95_g": paired,
        "development_changed_weight": change_scores(varying, methods),
        "development_changed_weight_at_least_20g": change_scores(
            [r for r in varying if abs(r["difference_g"]) >= 20], methods
        ),
        "zero_change_view_jitter": {arm: {"pairs": len(jitter),
                                          "mean_g": mean(r["absolute_jitter"][arm] for r in jitter),
                                          "median_g": median(r["absolute_jitter"][arm] for r in jitter)} for arm in ARMS},
        "gate_passed": bool(gate), "heldout_opened": False, "deployed": False,
        "protocol_sha256": digest(output / "protocol.json"), "geometry_sha256": digest(output / "geometry.json"),
    }
    save(output / "predictions.json", {"targets": predictions, "different_meals": varying, "same_meal_views": jitter})
    out["predictions_sha256"] = digest(output / "predictions.json")
    save(output / "result.json", out)
    print("Selected", primary, "coverage", out["coverage"], "gate", bool(gate))
    print("MAE per portion / per participant:",
          {arm: (round(v["mae_g"], 2), round(v["participant_mae_g"], 2)) for arm, v in all_scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "geometry", "develop"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    data = cohort()
    current = protocol(data)
    if args.stage == "freeze":
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", current)
    elif current != read(args.output / "protocol.json"):
        raise ValueError("Frozen protocol or input changed")
    elif args.stage == "geometry":
        image_geometry(current["plate_cache_hashes"], current, args.output)
    else:
        evaluate(data, args.output, current)
