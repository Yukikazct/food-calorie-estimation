"""Compare fixed low-cost plate locators on frozen public DFood screening cohorts."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

import run_dfood_energy_public as study
from audit_dfood_public_plate_robustness import features, masked_view
from extract_dfood_public_plate_features import ENCODER_BATCH, load_receipt
from infer_dfood_region_bags import prep_plate
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
from study_dfood_public_plate_crop import BASE, DATA, ROLES, load_heads


ROOT = study.ROOT
SOURCE = ROOT / "runs/dfood_public_plate_crop_v1"
CACHE = ROOT / "runs/dfood_plate_features_public_676"
OUTPUT = ROOT / "runs/dfood_lightweight_plate_locator_v1"
COUNTS = {"train": 418, "development": 89, "calibration": 69}
CONTROL = "grounding_dino"
ALTERNATIVES = ("median", "ridge")
ARMS = (CONTROL, *ALTERNATIVES)
RIDGE_ALPHA = 1.0


def box_rows(receipt):
    roles = {role: [] for role in COUNTS}
    for name in sorted(receipt["chunks_sha256"]):
        role = name.split("-")[0]
        if role not in roles:
            raise ValueError("Expected a training/development/calibration-only plate cache")
        roles[role].extend(read(CACHE / name / "receipt.json")["photos"])
    for role, records in roles.items():
        if len(records) != COUNTS[role] or len({r["photo"] for r in records}) != COUNTS[role]:
            raise ValueError(f"Unexpected plate receipts for {role}")
    return roles


def inputs():
    candidate = SOURCE / "candidate"
    # Both generation scripts consumed the same ordered manifest. Verify its bytes and
    # use the ordered train-only chunk receipts instead of reopening the wider cohort.
    paths = [Path(__file__).resolve(), ROOT / "scripts/audit_dfood_public_plate_robustness.py",
             ROOT / "scripts/run_dfood_energy_public.py", ROOT / "scripts/infer_dfood_region_bags.py",
             ROOT / "foodcal/dfood_visual.py", ROOT / "foodcal/dino_patch_features.py",
             ROOT / "foodcal/dfood_set.py", ROOT / "foodcal/context_mass.py",
             ROOT / "scripts/score_dfood_set_prediction_heldout.py", ROOT / "scripts/score_dfood_energy_loss.py",
             DATA / "manifest.json", DATA / "menu.json", CACHE / "receipt.json",
             BASE / "model.json", BASE / "baseline.safetensors", BASE / "region.safetensors", BASE / "gallery.npz",
             SOURCE / "protocol.json", SOURCE / "predictions.json", SOURCE / "prediction_lock.json",
             SOURCE / "score_lock.json", candidate / "model.json",
             candidate / "baseline.safetensors", candidate / "region.safetensors"]
    hashes = {str(p): digest(p) for p in paths}
    cache = load_receipt(CACHE)
    cache_spec = read(CACHE / "protocol.json")
    base, crop = read(BASE / "model.json"), read(candidate / "model.json")
    control_lock = read(SOURCE / "prediction_lock.json")
    if (crop["features"] != cache or Path(read(SOURCE / "protocol.json")["cache"]).resolve() != CACHE
            or crop["protocol_sha256"] != hashes[str(SOURCE / "protocol.json")]
            or control_lock["candidate_sha256"] != hashes[str(candidate / "model.json")]
            or control_lock["predictions_sha256"] != hashes[str(SOURCE / "predictions.json")]
            or read(SOURCE / "score_lock.json")["prediction_lock_sha256"] != hashes[str(SOURCE / "prediction_lock.json")]
            or base["inputs_sha256"][str(DATA / "manifest.json")] != cache_spec["manifest_sha256"]
            or cache_spec["manifest_sha256"] != hashes[str(DATA / "manifest.json")]
            or base["inputs_sha256"][str(DATA / "menu.json")] != hashes[str(DATA / "menu.json")]
            or base["codes"] != crop["codes"] or base["threshold"] != study.THRESHOLD
            or base["encoder_sha256"] != cache_spec["encoder_sha256"]
            or cache_spec["encoder_sha256"] != study.ENCODER_HASHES):
        raise ValueError("The locator, gallery or scoring cohort provenance changed")
    if (any(hashes[str(candidate / name)] != sha for name, sha in crop["heads_sha256"].items())
            or any(hashes[str(BASE / name)] != base["assets_sha256"][name]
                   for name in ("baseline.safetensors", "region.safetensors", "gallery.npz"))):
        raise ValueError("A model asset differs from its frozen checkpoint")
    frozen = read(SOURCE / "predictions.json")
    roles = box_rows(cache)
    for role in ROLES:
        verified = [(r["photo"], r["image_sha256"]) for r in roles[role]]
        actual = [(r["photo"], r["image_sha256"]) for r in frozen if r["role"] == role]
        if actual != verified:
            raise ValueError(f"Frozen control predictions do not match the {role} locator observations")
    if len(frozen) != sum(COUNTS[role] for role in ROLES) or {r["role"] for r in frozen} != set(ROLES):
        raise ValueError("Expected only the frozen development and calibration predictions")
    return hashes, base, roles, frozen


def freeze(output):
    hashes, _, _, _ = inputs()
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "sha256": hashes, "counts": COUNTS, "arms": list(ARMS), "ridge_alpha": RIDGE_ALPHA,
        "scope": "Fit only the 418 archived training plate boxes. Examine only 89 development and 69 "
                 "calibration photographs. Neither read nor predict the 100-meal heldout cohort.",
        "alternatives": "Coordinate-wise training-box median; ridge on centered, normalized original-RGB "
                        "DINOv2 CLS embeddings with fixed alpha 1 and unpenalized intercept. Clip to [0,1]. "
                        "Reject boxes failing the incumbent central-intersection or minimum-area guards. "
                        "Fallback uses original-RGB features through the same ellipse recognition heads.",
        "controls": "Recall the exact existing Grounding DINO predictions and localization observations. "
                    "Reuse the same ellipse heads, 0.50 threshold, DINOv2 and nine-person mass references.",
        "timing": "Compare archived per-photo Grounding DINO localization wall time to current box generation "
                  "wall time once the shared original-RGB features are ready. Includes box validation, excludes "
                  "the DINOv2 encoder, crop, recognition heads, asset load, file I/O and process startup. "
                  "This is the localization stage on the same pictures across sessions.",
        "decision": "Report both candidates on both cohorts. Relative to the archived detector, a candidate "
                    "must not increase meal kcal MAE, inclusive grams per portion or missed dishes on either "
                    "cohort to be suitable for a next evaluation. Use no heldout data for this experiment.",
    })
    print("Frozen two low-cost locators and the 89/69 screening protocol", flush=True)


def registered(output):
    protocol = read(output / "protocol.json")
    hashes, base, roles, frozen = inputs()
    if (protocol["sha256"] != hashes or protocol["ridge_alpha"] != RIDGE_ALPHA
            or protocol["counts"] != COUNTS or protocol["arms"] != list(ARMS)):
        raise ValueError("The registered locator protocol changed")
    return base, roles, frozen


def fit(gallery, records):
    features = gallery["vectors"].astype(np.float64)
    targets = np.asarray([row["plate_box"] for row in records], dtype=np.float64)
    if features.shape != (COUNTS["train"], 384) or targets.shape != (COUNTS["train"], 4):
        raise ValueError("Expected every archived train box in paired gallery order")
    if not np.isfinite(features).all() or not np.isfinite(targets).all() or np.any(targets < 0) or np.any(targets > 1):
        raise ValueError("Nonfinite training features or invalid normalized coordinates")
    x_mean, y_mean = features.mean(axis=0), targets.mean(axis=0)
    centered = features - x_mean
    weights = np.linalg.solve(centered.T @ centered + RIDGE_ALPHA * np.eye(features.shape[1]),
                              centered.T @ (targets - y_mean))
    return np.median(targets, axis=0), weights, y_mean - x_mean @ weights


def valid_box(candidate):
    x1, y1, x2, y2 = np.clip(candidate, 0, 1).tolist()
    if ((x2 - x1) * (y2 - y1) < .12 or x1 > .60 or x2 < .40 or y1 > .60 or y2 < .40
            or x2 <= x1 or y2 <= y1):
        return None
    return [x1, y1, x2, y2]


def infer_box(arm, whole, model):
    shared_median, coefficients, intercept = model
    start = perf_counter_ns()
    raw = shared_median if arm == "median" else whole @ coefficients + intercept
    return {"plate_box": valid_box(raw), "seconds": (perf_counter_ns() - start) / 1e9}


def ordered_proposals(scores, grams, codes, threshold):
    return [{"food_id": codes[j], "estimated_g": float(grams[j])}
            for j in np.argsort(-scores, kind="stable") if scores[j] >= threshold and grams[j] > 0]


@torch.inference_mode()
def predict(output):
    spec, roles, frozen = registered(output)
    if (output / "prediction_lock.json").exists():
        raise ValueError("The alternative predictions are already sealed")
    codes = spec["codes"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as archive:
        gallery = {key: archive[key] for key in ("vectors", "grams", "people")}
    if set(gallery["people"]) & {row["person"] for row in frozen}:
        raise ValueError("A screening participant occurs in the training gallery")
    model = fit(gallery, roles["train"])
    write_new(output / "regressors.json", {
        "median": model[0].tolist(), "ridge_coefficients": model[1].tolist(), "ridge_intercept": model[2].tolist(),
    })
    control = {r["photo"]: r for role in ROLES for r in roles[role]}
    ellipse = load_heads(SOURCE / "candidate", len(codes))
    base = load_heads(BASE, len(codes))
    base["energy_weighted"] = base["baseline"]
    encoder = study.verified_encoder("cpu")
    predictions = []
    checked_control_masses = 0
    for start in range(0, len(frozen), ENCODER_BATCH):
        batch = frozen[start:start + ENCODER_BATCH]
        images = []
        for row in batch:
            path = ROOT / row["image_path"]
            if digest(path) != row["image_sha256"]:
                raise ValueError(f"Frozen evaluation RGB changed: {path}")
            with Image.open(path) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGB"))
        full = features([masked_view(image) for image in images], encoder)
        _, grams = study.infer(base, full, gallery["vectors"], gallery["grams"], gallery["people"])
        output_rows = []
        index = {code: j for j, code in enumerate(codes)}
        for i, row in enumerate(batch):
            existing = row["proposals"]["plate_crop"]
            if any(part["estimated_g"] != grams[i, index[part["food_id"]]] for part in existing):
                raise ValueError(f"Full-RGB mass references do not reproduce for {row['photo']}")
            checked_control_masses += len(existing)
            observation = control[row["photo"]]
            output_rows.append({k: row[k] for k in ("photo", "person", "meal", "role", "image_sha256")} |
                               {"locations": {CONTROL: {"plate_box": observation["plate_box"],
                                                        "seconds": observation["detect_seconds"]}},
                                "proposals": {CONTROL: existing}})
        vectors = full[-1].numpy().astype(np.float64)
        for arm in ALTERNATIVES:
            locations = [infer_box(arm, vector, model) for vector in vectors]
            views = [masked_view(prep_plate(image, loc["plate_box"])[0] if loc["plate_box"] is not None else image)
                     for image, loc in zip(images, locations, strict=True)]
            cropped = features(views, encoder)
            scores = ((ellipse["region"](*cropped).sigmoid()
                       + ellipse["baseline"].probabilities(*cropped)) * .5).numpy()
            for i, row in enumerate(output_rows):
                row["locations"][arm] = locations[i]
                row["proposals"][arm] = ordered_proposals(scores[i], grams[i], codes, spec["threshold"])
        predictions.extend(output_rows)
        if len(predictions) % 32 == 0 or len(predictions) == len(frozen):
            print(f"Paired locator forecasts: {len(predictions)}/{len(frozen)}", flush=True)
    write_new(output / "predictions.json", predictions)
    write_new(output / "prediction_lock.json", {
        "protocol_sha256": digest(output / "protocol.json"), "regressors_sha256": digest(output / "regressors.json"),
        "predictions_sha256": digest(output / "predictions.json"), "exact_control_masses": checked_control_masses,
    })


def iou(first, second):
    if first is None or second is None:
        return 0.0
    x, y = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersect = max(0., right - x) * max(0., bottom - y)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - intersect
    return intersect / union


def describe(values):
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def score(output):
    _, _, frozen = registered(output)
    lock = read(output / "prediction_lock.json")
    if any(lock[key] != digest(output / filename) for key, filename in (
        ("protocol_sha256", "protocol.json"), ("regressors_sha256", "regressors.json"),
        ("predictions_sha256", "predictions.json"),
    )):
        raise ValueError("Both alternative forecasts must be sealed before opening measured dishes")
    rows = read(output / "predictions.json")
    for row, existing in zip(rows, frozen, strict=True):
        if (any(row[k] != existing[k] for k in ("photo", "person", "meal", "role", "image_sha256"))
                or set(row["locations"]) != set(ARMS) or set(row["proposals"]) != set(ARMS)
                or row["proposals"][CONTROL] != existing["proposals"]["plate_crop"]):
            raise ValueError("The paired forecasts differ from the isolated control cohort")
    source = DATA / "evaluation_truth.json"
    incumbent = read(SOURCE / "metrics.json")
    if digest(SOURCE / "metrics.json") != read(SOURCE / "score_lock.json")["metrics_sha256"]:
        raise ValueError("The original plate scoring record changed")
    truth, density, source_hash = weighed_references({"truth": str(source)}, rows, read(DATA / "menu.json"))
    if source_hash != incumbent["truth_sha256"]:
        raise ValueError("The frozen measured dishes changed")
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ("photo", "person", "meal", "role")
        table = csv.DictWriter(stream, fieldnames=(*fields, "arm", "locator_seconds", "plate_found", "iou_to_control", *COLUMNS))
        table.writeheader()
        for row in rows:
            row["errors"] = {}
            for arm in ARMS:
                location = row["locations"][arm]
                result = evaluate_photo(truth[row["photo"]], row["proposals"][arm], density)
                table.writerow({k: row[k] for k in fields} | {"arm": arm, "locator_seconds": location["seconds"],
                               "plate_found": location["plate_box"] is not None,
                               "iou_to_control": iou(location["plate_box"], row["locations"][CONTROL]["plate_box"])} | result)
                row["errors"][arm] = result
    report = {"truth_sha256": source_hash, "decision": {}, "cohorts": {}}
    for role in ROLES:
        group = [r for r in rows if r["role"] == role]
        summary = {}
        control_seconds = np.asarray([r["locations"][CONTROL]["seconds"] for r in group])
        for arm in ALTERNATIVES:
            result = summarize_cohort([{"person": r["person"], "errors": {
                "baseline": r["errors"][CONTROL], "energy_weighted": r["errors"][arm],
            }} for r in group])
            a, b = result["metrics"]["baseline"], result["metrics"]["energy_weighted"]
            if a != incumbent["cohorts"][role]["metrics"]["plate_crop"]:
                raise ValueError(f"The original Grounding DINO control metrics do not reproduce for {role}")
            qualifies = all(b[name] <= a[name] for name in ("meal_mae_kcal", "inclusive_g", "missed"))
            summary[CONTROL] = {"metrics": a, "plate_found": sum(r["locations"][CONTROL]["plate_box"] is not None
                                                                  for r in group),
                                "localization_seconds": describe(control_seconds)}
            locations = [r["locations"][arm] for r in group]
            seconds = np.asarray([loc["seconds"] for loc in locations])
            summary[arm] = {"metrics": b, "plate_found": sum(loc["plate_box"] is not None for loc in locations),
                            "paired_minus_control_95": result["paired_weighted_minus_baseline_95"],
                            "localization_seconds": describe(seconds),
                            "paired_localization_seconds_saved": describe(control_seconds - seconds),
                            "median_iou_to_control": float(np.median([iou(loc["plate_box"], r["locations"][CONTROL]["plate_box"])
                                                                     for loc, r in zip(locations, group, strict=True)])),
                            "qualifies": qualifies}
        report["cohorts"][role] = summary
        print(role + ": " + " / ".join(f"{arm} {summary[arm]['metrics']['meal_mae_kcal']:.2f} kcal"
                                      for arm in ARMS), flush=True)
    report["decision"] = {arm: all(part[arm]["qualifies"] for part in report["cohorts"].values())
                          for arm in ALTERNATIVES}
    write_new(output / "metrics.json", report)
    write_new(output / "score_lock.json", {"prediction_lock_sha256": digest(output / "prediction_lock.json"),
                                          "metrics_sha256": digest(output / "metrics.json"),
                                          "per_meal_sha256": digest(output / "per_meal.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "predict": predict, "score": score}[args.step](args.output.resolve())
