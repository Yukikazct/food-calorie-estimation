"""Fit the existing FLIC RGB localizer on development only, then emit sealed RGB areas."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import solve

import study_flic_rgb_course_localization as local

ROOT = local.ROOT
OUT = ROOT / "runs/flic_automatic_area_final_locator_v1"
PAST = ROOT / "runs/flic_rgb_course_localization_v2"
DEV_INPUT = ROOT / "runs/flic_portion_depth_v2/development_inputs.json"
LEFTOVERS = ROOT / "runs/flic_leftover_depth_v1"
MODEL_FILE = "locator_head.npz"
FIT_LOCK = "locator_fit.json"
PREDICTION_LOCK = "protocol.json"
METHOD = "dino_patch_xy"
REDUCTION = (
    "Apply frozen DINO course locator with identical input resizing, colors, redaction, "
    "Gaussian spatial features, bilinear patch expansion and two-patch minimum. "
    "The score lock must predate this RGB-only extraction. Report abstentions as "
    "zero areas, make no threshold or coverage decisions on this cohort."
)


def write_once(path, value):
    if path.exists():
        raise FileExistsError(f"Already frozen: {path}")
    local.atomic_json(path, value)


def current_inputs():
    paths = (
        Path(__file__).resolve(), Path(local.__file__).resolve(), DEV_INPUT,
        DEV_INPUT.with_name("protocol.json"), PAST / "protocol.json", PAST / "result.json",
        PAST / "predictions.json", PAST / "photo_coverage.json", PAST / "independent_verification.json",
        local.DINO / "model.safetensors", local.DINO / "config.json",
        ROOT / "foodcal/context_mass.py",
    )
    assets = {str(path.relative_to(ROOT)): local.sha256_file(path) for path in paths}
    expected = local.read(PAST / "protocol.json")
    for key, value in expected["input_hashes"].items():
        if key in assets and assets[key] != value:
            raise ValueError(f"Existing development RGB implementation changed: {key}")
    original = local.read(PAST / "result.json")
    verification = local.read(PAST / "independent_verification.json")
    if (original["protocol_sha256"] != local.sha256_file(PAST / "protocol.json")
            or original["predictions_sha256"] != local.sha256_file(PAST / "predictions.json")
            or verification["result_sha256"] != local.sha256_file(PAST / "result.json")
            or verification["verified"] is not True
            or local.read(DEV_INPUT.with_name("protocol.json"))["development_inputs_sha256"] !=
                local.sha256_file(DEV_INPUT)):
        raise ValueError("Development source or ROI replay changed")
    return assets, expected, original


def development_rows(original):
    inputs = local.read(DEV_INPUT)
    dev_dates = set(original["development_dates"])
    if len(inputs) != 296 or len(dev_dates) != 17 or {r["capture_day"] for r in inputs.values()} != dev_dates:
        raise ValueError("Wrong FLIC development-only image/annotation scope")
    counts = {}
    for r in local.read(PAST / "predictions.json"):
        if r["photo"] not in inputs or r["date"] != inputs[r["photo"]]["capture_day"]:
            raise ValueError("Previously verified pixel counts disagree with source date")
        counts.setdefault(r["photo"], {})[r["course"]] = r["actual_pixels"] if r["source_valid"] else -1
    if set(counts) != set(inputs) or any(set(v) != set(local.COURSES) for v in counts.values()):
        raise ValueError("Incomplete FLIC development pixel-count verification")
    keys = ("image_path", "image_sha256", "width", "height", "capture_day", "meal_group", "mask_path", "mask_sha256")
    return [{"key": key, **{field: r[field] for field in keys}, "counts": counts[key]}
            for key, r in sorted(inputs.items())]


def learn(output, device):
    assets, inherited, scores = current_inputs()
    if device != inherited["device"]:
        raise ValueError("Use the same device as the previous FLIC localization study")
    output.mkdir(parents=True, exist_ok=True)
    if (output / FIT_LOCK).exists() or (output / MODEL_FILE).exists():
        raise FileExistsError("FLIC RGB head is already frozen")
    rows = development_rows(inherited)
    features, active, statuses, redactions = local.encode(rows, device)
    prior_coverage = local.read(PAST / "photo_coverage.json")
    observed = {r["key"]: {"status": statuses[i], **redactions[r["key"]]} for i, r in enumerate(rows)}
    if observed != prior_coverage["photos"] or len(active) != scores["analyzed_photos"]:
        raise ValueError("Training RGB coverage/crops differ from the previous 17 date experiment")
    _, coarse, mask_status = local.course_masks(rows, redactions)
    day = np.asarray([rows[i]["capture_day"] for i in active])
    labels = coarse[active]
    known = np.asarray([mask_status[i]["can_score"] for i in active])
    sufficient = local.per_day_sufficient(features, labels, day, known.all(axis=1))
    ordered = inherited["development_dates"]
    chosen = local.choose(day, sufficient, features, labels, known, ordered, METHOD)
    xtx = np.mean([sufficient[key][3] for key in ordered], axis=0)
    xty = np.mean([sufficient[key][4] for key in ordered], axis=0)
    penalty = np.eye(xtx.shape[0]) * chosen["ridge"]
    penalty[0, 0] = 0.
    head = solve(xtx + penalty, xty, assume_a="pos")
    if not np.allclose(features[:4] @ head,
                       local.forecast(ordered, sufficient, features[:4], METHOD, chosen["ridge"]),
                       rtol=1e-13, atol=1e-13):
        raise ValueError("Saved head does not reproduce the original ROI forecaster")
    with (output / MODEL_FILE).open("xb") as stream:
        np.savez(stream, head=head, thresholds=np.array(chosen["thresholds"], dtype=np.float32),
                 courses=np.array(local.COURSES))
    current = {
        "inputs_sha256": assets, "model_sha256": local.sha256_file(output / MODEL_FILE), "device": device,
        "output_methods": [METHOD], "training_dates": ordered, "excluded_dates": inherited["untouched_final_dates"],
        "training_photos": len(rows), "training_photos_with_usable_rgb": len(active),
        "used_development_masks_only": True, "used_weights": False,
        "regularizer_and_thresholds": chosen,
        "selection": "Original four date-fold selection on only the 17 development dates. "
                     "Determines per-course cutoffs jointly with ridge, then refits the original "
                     "date-weighted normal equations on all qualifying development RGB/masks.",
        "final_pixels_read": False,
    }
    write_once(output / FIT_LOCK, current)
    print("Frozen", len(active), "development RGBs,", len(ordered), "dates,", chosen, flush=True)


def request_manifest(output, protocol, fit_lock):
    path = output / "inference_images.json"
    source = local.read(path)
    require = {"image_path", "image_sha256", "capture_day", "meal_group", "width", "height"}
    if len(source) != 90 or any(set(r) != require for r in source.values()):
        raise ValueError("Expected exactly 90 original final RGB rows with no weights or masks")
    leftover_input_path = LEFTOVERS / "final_inputs.json"
    leftover_protocol = local.read(LEFTOVERS / "protocol.json")
    if leftover_protocol["split_hashes"][leftover_input_path.name] != local.sha256_file(leftover_input_path):
        raise ValueError("The earlier leftover exclusion manifest changed")
    excluded = local.read(leftover_input_path)
    if len(excluded) != 15 or {r["capture_day"] for r in excluded.values()} != set(fit_lock["excluded_dates"]):
        raise ValueError("Wrong 15-tray exclusion role")
    excluded_groups = {r["meal_group"] for r in excluded.values()}
    excluded_hashes = {r["before"]["image_sha256"] for r in excluded.values()}
    root = ROOT / protocol["source"] / "photos.json"
    source_hash = protocol["input_hashes"][str(root.relative_to(ROOT))]
    if local.sha256_file(root) != source_hash:
        raise ValueError("Public FLIC RGB manifest changed")
    whole = local.read(root)
    eligible = {key: r for key, r in whole.items() if r["capture_day"] in fit_lock["excluded_dates"]
                and r["meal_group"] not in excluded_groups}
    if source != eligible or set(source) & set(excluded) or {r["image_sha256"] for r in source.values()} & excluded_hashes:
        raise ValueError("Final RGB-only manifest differs from the full five-date reserve after excluding prior pairs")
    if len({r["meal_group"] for r in source.values()}) != len(source) or (
            {r["capture_day"] for r in source.values()} != set(fit_lock["excluded_dates"])):
        raise ValueError("Final RGBs do not cover five isolated dates and unique trays")
    return path, source, leftover_input_path


def infer(output, score_lock, expected_score_sha):
    triple = (output / FIT_LOCK, output / MODEL_FILE, output / "areas.json")
    if triple[2].exists() or (output / PREDICTION_LOCK).exists():
        raise FileExistsError("Final RGB area extraction already began")
    if local.sha256_file(score_lock) != expected_score_sha:
        raise ValueError("Require the prescribed frozen scoring protocol before final RGB extraction")
    assets, previous, _ = current_inputs()
    fit_lock = local.read(triple[0])
    if fit_lock["inputs_sha256"] != assets or fit_lock["model_sha256"] != local.sha256_file(triple[1]):
        raise ValueError("Frozen locator head or development inputs changed")
    required = local.read(score_lock)
    path, source, excluded = request_manifest(score_lock.parent, previous, fit_lock)
    input_sha = local.sha256_file(path)
    if input_sha not in (required.get("inference_images_sha256"), required.get("root_population_sha256"),
                         required.get("input_sha256")):
        raise ValueError("Scoring lock must contain the exact frozen inference_images.json digest")
    if set(required["excluded_photos"]) & set(source):
        raise ValueError("The scoring lock excludes a meal in the RGB plan")
    prior = local.read(PAST / "photo_coverage.json")
    original_hashes = {entry["rgb_pixels_sha256"] for entry in prior["photos"].values()}
    rows = [{"key": key, **r} for key, r in sorted(source.items())]
    write_once(output / PREDICTION_LOCK, {
        "inference_images_sha256": input_sha, "locator_fit_sha256": local.sha256_file(triple[0]),
        "locator_head_sha256": local.sha256_file(triple[1]),
        "scoring_protocol": str(score_lock.resolve().relative_to(ROOT)),
        "scoring_protocol_sha256": expected_score_sha, "source_leftover_exclusions_sha256": local.sha256_file(excluded),
        "excluded_previously_evaluated_meals": 15, "planned_final_photos": 90, "final_dates": fit_lock["excluded_dates"],
        "estimator": METHOD, "method": REDUCTION,
        "whole_date_repeat_rule": "Reject exact decoded RGB shared by dates or the previous development cohort. "
                                  "The source image manifest already provides unique original file SHA-256.",
        "read_final_weights": False, "read_final_masks": False,
    })
    features, active, states, redactions = local.encode(rows, fit_lock["device"])
    with np.load(triple[1], allow_pickle=False) as frozen:
        if frozen["courses"].tolist() != list(local.COURSES):
            raise ValueError("Frozen RGB output channels changed")
        maps = (features @ frozen["head"]).astype(np.float32)
        threshold = frozen["thresholds"]
    positions = {photo: index for index, photo in enumerate(active)}
    result = {}
    for index, row in enumerate(rows):
        key = row["key"]
        status = states[index]
        if redactions[key]["rgb_pixels_sha256"] in original_hashes:
            status = "cross_date_pixel_repeat"
        area = dict.fromkeys(local.COURSES, 0)
        if status == "predicted":
            values = maps[positions[index]]
            area = {course: int(local.expand_prediction(values[:, j], threshold[j]).sum())
                    for j, course in enumerate(local.COURSES)}
        result[key] = {"image_sha256": row["image_sha256"], "status": status, "areas": area}
    if set(result) != set(source):
        raise ValueError("One output receipt per planned RGB is required")
    write_once(triple[2], result)
    write_once(output / "locator_coverage.json", {
        "areas_sha256": local.sha256_file(triple[2]), "locator_inference_protocol_sha256": local.sha256_file(output / PREDICTION_LOCK),
        "planned": len(source), "status_counts": dict(Counter(v["status"] for v in result.values())),
        "emitted_regions": {course: sum(v["areas"][course] > 0 for v in result.values()) for course in local.COURSES},
        "read_final_weights": False, "read_final_masks": False,
    })
    print(local.read(output / "locator_coverage.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--score-lock", type=Path)
    parser.add_argument("--score-lock-sha256")
    args = parser.parse_args()
    if args.stage == "fit":
        learn(args.output, args.device)
    else:
        if args.score_lock is None or args.score_lock_sha256 is None:
            parser.error("predict requires --score-lock and --score-lock-sha256")
        infer(args.output, args.score_lock, args.score_lock_sha256)
