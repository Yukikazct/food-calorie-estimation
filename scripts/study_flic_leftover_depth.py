"""Audit paired leftover estimates against the FLIC published area-density method."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from study_flic_portion_depth import (
    DEPTH, DEPTH_SHA, ROOT, atomic_json, local_depth, read, redact, sha256_file,
)

OUT = ROOT / "runs/flic_leftover_depth_v1"
SOURCE = ROOT / "data/processed/flic_v1_leftover_pairs_v1"
DATE_PLAN = ROOT / "runs/flic_portion_depth_v3/protocol.json"
AREA_EXPONENT = (.55, .75, 1., 1.25, 1.5)
HEIGHT_EXPONENT = (0., .25, .5, 1.)
SEED = 20261125


def freeze(source, output, device):
    photos = read(source / "photos.json")
    answers = read(source / "answer_key.json")
    plan = read(DATE_PLAN)
    if set(photos) != set(answers) or len({row["capture_day"] for row in photos.values()}) != 22:
        raise ValueError("Require the frozen 22-day matched cohort")
    files = [source / name for name in ("photos.json", "answer_key.json", "audit.json")]
    files += [DATE_PLAN, Path(__file__), Path(__file__).with_name("study_flic_portion_depth.py"),
              DEPTH / "model.safetensors", DEPTH / "config.json", DEPTH / "preprocessor_config.json"]
    if sha256_file(DEPTH / "model.safetensors") != DEPTH_SHA:
        raise ValueError("Unverified relative depth encoder")
    output.mkdir(parents=True, exist_ok=False)
    split_receipts = {}
    for role, day_key in (("development", "fit_days"), ("final", "final_days")):
        inputs, measured = {}, {}
        for key, row in photos.items():
            if row["capture_day"] not in plan[day_key]:
                continue
            answer = answers[key]
            if row["date_split"] != role:
                raise ValueError("Source serving-date role disagrees")
            items = answer["items"]
            if len({item["course"] for item in items}) != len(items):
                raise ValueError("Repeat course on the same tray")
            fields = ("course", "name", "mask_rgb", "before_pixels", "after_pixels")
            inputs[key] = row | {"items": [{name: item[name] for name in fields} for item in items]}
            measured[key] = {item["course"]: [item["before_weight_g"], item["after_weight_g"]] for item in items}
        for kind, data in (("inputs", inputs), ("weights", measured)):
            path = output / f"{role}_{kind}.json"
            atomic_json(path, data)
            split_receipts[path.name] = sha256_file(path)
    atomic_json(output / "protocol.json", {
        "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in files},
        "split_hashes": split_receipts, "device": device,
        "roles": {"development": plan["fit_days"], "final": plan["final_days"]},
        "scope": "Two fixed-camera RGB photos of the same meal, before and after eating, with verified "
                 "ground-truth course masks. Primary score uses own earlier measured full serving grams. "
                 "The paper estimates residual grams using density from other reference servings. "
                 "We separately test its coarse-course ratio with training-day references only.",
        "baseline": "Own area: initial measured grams times leftover mask area over initial mask area, "
                    "bounded by initial grams. Independently, course median initial grams per pixel "
                    "times leftover pixels estimates grams without taking the current initial grams as "
                    "input. Keep true-zero portions and original pixels where source agrees.",
        "candidate": "Calibrate the area ratio exponent, optionally multiplied by a power of before/after "
                     "relative depth proxy ratio. Redact fixed scale display and locate QR polygon "
                     "without decoding. For failed redaction, empty, or mostly occluded region use "
                     "height ratio one. Clamp final fraction to [0, 1].",
        "selection": "Compare fixed grid on development dates, minimizing date-macro MAE then item MAE, "
                     "preferring smaller depth exponent on tie. Only evaluate unseen date role if "
                     "the depth candidate lowers both errors by 5% against both own-area controls. "
                     "No holdout changes after decision.",
        "area_exponents": list(AREA_EXPONENT), "height_exponents": list(HEIGHT_EXPONENT),
    })


def checked(output):
    plan = read(output / "protocol.json")
    for path, expected in plan["files"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError(f"Changed frozen source: {path}")
    return plan


def read_role(output, plan, role, kind):
    file = output / f"{role}_{kind}.json"
    if sha256_file(file) != plan["split_hashes"][file.name]:
        raise ValueError("Changed split records")
    return read(file)


def prepare_frame(row, redactor, model, processor, device):
    photo, mask = (ROOT / row[key] for key in ("image_path", "mask_path"))
    if sha256_file(photo) != row["image_sha256"] or sha256_file(mask) != row["mask_sha256"]:
        raise ValueError("Pinned paired sample bytes changed")
    with Image.open(photo) as frame, Image.open(mask) as reference:
        image = frame.convert("RGB")
        pixels = np.asarray(reference.convert("RGB"))
    if pixels.shape != (image.height, image.width, 3) or image.size != (row["width"], row["height"]):
        raise ValueError("Image and mask geometry differ")
    rgb, forbidden = redact(image, redactor)
    depth = None
    if rgb is not None and np.any(pixels):
        input_batch = processor(images=rgb, return_tensors="pt").pixel_values.to(device)
        predicted = model(pixel_values=input_batch).predicted_depth
        depth = F.interpolate(predicted.unsqueeze(1), size=(image.height, image.width),
                              mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return pixels, forbidden, depth


def relative_height(frame, rgb, expected_area):
    color, excluded, depth = frame
    mask = np.all(color == rgb, axis=2)
    if int(mask.sum()) != expected_area:
        raise ValueError("Paired audited mask count changed")
    visible = mask & ~excluded
    if depth is None or expected_area < 16 or visible.sum() < .9 * expected_area:
        return None
    geometry = local_depth(depth, visible, np.any(color, axis=2) | excluded)
    return math.exp(geometry[0]) if geometry[2] == 1. else None


@torch.inference_mode()
def collect(output, role, plan):
    from transformers import DPTImageProcessor, DepthAnythingForDepthEstimation

    path = output / f"{role}_features.json"
    if path.exists():
        raise FileExistsError("Paired features already frozen")
    inputs = read_role(output, plan, role, "inputs")
    processor = DPTImageProcessor.from_pretrained(DEPTH, local_files_only=True)
    model = DepthAnythingForDepthEstimation.from_pretrained(DEPTH, local_files_only=True).to(plan["device"]).eval()
    redactor = cv2.QRCodeDetector()
    rows = []
    for key, row in sorted(inputs.items()):
        if not row["items"]:
            continue
        frames = [prepare_frame(row[label], redactor, model, processor, plan["device"])
                  for label in ("before", "after")]
        for portion in row["items"]:
            areas = [portion[f"{label}_pixels"] for label in ("before", "after")]
            heights = [relative_height(frame, portion["mask_rgb"], area)
                       for frame, area in zip(frames, areas, strict=True)]
            rows.append({
                "photo": key, "date": row["capture_day"], "course": portion["course"],
                "name": portion["name"], "full_pixels": areas[0], "left_pixels": areas[1],
                "height_ratio": float(np.clip(heights[1] / heights[0], .20, 5.))
                if all(value is not None for value in heights) else None,
            })
    atomic_json(path, {"rows": rows, "protocol_hash": sha256_file(output / "protocol.json")})
    print(role, len(rows), "scorable paired courses", flush=True)


def data(output, role, plan):
    artifact = read(output / f"{role}_features.json")
    if artifact["protocol_hash"] != sha256_file(output / "protocol.json"):
        raise ValueError("Features belong to another protocol")
    labels = read_role(output, plan, role, "weights")
    rows = artifact["rows"]
    expected = {(photo, course) for photo, courses in labels.items() for course in courses}
    if expected != {(row["photo"], row["course"]) for row in rows} or len(rows) != len(expected):
        raise ValueError("Incomplete frozen pairs")
    for row in rows:
        row["full_g"], row["left_g"] = labels[row["photo"]][row["course"]]
        if not 0 <= row["left_g"] <= row["full_g"] or row["full_g"] <= 0 or row["full_pixels"] <= 0:
            raise ValueError("Measured portion or full silhouette is invalid")
    return rows


def predict(rows, exponent, height):
    return np.array([min(row["full_g"], row["full_g"] * (row["left_pixels"] / row["full_pixels"]) ** exponent
                         * (row["height_ratio"] or 1.) ** height) for row in rows])


def matched_day_median(rows, fit_rows=None):
    result = []
    for row in rows:
        prior = fit_rows if fit_rows is not None else [ex for ex in rows if ex["date"] != row["date"]]
        ratios = [ex["full_g"] / ex["full_pixels"] for ex in prior if ex["course"] == row["course"]]
        if not ratios:
            ratios = [ex["full_g"] / ex["full_pixels"] for ex in prior]
        result.append(np.median(ratios) * row["left_pixels"])
    return np.asarray(result)


def metrics(values, rows):
    target = np.array([row["left_g"] for row in rows])
    dates = np.array([row["date"] for row in rows])
    error = abs(target - values)
    day_scores = {day: float(error[dates == day].mean()) for day in sorted(set(dates))}
    return {"count": len(rows), "days": len(day_scores), "mae": float(error.mean()),
            "date_macro_mae": float(np.mean(list(day_scores.values()))), "p90": float(np.quantile(error, .90)),
            "signed_error": float(np.mean(values - target)), "by_date": day_scores}


def select(rows, height_arms):
    trials = {(coefficient, power): metrics(predict(rows, coefficient, power), rows)
              for coefficient in AREA_EXPONENT for power in height_arms}
    return min(trials, key=lambda k: (trials[k]["date_macro_mae"], trials[k]["mae"], k[1], k[0]))


def report(output, role, rows, area, depth, from_other):
    predictions = {"other_day_course_density": from_other, "own_area": predict(rows, 1., 0.),
                   "own_calibrated_area": predict(rows, *area), "own_area_relative_depth": predict(rows, *depth)}
    same_rows = [row | {key: float(values[i]) for key, values in predictions.items()} for i, row in enumerate(rows)]
    atomic_json(output / f"{role}_predictions.json", same_rows)
    stats = {key: metrics(values, rows) for key, values in predictions.items()}
    result = {
        "photos": len({row["photo"] for row in rows}), "metrics": stats,
        "nonzero_left_without_mask": sum(row["left_g"] > 0 and row["left_pixels"] == 0 for row in rows),
        "zero_left_with_mask": sum(row["left_g"] == 0 and row["left_pixels"] > 0 for row in rows),
        "depth_proxy_pairs": sum(row["height_ratio"] is not None for row in rows),
        "features_sha256": sha256_file(output / f"{role}_features.json"),
        "predictions_sha256": sha256_file(output / f"{role}_predictions.json"),
    }
    atomic_json(output / f"{role}.json", result)
    print(role, {key: round(value["mae"], 2) for key, value in stats.items()})
    return stats


def develop(output, plan):
    if (output / "selection.json").exists():
        raise FileExistsError("Paired development already scored")
    rows = data(output, "development", plan)
    area, depth = select(rows, (0.,)), select(rows, HEIGHT_EXPONENT)
    stats = report(output, "development", rows, area, depth, matched_day_median(rows))
    passed = depth[1] > 0 and all(
        stats["own_area_relative_depth"][key] <= .95 * stats[arm][key]
        for key in ("mae", "date_macro_mae") for arm in ("own_area", "own_calibrated_area")
    )
    atomic_json(output / "selection.json", {
        "area": list(area), "depth": list(depth), "passed": passed, "held_out_used_for_selection": False,
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "development_sha256": sha256_file(output / "development.json"),
    })


def final(output, plan):
    lock = read(output / "selection.json")
    if (not lock["passed"] or (output / "final.json").exists()
            or lock["protocol_sha256"] != sha256_file(output / "protocol.json")
            or lock["development_sha256"] != sha256_file(output / "development.json")):
        raise ValueError("No frozen development-go candidate, or final already scored")
    collect(output, "final", plan)
    rows = data(output, "final", plan)
    fit = data(output, "development", plan)
    report(output, "final", rows, lock["area"], lock["depth"], matched_day_median(rows, fit))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "extract", "develop", "final"))
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.phase == "freeze":
        freeze(args.source.resolve(), args.output, args.device)
    else:
        plan = checked(args.output)
        if args.phase == "extract":
            collect(args.output, "development", plan)
        elif args.phase == "develop":
            develop(args.output, plan)
        else:
            final(args.output, plan)
