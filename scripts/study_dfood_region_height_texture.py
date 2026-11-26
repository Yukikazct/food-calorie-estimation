"""Test height and masked RGB features on automatic, named DFood regions."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from extract_dfood_nonrice_auto_rois import BACKGROUND, plate_source, regions
from study_dfood_adapted_mask_portions import OPTIONS, PRIOR, ROOT, RUN as SOURCE, WEIGHTS, settings
from study_dfood_nonrice_mask_portions import (
    MENU_LOCK, PENALTIES, candidate_rows, digest, features, fit_menu, grouped_meals,
    metric, paired_interval, predict, read, tabulate, train_adjustment, write_new,
)
from study_flic_portion_depth import DEPTH, DEPTH_SHA, DINO, DINO_SHA, letterbox_tensor, masked_crop

OUT = ROOT / "runs/dfood_region_height_texture_v1"
SIDE = 224
DIMENSIONS = 12
COLORS = (np.array([85, 105, 115]), np.array([125, 255, 255]))
ARMS = {"area_height": ("height",), "area_texture": ("texture",),
        "area_height_texture": ("height", "texture")}


def path_source():
    return SOURCE / "adapted_candidates.jsonl"


def freeze(output, device):
    _, spec = settings()
    source = read(SOURCE / "protocol.json")
    source.pop("device")
    if source != spec or digest(path_source()) != read(SOURCE / "adapted/result.json")["candidate_receipt_sha256"]:
        raise ValueError("Frozen localization or participant selection changed")
    if digest(DEPTH / "model.safetensors") != DEPTH_SHA or digest(DINO / "model.safetensors") != DINO_SHA:
        raise ValueError("Changed pretrained encoder")
    keep = {key for rows in source["admitted_photos"].values() for key in rows}
    ready = [row for row in read(PRIOR / "broad_plan.json") if row["photo"] in keep]
    if len(ready) != len(keep):
        raise ValueError("Missing source photo plan")
    dataset = (Path(__file__), path_source(), SOURCE / "protocol.json", SOURCE / "adapted/result.json",
               PRIOR / "broad_plan.json", WEIGHTS, ROOT / "scripts/extract_dfood_nonrice_auto_rois.py",
               ROOT / "scripts/study_dfood_adapted_mask_portions.py", ROOT / "scripts/study_dfood_nonrice_mask_portions.py",
               ROOT / "scripts/study_flic_portion_depth.py", ROOT / "foodcal/context_mass.py", MENU_LOCK,
               DINO / "config.json", DINO / "model.safetensors", DEPTH / "config.json",
               DEPTH / "preprocessor_config.json", DEPTH / "model.safetensors")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "photos.json", ready)
    write_new(output / "protocol.json", {
        "scope": "Known DFood menu, frozen auto regions, one photo. Same distinct localization-training, "
                 "grams-training and reused development roles as the previous adapted-area comparison. "
                 "Only gram training labels enter fitted coefficients. No final or calibration labels.",
        "inputs": "Reproduce existing auto regions on original RGB crop. Verify matched candidate index, "
                  "native area and box. New features receive a tight masked crop for texture and the "
                  "whole ellipse-isolated, color-redacted plate resized to a square for relative depth. "
                  "The blue LCD polygon rule runs on the original RGB photo, then is expanded and neutralized. "
                  "No OCR. No flag guarantees absence of other apparatus or digits. Geometry and ChineseCLIP "
                  "assignments come from the original locator before this redaction.",
        "height": "Fit a robust local inverse-depth plane to exposed in-plate pixels around a dish. "
                  "Exclude all proposals and possible LCD pixels from the background. Record positive residual, "
                  "upper residual quantile, and within-dish depth spread; normalize by p10 to p90 on the kept plate. "
                  "Require two-direction ring support and >=96 modeled target pixels. Depth is relative, not metric.",
        "texture": "Use 224px DINOv2-S masked ROI CLS, unit normalize, subtract training-fitted per-dish "
                   "means, then project to a 12-component train-fold PCA. No geometry in the texture crop "
                   "beyond shape context retained by the mask and crop resizing.",
        "comparison": "Compare prior menu, same-dish median, one-to-one area, and area plus height and/or texture. "
                      "All visual additions predict the same menu residual. If an added signal is unavailable "
                      "or the mask contains >5% possible LCD, fall back to the same area prediction. "
                      "Use five fixed gram-training participant folds for the area penalty, each enriched penalty, "
                      "and the reported primary enriched model. Report the full cohort and common covered subset.",
        "gate": "Require >=65% full-cohort vision availability, >=40 meals, >=8 people, 5% lower ordinary "
                "and participant-equal MAE versus both menu and area, and upper paired 95% delta <0. "
                "A development pass would still require independent redaction and final evaluation.",
        "max_candidate_lcd_fraction": .05, "penalties": list(PENALTIES), "device": device,
        "photos_sha256": digest(output / "photos.json"),
        "paths_sha256": {str(path.relative_to(ROOT)): digest(path) for path in dataset},
    })


def checked(output):
    plan = read(output / "protocol.json")
    if digest(output / "photos.json") != plan["photos_sha256"] or any(
            digest(ROOT / name) != expected for name, expected in plan["paths_sha256"].items()):
        raise ValueError("The frozen extraction changed")
    return plan


def possible_lcd(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    selected = cv2.inRange(hsv, *COLORS)
    selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    shapes, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    marked = np.zeros(selected.shape, np.uint8)
    for shape in shapes:
        center, sides, angle = cv2.minAreaRect(shape)
        short, long = sorted(sides)
        if (short >= 12 and .0003 * selected.size < short * long < .9 * selected.size
                and 1.75 < long / short < 2.55 and cv2.contourArea(shape) >= .6 * short * long):
            polygon = cv2.boxPoints((center, (sides[0] * 1.26, sides[1] * 1.26), angle))
            cv2.fillConvexPoly(marked, np.rint(polygon).astype(np.int32), 1)
    return marked.astype(bool)


def depth_features(depth, mask, background, inside):
    if not inside.any() or mask.sum() < 96:
        return None
    low, high = np.quantile(depth[inside], [.1, .9])
    if high - low <= 1e-6:
        return None
    normalized = (depth - low) / (high - low)
    distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 3)
    y, x = np.nonzero((distance >= 4.) & (distance <= 28.) & background)
    if len(x) < 120 or np.ptp(x) < 12 or np.ptp(y) < 12:
        return None
    stride = max(1, len(x) // 1400)
    y, x = y[::stride], x[::stride]
    design = np.column_stack((np.ones(len(x)), x / SIDE, y / SIDE))
    if np.linalg.cond(design) > 80.:
        return None
    sampled = normalized[y, x]
    scalars = np.ones(len(x))
    for _ in range(4):
        roots = np.sqrt(scalars)
        plane = np.linalg.lstsq(design * roots[:, None], sampled * roots, rcond=None)[0]
        error = np.abs(sampled - design @ plane)
        scalars = np.minimum(1., max(.02, 2.5 * np.median(error)) / np.maximum(error, 1e-9))
    y, x = np.nonzero(mask)
    residual = normalized[mask] - (plane[0] + plane[1] * x / SIDE + plane[2] * y / SIDE)
    positive = np.clip(residual, 0., 3.).mean()
    quartiles = np.quantile(residual, [.25, .75, .90])
    return [math.log(max(.01, positive)), float(np.clip(quartiles[2], -.75, 3.)),
            float(np.clip(quartiles[1] - quartiles[0], 0., 3.))]


def shrink_mask(mask):
    return cv2.resize(np.uint8(mask), (SIDE, SIDE), interpolation=cv2.INTER_NEAREST).astype(bool)


def extract(output, plan):
    import torch
    from torch.nn import functional as F
    from transformers import DepthAnythingForDepthEstimation, Dinov2Model, DPTImageProcessor

    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    photos = read(output / "photos.json")
    source = read(SOURCE / "protocol.json")
    archives = candidate_rows(path_source(), source)
    assignments = features(archives, source)
    journal = output / "features.jsonl"
    previous = [json.loads(line)["photo"] for line in journal.read_text().splitlines()] if journal.exists() else []
    if previous != [row["photo"] for row in photos[:len(previous)]]:
        raise ValueError("Changed feature journal ordering")
    device = plan["device"]
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    detector = YOLO(str(WEIGHTS))
    depth_processor = DPTImageProcessor.from_pretrained(DEPTH, local_files_only=True)
    depth_model = DepthAnythingForDepthEstimation.from_pretrained(DEPTH, local_files_only=True).eval().to(device)
    rgb_model = Dinov2Model.from_pretrained(DINO, local_files_only=True).eval().to(device)
    with torch.inference_mode(), journal.open("a") as stream:
        for start in range(len(previous), len(photos), 4):
            batch = photos[start:start + 4]
            plates = [plate_source(row) for row in batch]
            predictions = detector.predict([p[0] for p in plates], device=device, **OPTIONS)
            for row, (plate, ellipse, box, _), inference in zip(batch, plates, predictions, strict=True):
                key = row["photo"]
                proposals, masks = regions(inference, ellipse, box)
                expected = archives[key]["candidates"]
                signatures = lambda rows: [(p["bbox_xyxy"], p["area_px"]) for p in rows]
                record = {"photo": key, "status": "ok", "values": {}}
                if signatures(proposals) != signatures(expected):
                    record["status"] = "mask_replay_mismatch"
                elif not proposals:
                    record["status"] = "no_proposals"
                else:
                    with Image.open(ROOT / f"data/raw/dfood_tj_v3/portion_food_v1/photos/{key}.png") as image:
                        lcd = possible_lcd(ImageOps.exif_transpose(image).convert("RGB"))
                    left, top, right, bottom = box
                    danger = lcd[top:bottom, left:right]
                    redacted = np.array(plate)
                    redacted[danger] = BACKGROUND
                    safe = Image.fromarray(redacted)
                    square = safe.resize((SIDE, SIDE), Image.Resampling.BICUBIC)
                    inputs = depth_processor(images=square, size={"height": SIDE, "width": SIDE}, return_tensors="pt")
                    raw_depth = depth_model(pixel_values=inputs.pixel_values.to(device)).predicted_depth
                    depth = F.interpolate(raw_depth[:, None], size=(SIDE, SIDE), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    interior = shrink_mask(ellipse & ~danger)
                    background = interior & ~cv2.dilate(np.uint8(shrink_mask(np.logical_or.reduce(masks))),
                                                          np.ones((5, 5), np.uint8)).astype(bool)
                    crops, codes = [], []
                    for code, index in assignments[key]["assigned_ids"].items():
                        if int(code) in (0, 15):
                            continue
                        mask = masks[index]
                        clean = mask & ~danger
                        fraction = 1. - clean.sum() / mask.sum()
                        values = {"candidate_id": index, "lcd_fraction": float(fraction), "height": None, "texture": None}
                        if fraction <= plan["max_candidate_lcd_fraction"] and clean.sum() >= 96:
                            values["height"] = depth_features(depth, shrink_mask(clean), background, interior)
                            bounds = [p - box[i % 2] for i, p in enumerate(proposals[index]["bbox_xyxy"])]
                            crops.append(letterbox_tensor(masked_crop(safe, clean, bounds)))
                            codes.append(code)
                        record["values"][code] = values
                    if crops:
                        rgb = rgb_model(pixel_values=torch.stack(crops).to(device)).last_hidden_state[:, 0]
                        for code, embedding in zip(codes, F.normalize(rgb, dim=1).cpu().tolist(), strict=True):
                            record["values"][code]["texture"] = embedding
                    record["screen_in_ellipse_px"] = int((danger & ellipse).sum())
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            if start % 32 == 0 or start + len(batch) == len(photos):
                print(f"Height and texture {start + len(batch)}/{len(photos)}", flush=True)


def encode(records, signal):
    active = [r for r in records if r["assigned"] is not None and all(r.get(key) is not None for key in signal)]
    groups = defaultdict(list)
    for row in active:
        groups[row["food_id"]].append(row)
    centers = {}
    for food, rows in groups.items():
        if len(rows) < 5 or len({r["person"] for r in rows}) < 3:
            continue
        centers[food] = {"area": np.median([r["assigned"][0] for r in rows])}
        centers[food].update({key: np.mean([r[key] for r in rows], axis=0) for key in signal})
    pca = None
    if "texture" in signal and centers:
        textures = [np.asarray(r["texture"]) - centers[r["food_id"]]["texture"]
                    for r in active if r["food_id"] in centers]
        _, _, right = np.linalg.svd(textures, full_matrices=False)
        pca = right[:DIMENSIONS].T
    return centers, pca


def design(row, signal, model):
    centers, pca = model
    food = row["food_id"]
    if row["assigned"] is None or food not in centers or any(row.get(key) is None for key in signal):
        return None
    center = centers[food]
    vector = [row["assigned"][0] - center["area"]]
    for key in signal:
        value = np.asarray(row[key]) - center[key]
        vector.extend(value @ pca if key == "texture" else value)
    return vector


def fit(rows, signal, penalty, encoding):
    inputs = [(r, vector) for r in rows if (vector := design(r, signal, encoding)) is not None]
    if not inputs:
        return None
    people = Counter(r["person"] for r, _ in inputs)
    weights = np.asarray([1 / people[r["person"]] for r, _ in inputs])
    weights /= weights.sum()
    matrix = np.asarray([vector for _, vector in inputs])
    scale = np.maximum(np.sqrt(weights @ (matrix ** 2)), .05)
    x = np.clip(matrix / scale, -3., 3.)
    y = np.log([r["grams"] / r["menu_prior"] for r, _ in inputs])
    beta = np.zeros(x.shape[1])
    regularization = np.eye(len(beta)) * penalty
    for _ in range(8):
        w = weights * np.minimum(1., .25 / np.maximum(1e-7, np.abs(y - x @ beta)))
        normal = x.T @ (w[:, None] * x) + regularization
        target = x.T @ (w * y)
        beta = np.linalg.solve(normal, target)
        if beta[0] < 0.:
            beta = np.r_[0., np.linalg.solve(normal[1:, 1:], target[1:])]
    return scale, beta


def corrected(row, signal, encoding, model, fallback):
    vector = design(row, signal, encoding)
    if vector is None or model is None:
        return fallback, False
    scale, beta = model
    shift = np.clip(vector / scale, -3., 3.) @ beta
    return float(row["menu_prior"] * math.exp(np.clip(shift, -math.log(1.6), math.log(1.6)))), True


def evaluate(output):
    cohorts, source = settings()
    journal = output / "features.jsonl"
    data = [json.loads(line) for line in journal.read_text().splitlines()]
    if [row["photo"] for row in data] != [row["photo"] for row in read(output / "photos.json")]:
        raise ValueError("Incomplete extracted feature cohort")
    annex = {r["photo"]: r["values"] for r in data}
    flow = features(candidate_rows(path_source(), source), source)
    train, dev = (grouped_meals(cohorts[role]) for role in ("train", "development"))

    def matched(rows, menu):
        named = tabulate(rows, flow, menu)
        for row in named:
            item = annex[row["photo"]].get(str(row["food_id"]), {})
            if item and item["candidate_id"] != row["assigned_id"]:
                raise ValueError("Features belong to a different assigned region")
            row.update({signal: item.get(signal) for signal in ("height", "texture")})
        return named

    group = sorted({r["person"] for r in train})
    phase_sets = []
    trials = {p: [] for p in PENALTIES}
    area_arm = "assigned_area"
    recipe = read(MENU_LOCK)["selected"]
    for fold in range(5):
        held = set(group[fold::5])
        fitting = [r for r in train if r["person"] not in held]
        internal = [r for r in train if r["person"] in held]
        menu = fit_menu(fitting, recipe)
        fitting, internal = matched(fitting, menu), matched(internal, menu)
        phase_sets.append((fitting, internal))
        for p in PENALTIES:
            model = train_adjustment(fitting, area_arm, p)
            trials[p].extend(predict(internal, {area_arm: model}))
    area_cv = {p: metric(rows, area_arm) for p, rows in trials.items()}
    area_penalty = min(PENALTIES, key=lambda p: (area_cv[p]["person_mae"], area_cv[p]["mae"], p))
    tests = {(arm, p): [] for arm in ARMS for p in PENALTIES}
    for fitting, internal in phase_sets:
        area_fit = train_adjustment(fitting, area_arm, area_penalty)
        area_rows = predict(internal, {area_arm: area_fit})
        for arm, signal in ARMS.items():
            encoding = encode(fitting, signal)
            for p in PENALTIES:
                model = fit(fitting, signal, p, encoding)
                tests[arm, p].extend(row | {"candidate": corrected(row, signal, encoding, model, row[area_arm])[0]}
                                     for row in area_rows)

    cv = {key: metric(rows, "candidate") for key, rows in tests.items()}
    key_order = lambda key: (cv[key]["person_mae"], cv[key]["mae"], key)
    chosen = min(cv, key=key_order)[0]
    penalties = {arm: min((key for key in cv if key[0] == arm), key=key_order)[1] for arm in ARMS}
    menu = fit_menu(train, recipe)
    fitting, check = matched(train, menu), matched(dev, menu)
    area_fit = train_adjustment(fitting, area_arm, area_penalty)
    prepared = predict(check, {area_arm: area_fit})
    rows = [{k: v for k, v in r.items() if k not in ("height", "texture", "covered")} | {"coverage": {}}
            for r in prepared]
    for arm, signal in ARMS.items():
        encoding = encode(fitting, signal)
        model = fit(fitting, signal, penalties[arm], encoding)
        for raw, row in zip(prepared, rows, strict=True):
            row[arm], row["coverage"][arm] = corrected(raw, signal, encoding, model, raw[area_arm])
    controls = ("dish_median", "menu_prior", area_arm)
    arms = (*controls, *ARMS)
    metrics = {key: metric(rows, key) for key in arms}
    observed = [row for row in rows if row["coverage"][chosen]]
    common = [row for row in rows if all(row["coverage"].values())]
    intervals = {key: paired_interval(rows, chosen, key) for key in controls}
    compare_to = ("menu_prior", area_arm)
    passed = (len(observed) >= .65 * len(rows) and len({r["person"] for r in observed}) >= 8
              and len({r["meal"] for r in observed}) >= 40
              and all(intervals[key][1] < 0. and all(metrics[chosen][measure] <= .95 * metrics[key][measure]
                                                     for measure in ("mae", "person_mae")) for key in compare_to))
    report = {"chosen": chosen, "area_lambda": area_penalty, "lambdas": penalties,
              "area_cv": area_cv, "training_cv": {f"{a}/{p}": v for (a, p), v in cv.items()},
              "metrics": metrics, "paired_delta_95_g": intervals, "passed": passed,
              "common_metrics": {key: metric(common, key) for key in arms} if common else {},
              "coverage": {arm: sum(r["coverage"][arm] for r in rows) for arm in ARMS},
              "extract_status": dict(Counter(r["status"] for r in data)),
              "possible_lcd_inside_ellipse": sum(bool(r.get("screen_in_ellipse_px")) for r in data),
              "features_sha256": digest(journal)}
    write_new(output / "predictions.json", rows)
    write_new(output / "result.json", report | {"predictions_sha256": digest(output / "predictions.json")})
    print(chosen, report["coverage"], passed, {k: round(v["mae"], 3) for k, v in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "extract", "develop"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.output, args.device)
    else:
        plan = checked(args.output)
        if args.phase == "extract":
            extract(args.output, plan)
        elif not (args.output / "result.json").exists():
            evaluate(args.output)
        else:
            raise FileExistsError("Development scores are already fixed")


if __name__ == "__main__":
    main()
