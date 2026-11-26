"""Check a local RGB-derived height proxy on verified, weighed DFood-TJ dishes."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image, ImageFilter, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/dfood_weighed_masks_v1/global_component_filtered"
HISTORY = ROOT / "runs/dfood_rice_personal_time_v1"
WEIGHTS = ROOT / "models/depth-anything-v2-small"
WEIGHTS_SHA = "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"
OUT = ROOT / "runs/dfood_roi_depth_mass_v1"
ROLES = ("train", "development")
ARMS = {"area": ("log_area",), "volume": ("log_volume",), "area_height": ("log_area", "log_height")}
PENALTIES = (0.2, 1, 5)
SIDE = 224
DELTA = math.log(1.25)
YY, XX = np.meshgrid(*([np.linspace(-1, 1, SIDE)] * 2), indexing="ij")
RR = XX**2 + YY**2
XY1 = np.stack((XX, YY, np.ones_like(XX)), axis=-1)


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def load_source(manifest):
    allowed = tuple(f'"role": "{role}"' for role in ROLES)
    with manifest.open() as stream:
        rows = [json.loads(line) for line in stream if any(marker in line for marker in allowed)]
    if len({(r["meal"], r["food_id"]) for r in rows}) != len(rows):
        raise ValueError("Repeated physical meal and dish")
    if not all(r["role"] in ROLES and r["grams"] > 0 for r in rows):
        raise ValueError("Unexpected role or weight")
    for name in ("group", "meal", "nutr", "image_sha256"):
        by_role = [{r[name] for r in rows if r["role"] == role} for role in ROLES]
        if by_role[0] & by_role[1]:
            raise ValueError(f"Cross-role reuse of {name}")
    return rows


def protocol(manifest):
    if digest(WEIGHTS / "model.safetensors") != WEIGHTS_SHA:
        raise ValueError("Depth Anything weights are not the verified small relative-depth checkpoint")
    if manifest.resolve() == (SOURCE / "accepted.jsonl").resolve():
        receipt = read(SOURCE / "overlap_audit.json")
        if digest(manifest) != receipt["manifest_sha256"]:
            raise ValueError("Rice source no longer matches the component audit")
    paths = [Path(__file__), manifest, HISTORY / "cohort_receipt.json", HISTORY / "cohort_train.jsonl",
             WEIGHTS / "config.json", WEIGHTS / "preprocessor_config.json", WEIGHTS / "model.safetensors"]
    return {
        "question": "Does a local positive inverse-depth residual of the known dish improve grams beyond its normalized projected area and the same-dish train median?",
        "scope": "Only participant-disjoint DFood-TJ train/development. Published weighed portion and manually linked dish mask; photograph is sole visual input. True category and all official visible masks are supplied in this oracle-region study. No real camera calibration, measured depth, plate/food grams other than fit targets, or metric volume is available.",
        "geometry": "Crop to the pinned plate box; ellipse-mask peripheral image pixels, extract Depth Anything V2 small inverse-depth proxy. Use only exposed in-dish pixels within normalized radius 0.88, excluding all food masks dilated by 4 px. Require 600 sampled pixels and coverage of at least three quadrants. Robustly fit an affine inverse-depth plane, clip positive target residual to 3 robust image depth spans and integrate with mask area relative to the ellipse. Require >=90% of the target in the plate box and >=85% of the resized target in the dish ellipse. Fit scores refer to the unchanged algorithm, not measured heights.",
        "arms": "Common compatible targets. Compare matched same-food median, independent broad-cohort same-food median, calibrated projected area, integrated area-times-residual, and separately calibrated area and residual. Each image model predicts log grams relative to the matched class median, centers features by food, and fits a participant-balanced Huber penalized linear correction. Select its penalty, and the depth-bearing arm, exclusively on leave-one-participant-out training.",
        "penalties": list(PENALTIES),
        "gate": "Development needs >=20 distinct meals, >=5 participants and >=65% input-target coverage, plus >=5% lower target and participant MAE versus all controls. Study never opens the calibration or final holdout, regardless of result.",
        "input_sha256": {str(path.resolve().relative_to(ROOT)): digest(path) for path in paths},
    }


def prepared_image(row):
    box = row["plate_bbox"]
    if not box or not 0 <= box[0] < box[2] <= 1 or not 0 <= box[1] < box[3] <= 1:
        return "plate_unavailable"
    image_path, mask_path = (ROOT / row[key] for key in ("image_path", "mask_path"))
    if digest(image_path) != row["image_sha256"] or digest(mask_path) != row["mask_sha256"]:
        raise ValueError(f"Source changed for {row['id']}")
    with Image.open(image_path) as source, Image.open(mask_path) as mask:
        image = ImageOps.exif_transpose(source).convert("RGB")
        labels = np.asarray(mask)
        if labels.shape != (image.height, image.width):
            raise ValueError(f"Mask shape does not match the crop image: {row['id']}")
        left, top, right, bottom = np.array(box) * ([image.width, image.height] * 2)
        xy = math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)
        target = int(row["mask_index"])
        full_target = labels == target
        left, top, right, bottom = xy
        if full_target.sum() < 64 or full_target[top:bottom, left:right].sum() < 0.90 * full_target.sum():
            return "mask_outside_plate_or_too_small"
        # Repaint everything outside the dish ellipse before inferring depth.
        photo = image.crop(xy).resize((SIDE, SIDE), Image.Resampling.BICUBIC)
        inside = Image.fromarray((RR <= 0.98**2).astype(np.uint8) * 255)
        photo = Image.composite(photo, Image.new("RGB", photo.size, (124, 116, 104)), inside)
        cropped = np.asarray(mask.crop(xy).resize((SIDE, SIDE), Image.Resampling.NEAREST))
    food = cropped == target
    if food.sum() < 64 or (food & (RR <= 0.98**2)).sum() < 0.85 * food.sum():
        return "mask_outside_plate_or_too_small"
    union = Image.fromarray((cropped != 0).astype(np.uint8) * 255)
    away_from_food = np.asarray(union.filter(ImageFilter.MaxFilter(9))) == 0
    plane = (RR < 0.88**2) & away_from_food
    every_other = np.zeros_like(plane)
    every_other[::2, ::2] = 1
    plane &= every_other
    sectors = (XX > 0).astype(np.uint8) * 2 + (YY > 0)
    if plane.sum() < 600 or sum((plane & (sectors == i)).sum() >= 40 for i in range(4)) < 3:
        return "insufficient_exposed_plate"
    return photo, food & (RR <= 0.98**2), plane


def plane_features(depth, food, plate):
    design = XY1[plate]
    target = depth[plate]
    weights = np.ones(len(target))
    fit = np.zeros(3)
    for _ in range(6):
        root = np.sqrt(weights)
        fit = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)[0]
        absolute = np.abs(target - design @ fit)
        floor = max(1e-6, float(np.median(absolute)) * 2.5)
        weights = np.minimum(1, floor / np.maximum(absolute, 1e-6))
    residual = depth - XY1 @ fit
    span = float(np.quantile(depth[RR < .9**2], .90) - np.quantile(depth[RR < .9**2], .10))
    if span <= 1e-6:
        return None
    height = float(np.clip(residual[food] / span, 0, 3).mean())
    area = float(food.sum() / (RR <= 0.98**2).sum())
    return {
        "log_area": math.log(area),
        "log_height": math.log(max(height, 0.02)),
        "log_volume": math.log(area * max(height, 0.02)),
        "area_fraction": area,
        "relative_positive_height": height,
        "background_sample_pixels": int(plate.sum()),
        "background_median_relative_residual": float(np.median(np.abs(residual[plate])) / span),
    }


def extract(rows, destination, threads):
    import torch
    from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

    torch.set_num_threads(threads)
    processor = DPTImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    model = DepthAnythingForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True).eval()
    pieces = defaultdict(list)
    for row in rows:
        pieces[(row["role"], row["nutr"])].append(row)
    geometry = []
    skipped = defaultdict(Counter)
    with torch.inference_mode():
        for index, (role_photo, targets) in enumerate(sorted(pieces.items()), start=1):
            prepared = {}
            for row in targets:
                shape = prepared_image(row)
                if isinstance(shape, str):
                    skipped[row["role"]][shape] += 1
                else:
                    prepared[row["id"]] = shape
            if prepared:
                photo = next(iter(prepared.values()))[0]
                inputs = processor(images=photo, return_tensors="pt")
                raw_depth = model(pixel_values=inputs.pixel_values).predicted_depth
                depth = torch.nn.functional.interpolate(raw_depth.unsqueeze(1), size=(SIDE, SIDE), mode="bilinear",
                                                        align_corners=False)[0, 0].numpy()
                if not np.isfinite(depth).all():
                    raise ValueError(f"Nonfinite depth output: {role_photo}")
                for row in targets:
                    shape = prepared.get(row["id"])
                    if shape is None:
                        continue
                    values = plane_features(depth, *shape[1:])
                    if values is None:
                        skipped[row["role"]]["flat_relative_depth"] += 1
                    else:
                        geometry.append({**row, **values})
            if index % 10 == 0 or index == len(pieces):
                print(f"Prepared relative depth for {index}/{len(pieces)} eligible source photos", flush=True)
    save(destination / "features.json", {"device": "cpu", "rows": geometry, "exclusions": skipped,
                                           "scope": "Supplied instance labels define the background exclusion."})


def arm_centers(rows, columns):
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["food_id"]].append(row)
    return {key: (median(row["grams"] for row in group),
                  np.median([[row[name] for name in columns] for row in group], axis=0))
            for key, group in by_class.items() if len(group) >= 6 and len({r["group"] for r in group}) >= 3}


def design(rows, centers, columns):
    ready, gram, values = [], [], []
    for row in rows:
        if row["food_id"] not in centers:
            continue
        typical, center = centers[row["food_id"]]
        ready.append(row)
        gram.append(typical)
        values.append(np.asarray([row[name] for name in columns]) - center)
    return ready, np.asarray(gram), np.asarray(values).reshape((len(ready), len(columns)))


def fit(rows, columns, penalty):
    centers = arm_centers(rows, columns)
    matched, baseline, matrix = design(rows, centers, columns)
    count = Counter(r["group"] for r in matched)
    weights = np.asarray([1 / count[r["group"]] for r in matched])
    weights /= weights.sum()
    scales = np.maximum(np.sqrt(weights @ matrix**2), .05)
    x = matrix / scales
    y = np.log(np.asarray([r["grams"] for r in matched]) / baseline)
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        error = np.abs(y - x @ beta)
        w = weights * np.minimum(1., DELTA / np.maximum(error, 1e-6))
        beta = np.linalg.solve(x.T @ (w[:, None] * x) + penalty * np.eye(len(columns)), x.T @ (w * y))
    return centers, beta / scales


def predict(rows, columns, model):
    centers, beta = model
    chosen, baselines, matrix = design(rows, centers, columns)
    corrected = baselines * np.exp(np.clip(matrix @ beta, -math.log(2.5), math.log(2.5)))
    return {row["id"]: {"group": row["group"], "food_id": row["food_id"], "meal": row["meal"], "grams": row["grams"],
                        "matched_median": float(baseline), "prediction": float(prediction)}
            for row, baseline, prediction in zip(chosen, baselines, corrected, strict=True)}


def summary(rows, arm):
    if not rows:
        return {}
    groups, meals, errors, signed = defaultdict(list), defaultdict(list), [], []
    for row in rows:
        difference = row[arm] - row["grams"]
        signed.append(difference)
        errors.append(abs(difference))
        groups[row["group"]].append(abs(difference))
        meals[row["meal"]].append(abs(difference))
    return {"targets": len(rows), "meals": len(meals), "people": len(groups), "mae_g": mean(errors),
            "participant_mae_g": mean(map(mean, groups.values())), "meal_mae_g": mean(map(mean, meals.values())),
            "p90_abs_error_g": float(np.quantile(errors, .9)), "bias_g": mean(signed)}


def evaluate(rows, source_counts, output):
    train, development = ([row for row in rows if row["role"] == role] for role in ROLES)
    groups = sorted({row["group"] for row in train})
    cv = {}
    for arm, columns in ARMS.items():
        cv[arm] = {}
        for penalty in PENALTIES:
            predictions = {}
            for participant in groups:
                known = [r for r in train if r["group"] != participant]
                held = [r for r in train if r["group"] == participant]
                if arm_centers(known, columns):
                    predictions.update(predict(held, columns, fit(known, columns, penalty)))
            cv[arm][str(penalty)] = summary(list(predictions.values()), "prediction")
    chosen = {arm: min(PENALTIES, key=lambda p: cv[arm][str(p)]["participant_mae_g"]) for arm in ARMS}
    depth_arm = min(("volume", "area_height"), key=lambda a: cv[a][str(chosen[a])]["participant_mae_g"])
    fitted = {arm: fit(train, columns, chosen[arm]) for arm, columns in ARMS.items()}
    candidates = {arm: predict(development, columns, fitted[arm]) for arm, columns in ARMS.items()}
    independent = defaultdict(list)
    receipt = read(HISTORY / "cohort_receipt.json")
    population_path = HISTORY / "cohort_train.jsonl"
    if digest(population_path) != receipt["role_artifact_hashes"][population_path.name]:
        raise ValueError("Historical cohort no longer matches the independent receipt")
    for line in population_path.read_text().splitlines():
        row = json.loads(line)
        independent[row["food_id"]].append(row["grams"])
    predictions = []
    available = set.intersection(*(set(values) for values in candidates.values()))
    for identifier in sorted(available):
        reference = candidates["area"][identifier]
        if len(independent[reference["food_id"]]) < 6:
            continue
        forecasts = {arm: table[identifier]["prediction"] for arm, table in candidates.items()}
        predictions.append({"id": identifier, **{key: value for key, value in reference.items() if key != "prediction"},
                            "independent_median": median(independent[reference["food_id"]]), **forecasts})
    methods = ("matched_median", "independent_median", *ARMS)
    metrics = {arm: summary(predictions, arm) for arm in methods}
    best = metrics[depth_arm]
    accepted = len(predictions)
    gate = bool(best and best["meals"] >= 20 and best["people"] >= 5
                and accepted >= .65 * source_counts["development"]
                and all(best[k] <= .95 * metrics[b][k] for b in ("matched_median", "independent_median", "area")
                        for k in ("mae_g", "participant_mae_g")))
    result = {
        "source_counts": source_counts, "feature_counts": dict(Counter(row["role"] for row in rows)),
        "train_logo": cv, "selected_penalties": chosen, "candidate": depth_arm,
        "coefficients": {arm: spec[1].tolist() for arm, spec in fitted.items()},
        "development": metrics, "gate_passed": gate, "scored_targets": accepted,
        "holdout_opened": False, "deployed": False, "features_sha256": digest(output / "features.json"),
    }
    save(output / "development_predictions.json", predictions)
    save(output / "result.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "train_logo"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "extract", "evaluate"))
    parser.add_argument("--manifest", type=Path, default=SOURCE / "accepted.jsonl")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    current = protocol(args.manifest)
    plan_file = args.output / "protocol.json"
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        save(plan_file, current)
    else:
        if read(plan_file) != current:
            raise ValueError("Frozen input or protocol changed")
        source = load_source(args.manifest)
        if args.stage == "extract":
            extract(source, args.output, args.threads)
        else:
            evaluate(read(args.output / "features.json")["rows"], dict(Counter(r["role"] for r in source)), args.output)
