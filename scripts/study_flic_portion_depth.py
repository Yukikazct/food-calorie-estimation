"""Compare 2D region geometry and monocular depth on weighed FLIC tray courses."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.chinese_portions import DINO_SHA
from foodcal.context_mass import letterbox_tensor
from foodcal.fpb import sha256_file
from prepare_fpb_instance_mass import atomic_json

DINO = ROOT / "models/dinov2-small"
DEPTH = ROOT / "models/depth-anything-v2-small"
DEPTH_SHA = "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"
OUT = ROOT / "runs/flic_portion_depth_v3"
SOURCE = ROOT / "data/processed/flic_v1_full_rgb_v1"
COURSES = ("first", "second", "side")
PENALTIES = (.01, .1, 1., 10.)
ARMS = {
    "area": ("area",),
    "geometry": ("area", "shape"),
    "geometry_depth": ("area", "shape", "depth"),
    "geometry_rgb": ("area", "shape", "rgb"),
    "geometry_depth_rgb": ("area", "shape", "depth", "rgb"),
}
SEED = "flic-fixed-tray-20261125:"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ref_key(value):
    return sha256((SEED + value).encode()).hexdigest()


def freeze(source, output, device):
    photos = read(source / "photos.json")
    answer = read(source / "answer_key.json")
    if set(photos) != set(answer) or len({row["meal_group"] for row in photos.values()}) != len(photos):
        raise ValueError("Mismatched or reused tray identity")
    for filename, expected in read(source / "audit.json")["output_sha256"].items():
        if sha256_file(source / filename) != expected:
            raise ValueError(f"Changed FLIC source audit output: {filename}")
    days = sorted({row["capture_day"] for row in photos.values()}, key=ref_key)
    if len(photos) < 60 or len(days) < 12:
        raise ValueError("Too few frozen FLIC photos or days")
    final_days = days[:max(4, round(len(days) * .23))]
    fit_days = days[len(final_days):]
    paths = [source / value for value in ("photos.json", "answer_key.json", "audit.json")]
    if sha256_file(DINO / "model.safetensors") != DINO_SHA or sha256_file(DEPTH / "model.safetensors") != DEPTH_SHA:
        raise ValueError("Unverified feature encoders")
    paths.extend([Path(__file__), ROOT / "foodcal/context_mass.py", DINO / "model.safetensors",
                  DINO / "config.json", DEPTH / "model.safetensors", DEPTH / "config.json",
                  DEPTH / "preprocessor_config.json"])
    protocol = {
        "source": str(source.relative_to(ROOT)), "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        "fit_days": fit_days, "final_days": final_days, "seed": SEED, "device": device,
        "input": "One fixed-camera pre-meal RGB. The released ground-truth course masks and corresponding "
                 "course/dish names are explicitly supplied to all arms. No leftovers, true total tray grams, "
                 "depth sensor, readings or other courses' grams are inputs. The target is a listed positive, "
                 "scale-weighed course portion. The paper's own after-meal area-ratio task is different.",
        "split": "Date groups from source photo filenames only, preserving source meal and tray scope. "
                 "Withhold the first 23% of dates by seeded SHA-256 ranking (minimum four). "
                 "Separate immutable ground truths from photo inputs before running. Select every arm using "
                 "five date folds on remaining dates. Held-out targets are inaccessible to development "
                 "extraction and modeling. Daily diner identity is unavailable.",
        "exclusion": "Focus on audit-accepted true weights with a corresponding course mask. Exclude bread "
                     "because the serving baseline is assigned rather than weighed. No held-out date model "
                     "feature enters tuning. Quarantine exact cross-date pixel duplicates. Redact the "
                     "fixed display region and detect the QR geometry without decoding. Close the visual "
                     "arms on missed QR localization using a missing-feature marker, retaining the target.",
        "approach": "Course median and dish median control. Fit log mass residual above a dish median "
                    "with course fallback. Area is mask fraction; geometry adds bbox dimensions, aspect, "
                    "extent and compactness. Depth uses the relative inverse-depth distribution "
                    "and positive residual above a robust local plane in nearby nonfood pixels. Crop RGB "
                    "DINOv2-S features are masked outside the course. All arms share the same dates/targets.",
        "model_selection": "Fixed five date-group train folds; choose ridge strength by date-equal then paired "
                           "MAE. Within each fit, compute row references excluding its own serving date. "
                           "Final open only if the best depth-bearing arm is at least 5% better on both "
                           "development MAEs than geometry and geometry+RGB, and beats same-dish median.",
        "arms": {name: list(features) for name, features in ARMS.items()}, "penalties": list(PENALTIES),
    }
    output.mkdir(parents=True, exist_ok=False)
    for role, capture_days in (("development", fit_days), ("final", final_days)):
        photo_inputs, keys = {}, {}
        for key, row in photos.items():
            if row["capture_day"] not in capture_days:
                continue
            annotations = answer[key]
            if annotations["image_sha256"] != row["image_sha256"]:
                raise ValueError("Measured label and photo digest disagree")
            items = {item["course"]: item for item in annotations["items"] if item["course"] in COURSES}
            if len(items) != len(annotations["items"]):
                raise ValueError("Unexpected or repeated course for a tray")
            photo_inputs[key] = row | {
                "mask_path": annotations["mask_path"], "mask_sha256": annotations["mask_sha256"],
                "courses": {course: {k: v for k, v in item.items() if k != "weight_g"}
                            for course, item in items.items()},
            }
            keys[key] = {course: item["weight_g"] for course, item in items.items()}
        for kind, record in (("inputs", photo_inputs), ("truth", keys)):
            filename = f"{role}_{kind}.json"
            file = output / filename
            atomic_json(file, record)
            protocol[f"{role}_{kind}_sha256"] = sha256_file(file)
    atomic_json(output / "protocol.json", protocol)


def checked(output):
    plan = read(output / "protocol.json")
    for path, wanted in plan["files"].items():
        if sha256_file(ROOT / path) != wanted:
            raise ValueError(f"Changed frozen FLIC source or implementation: {path}")
    return plan, ROOT / plan["source"]


def footprint(mask):
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    height, width = mask.shape
    area = float(mask.mean())
    contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = max(1., sum(cv2.arcLength(part, closed=True) for part in contour))
    rect = (x1 - x0) * (y1 - y0)
    shape = (math.log((x1 - x0) / width), math.log((y1 - y0) / height),
             math.log(mask.sum() / rect), math.log(max(1e-6, (4 * math.pi * mask.sum()) / perimeter ** 2)))
    return (x0, y0, x1, y1), (math.log(area),), tuple(float(value) for value in shape)


def masked_crop(image, mask, box):
    left, top, right, bottom = box
    pad = round(max(right - left, bottom - top) * .07)
    bounds = (max(0, left - pad), max(0, top - pad), min(image.width, right + pad), min(image.height, bottom + pad))
    photo = image.crop(bounds)
    alpha = Image.fromarray(mask.astype(np.uint8) * 255).crop(bounds)
    return Image.composite(photo, Image.new("RGB", photo.size, (114, 114, 114)), alpha)


def redact(image, detector):
    pixels = np.array(image)
    height, width = pixels.shape[:2]
    found, points = detector.detect(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY))
    forbidden = np.zeros((height, width), dtype=np.uint8)
    forbidden[round(height * 380 / 480):, round(width * 230 / 640):round(width * 420 / 640)] = 1
    if found and points is not None and points.shape == (1, 4, 2):
        hull = points[0] - points[0].mean(axis=0)
        hull = np.rint(points[0] + .20 * hull).astype(np.int32)
        cv2.fillConvexPoly(forbidden, hull, 1)
    else:
        return None, forbidden.astype(bool)
    pixels[forbidden != 0] = (114, 114, 114)
    return Image.fromarray(pixels), forbidden.astype(bool)


def local_depth(depth, mask, union):
    low, high = np.quantile(depth, [.1, .9])
    span = max(float(high - low), 1e-6)
    normalized = (depth - low) / span
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    ring = (dist >= 4.) & (dist <= 26.) & ~union
    y, x = np.nonzero(ring)
    sub_y, sub_x = np.nonzero(mask)
    # Scale the plane coordinates by the image size. Downsample the ring deterministically.
    if len(x) >= 120:
        select = slice(None, None, max(1, len(x) // 1400))
        height, width = depth.shape
        design = np.column_stack((np.ones(len(x[select])), x[select] / width, y[select] / height))
        values = normalized[y[select], x[select]]
        weights = np.ones(len(values))
        for _ in range(4):
            square = np.sqrt(weights)
            plane = np.linalg.lstsq(design * square[:, None], values * square, rcond=None)[0]
            residual = np.abs(values - design @ plane)
            weights = np.minimum(1., max(.02, 2.5 * np.median(residual)) / np.maximum(residual, 1e-9))
        predicted_plane = plane[0] + plane[1] * sub_x / width + plane[2] * sub_y / height
        shift = normalized[mask] - predicted_plane
        height = float(np.clip(shift, 0., 3.).mean())
        p90 = float(np.clip(np.quantile(shift, .9), -.75, 3.))
        near_available = 1.
    else:
        height, p90, near_available = 0., 0., 0.
    thickness = np.quantile(normalized[mask], [.25, .5, .75])
    return [math.log(max(.01, height)), p90, near_available, float(thickness[1]),
            float(thickness[2] - thickness[0]), math.log(max(.01, height) * mask.mean())]


def read_role(output, plan, role, kind):
    file = output / f"{role}_{kind}.json"
    if sha256_file(file) != plan[f"{role}_{kind}_sha256"]:
        raise ValueError("A frozen role manifest changed")
    return read(file)


def images_for(photos, days):
    redactor = cv2.QRCodeDetector()
    for key, row in sorted(photos.items()):
        if row["capture_day"] not in days:
            raise ValueError("Photo admitted to the wrong date role")
        photo_path = ROOT / row["image_path"]
        mask_path = ROOT / row["mask_path"]
        if sha256_file(photo_path) != row["image_sha256"] or sha256_file(mask_path) != row["mask_sha256"]:
            raise ValueError(f"Changed source RGB or course mask: {key}")
        with Image.open(photo_path) as im, Image.open(mask_path) as annotation:
            image = im.convert("RGB")
            colors = np.asarray(annotation.convert("RGB"))
        if image.size != (row["width"], row["height"]) or colors.shape[:2] != (image.height, image.width):
            raise ValueError(f"Mask and RGB dimensions disagree: {key}")
        source_pixels = sha256(repr(image.size).encode() + image.tobytes()).hexdigest()
        safe_image, forbidden = redact(image, redactor)
        targets = []
        for course, target in row["courses"].items():
            mask = np.all(colors == target["mask_rgb"], axis=2)
            if int(mask.sum()) != target["mask_pixels"] or mask.sum() < 16:
                raise ValueError(f"Audited area disagrees: {key}/{course}")
            bounds, area, shape = footprint(mask)
            safe_mask = mask & ~forbidden
            visible = int(safe_mask.sum()) / int(mask.sum())
            visual_ok = safe_image is not None and visible >= .9
            crop = masked_crop(safe_image, safe_mask, bounds) if visual_ok else None
            targets.append(({"photo": key, "course": course, "dish": target["name"],
                             "date": row["capture_day"], "photo_pixels": source_pixels,
                             "visual_ok": visual_ok, "visible_food_fraction": visible},
                            safe_mask, area, shape, crop))
        if targets:
            yield safe_image, np.any(colors, axis=2) | forbidden, targets


@torch.inference_mode()
def extract(output, role):
    import torch.nn.functional as F
    from transformers import Dinov2Model, DPTImageProcessor, DepthAnythingForDepthEstimation

    plan, _ = checked(output)
    if role == "final":
        selection = locked_selection(output)
        if not selection["passed"]:
            raise ValueError("No development-approved depth arm")
    target, rows_file = output / f"{role}_features.npz", output / f"{role}_ids.json"
    if target.exists() or rows_file.exists():
        raise FileExistsError("Features for this role are already fixed")
    photos = read_role(output, plan, role, "inputs")
    device = plan["device"]
    dino = Dinov2Model.from_pretrained(DINO, local_files_only=True).to(device).eval()
    depth_processor = DPTImageProcessor.from_pretrained(DEPTH, local_files_only=True)
    depth_model = DepthAnythingForDepthEstimation.from_pretrained(DEPTH, local_files_only=True).to(device).eval()
    known_days = set(plan[("fit" if role == "development" else "final") + "_days"])
    rows, features = [], defaultdict(list)
    for index, (image, union, targets) in enumerate(images_for(photos, known_days), 1):
        visual = [item for item in targets if item[-1] is not None]
        encoded = {}
        if visual:
            tray = depth_model(pixel_values=depth_processor(images=image, return_tensors="pt").pixel_values.to(device))
            depth = F.interpolate(tray.predicted_depth.unsqueeze(1), size=(image.height, image.width),
                                  mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            images = torch.stack([letterbox_tensor(item[-1]) for item in visual]).to(device)
            vectors = F.normalize(dino(pixel_values=images).last_hidden_state[:, 0], dim=1).float().cpu().numpy()
            encoded = {row["course"]: (local_depth(depth, mask, union) + [1.], np.append(vector, 1.))
                       for vector, (row, mask, _, _, _) in zip(vectors, visual, strict=True)}
        for row, _, area, shape, _ in targets:
            depth_features, rgb_features = encoded.get(row["course"], (np.zeros(7), np.zeros(385)))
            rows.append(row)
            for key, value in (("area", area), ("shape", shape), ("depth", depth_features), ("rgb", rgb_features)):
                features[key].append(value)
        if index % 20 == 0:
            print(role, index, "tray photos", flush=True)
    arrays = {key: np.asarray(value, dtype=np.float32) for key, value in features.items()}
    if not rows or any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Incomplete or invalid features")
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    atomic_json(rows_file, {"rows": rows, "feature_sha256": sha256_file(target),
                            "protocol_sha256": sha256_file(output / "protocol.json")})
    print(role, len(rows), "valid course feature rows", flush=True)


def dataset(output, role, plan):
    file = output / f"{role}_features.npz"
    info = read(output / f"{role}_ids.json")
    if (info["feature_sha256"] != sha256_file(file)
            or info["protocol_sha256"] != sha256_file(output / "protocol.json")):
        raise ValueError("Feature bytes changed")
    truth = read_role(output, plan, role, "truth")
    days = set(plan[("fit" if role == "development" else "final") + "_days"])
    excluded = set()
    for row in info["rows"]:
        if row["date"] not in days:
            raise ValueError("Wrong date in frozen feature rows")
    by_image = defaultdict(set)
    for row in info["rows"]:
        by_image[row["photo_pixels"]].add(row["photo"])
    excluded.update(photo for matches in by_image.values() if len(matches) > 1 for photo in matches)
    if role == "final":
        prior = read(output / "development_ids.json")["rows"]
        train_pixels = {r["photo_pixels"] for r in prior}
        excluded.update(row["photo"] for row in info["rows"] if row["photo_pixels"] in train_pixels)
    indices = [i for i, row in enumerate(info["rows"]) if row["photo"] not in excluded]
    rows = [info["rows"][i] for i in indices]
    data = {key: np.array([row[key] for row in rows]) for key in ("date", "course", "dish")}
    data["truth"] = np.asarray([truth[row["photo"]][row["course"]] for row in rows])
    if (not np.isfinite(data["truth"]).all() or (data["truth"] <= 0).any()
            or len({(row["photo"], row["course"]) for row in rows}) != len(rows)):
        raise ValueError("Nonpositive or duplicate measured weights")
    data["rows"] = rows
    data["hash_duplicates"] = sorted(excluded)
    with np.load(file, allow_pickle=False) as cache:
        values = {key: cache[key][indices].astype(np.float64) for key in cache.files}
    common, area = [np.asarray(data["course"] == key, dtype=np.float64) for key in COURSES], values["area"][:, 0]
    data["features"] = {arm: np.column_stack([*common, *(area * column for column in common),
                                              *(values[key] for key in keys)])
                        for arm, keys in ARMS.items()}
    return data


def subset(data, mask):
    return {key: value[mask] for key, value in data.items() if isinstance(value, np.ndarray)} | {
        "features": {arm: value[mask] for arm, value in data["features"].items()}
    }


def anchor(train, evaluation):
    masses = train["truth"]
    courses = {name: np.median(masses[train["course"] == name]) for name in set(train["course"])}
    dishes = defaultdict(list)
    for code, course, mass in zip(train["dish"], train["course"], masses, strict=True):
        dishes[course, code].append(mass)
    full = {key: np.median(values) for key, values in dishes.items() if len(values) >= 3}
    default = float(np.median(masses))
    group = np.array([courses.get(course, default) for course in evaluation["course"]])
    known = np.array([full.get((course, dish), fallback)
                      for course, dish, fallback in zip(evaluation["course"], evaluation["dish"], group, strict=True)])
    return group, known


def model_inputs(train, evaluation):
    training_anchor = np.empty(len(train["truth"]))
    for day in set(train["date"]):
        own = train["date"] == day
        training_anchor[own] = anchor(subset(train, ~own), subset(train, own))[1]
    _, evaluation_anchor = anchor(train, evaluation)
    return training_anchor, evaluation_anchor


def fit_predict(train, evaluation, arm, penalty, anchors):
    train_anchor, evaluation_anchor = anchors
    dataset = train["features"][arm]
    target = np.log(train["truth"] / train_anchor)
    counts = Counter(train["date"])
    w = np.array([1. / counts[date] for date in train["date"]])
    w /= w.sum()
    center = w @ dataset
    scale = np.maximum(np.sqrt(w @ (dataset - center) ** 2), .015)
    x = np.column_stack((np.ones(len(dataset)), (dataset - center) / scale))
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 0.
    iterations = w.copy()
    for _ in range(5):
        weighted = x.T * iterations
        coefficients = np.linalg.solve(weighted @ x + reg, weighted @ target)
        residual = np.abs(x @ coefficients - target)
        iterations = w * np.minimum(1., .3 / np.maximum(1e-8, residual))
    query = np.column_stack((np.ones(len(evaluation["date"])), (evaluation["features"][arm] - center) / scale))
    return evaluation_anchor * np.exp(np.clip(query @ coefficients, -1.55, 1.55))


def score(truth, estimates, groups):
    errors = abs(estimates - truth)
    balance = {key: float(errors[groups == key].mean()) for key in sorted(set(groups))}
    return {"count": len(errors), "days": len(balance), "mae": float(errors.mean()),
            "date_macro_mae": float(np.mean(list(balance.values()))), "p90": float(np.quantile(errors, .9)),
            "signed_error": float((estimates - truth).mean()), "by_date_mae": balance}


def report(data, forecasts):
    metrics = {arm: score(data["truth"], estimates, data["date"]) for arm, estimates in forecasts.items()}
    rows = [{**row, "grams": float(data["truth"][i]), **{arm: float(values[i]) for arm, values in forecasts.items()}}
            for i, row in enumerate(data["rows"])]
    dosage = {course: {arm: score(data["truth"][mask], values[mask], data["date"][mask])
                       for arm, values in forecasts.items()}
              for course in COURSES if (mask := data["course"] == course).any()}
    return rows, {"photos": len({r["photo"] for r in rows}), "metrics": metrics,
                  "portions_with_redacted_visual_features": sum(r["visual_ok"] for r in rows),
                  "by_course": dosage, "duplicate_photos_excluded": data["hash_duplicates"]}


def develop(output):
    plan, _ = checked(output)
    if (output / "selection.json").exists():
        raise FileExistsError("Development was already scored")
    data = dataset(output, "development", plan)
    days = sorted(set(data["date"]), key=ref_key)
    if len(days) < 8:
        raise ValueError("Insufficient usable independent training-date groups")
    trials = {arm: {p: np.empty(len(data["truth"])) for p in PENALTIES} for arm in ARMS}
    baseline = {arm: np.empty(len(data["truth"])) for arm in ("course_median", "dish_median")}
    for fold in range(5):
        mask = np.isin(data["date"], days[fold::5])
        train, validation = subset(data, ~mask), subset(data, mask)
        anchors = model_inputs(train, validation)
        for key, prediction in zip(baseline, anchor(train, validation), strict=True):
            baseline[key][mask] = prediction
        for arm, candidates in trials.items():
            for penalty in candidates:
                candidates[penalty][mask] = fit_predict(train, validation, arm, penalty, anchors)
    forecast, chosen, grid = dict(baseline), {}, {}
    for arm, values in trials.items():
        metrics = {p: score(data["truth"], v, data["date"]) for p, v in values.items()}
        best = min(metrics, key=lambda p: (metrics[p]["date_macro_mae"], metrics[p]["mae"], p))
        grid[arm] = metrics
        forecast[arm], chosen[arm] = values[best], best
    rows, result = report(data, forecast)
    result["candidates"] = grid
    atomic_json(output / "development_predictions.json", rows)
    atomic_json(output / "development.json", result)
    metrics = result["metrics"]
    controls = ("geometry", "geometry_rgb", "dish_median")
    primary = min(("geometry_depth", "geometry_depth_rgb"),
                  key=lambda arm: (metrics[arm]["date_macro_mae"], metrics[arm]["mae"], arm))
    passed = all(metrics[primary][key] <= .95 * metrics[baseline][key] for baseline in controls
                 for key in ("mae", "date_macro_mae"))
    atomic_json(output / "selection.json", {"primary": primary, "ridge": chosen, "passed": passed,
                                           "held_out_used_for_selection": False,
                                           "protocol_sha256": sha256_file(output / "protocol.json"),
                                           "development_sha256": sha256_file(output / "development.json"),
                                           "development_ids_sha256": sha256_file(output / "development_ids.json")})
    print("development", primary, passed, {name: round(row["mae"], 2) for name, row in metrics.items()})


def locked_selection(output):
    lock = read(output / "selection.json")
    for name in ("protocol", "development", "development_ids"):
        if lock[f"{name}_sha256"] != sha256_file(output / f"{name}.json"):
            raise ValueError(f"Changed FLIC prerequisite: {name}")
    return lock


def final(output):
    plan, _ = checked(output)
    lock = locked_selection(output)
    if not lock["passed"] or (output / "final.json").exists():
        raise ValueError("No approved unseen final evaluation")
    train, held = (dataset(output, role, plan) for role in ("development", "final"))
    if set(train["date"]) & set(held["date"]):
        raise ValueError("Serving dates cross isolation groups")
    anchors = model_inputs(train, held)
    forecast = dict(zip(("course_median", "dish_median"), anchor(train, held), strict=True))
    for arm in ("area", "geometry", "geometry_rgb", lock["primary"]):
        forecast[arm] = fit_predict(train, held, arm, lock["ridge"][arm], anchors)
    rows, result = report(held, forecast)
    atomic_json(output / "final_predictions.json", rows)
    atomic_json(output / "final.json", result | {"lock_sha256": sha256_file(output / "selection.json"),
                                                "predictions_sha256": sha256_file(output / "final_predictions.json")})
    print("final", {name: round(row["mae"], 2) for name, row in result["metrics"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "extract", "develop", "final"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--role", choices=("development", "final"), default="development")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze(args.source.resolve(), args.output, args.device)
    elif args.stage == "extract":
        extract(args.output, args.role)
    else:
        {"develop": develop, "final": final}[args.stage](args.output)
