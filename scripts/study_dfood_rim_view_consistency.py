"""Check rice-proxy area changes across verified views of the same DFood serving."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from study_dfood_rgb_rice_localization import (
    DISK, GRID, PLATES, RAW, ROOT, WEIGHTS, WEIGHT_SHA, OUT as ROI_OUT,
    cohort as roi_cohort, crop, digest, fit_heatmap, heatmap, read, read_features, region, save, stable,
)
from study_dfood_view_consistency_mass import OUT as VIEW_OUT, cohort as view_cohort

OUT = ROOT / "runs/dfood_rim_view_consistency_v2"
ANGLE_COUNT = 144
RADII = np.linspace(.78, 1.22, 34)
RIM_SAMPLING = 380
CANDIDATE_COUNT = 48
INLIER_RADIUS = .048
MIN_EDGE = 10.
MIN_ARC_RATIO = .50
MIN_VISIBLE_CONTOUR = .78
ARMS = ("pixel_area", "area_over_plate_box", "area_over_fitted_rim")


def read_plate_box(key):
    with np.load(PLATES / f"{key}.npz", allow_pickle=False) as records:
        left, top, right, bottom = records["plate"]
        source_hash = str(records["source_sha"])
        width, height = records["size"]
    path = RAW / (key + ".png")
    if digest(path) != source_hash:
        raise ValueError("Changed source photo since frozen plate cache")
    with Image.open(path) as photo:
        image = ImageOps.exif_transpose(photo).convert("RGB")
    if image.size != (width, height):
        raise ValueError("Frozen pixel dimensions disagree")
    box = [float(a) * float(b) for a, b in zip((left, top, right, bottom), (width, height, width, height), strict=True)]
    return image, box


def fixed_inputs(output, threads, device):
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2Model

    chosen = read(VIEW_OUT / "protocol.json")
    records = read(VIEW_OUT / "predictions.json")["zero_change"]
    source_pairs, _, _ = view_cohort()
    frozen_pairs = [r for r in source_pairs["development"] if r["alternate"]]
    assert len(frozen_pairs) == len(records)
    for a, b in zip(frozen_pairs, records, strict=True):
        assert [a["id"], a["alternate"], a["meal"], a["person"], a["food_id"], list(map(list, a["grams_signature"]))] == [
            b["photo"], b["alternate"], b["meal"], b["group"], b["food_id"], b["grams_signature"],
        ]
    pairs = [(row["photo"], row["alternate"]) for row in records]
    keys = sorted({key for pair in pairs for key in pair})
    assert len(keys) == 2 * len(pairs)
    assert digest(WEIGHTS / "model.safetensors") == WEIGHT_SHA
    roi_reference = read(ROI_OUT / "result.json")
    assert digest(ROI_OUT / "rgb_patches.npz") == roi_reference["features_sha256"]
    cache = read_features(ROI_OUT)
    verified = [row for row in roi_cohort()["mask_train"]
                if row["source_photo"] in cache and cache[row["source_photo"]][2].sum() >= 3]
    assert len(verified) == roi_reference["roi_training_targets"]
    assert not {row["group"] for row in verified} & {r["group"] for r in records}
    head = fit_heatmap(verified, cache, roi_reference["roi_ridge"])
    files = [Path(__file__), Path(__file__).with_name("study_dfood_view_consistency_mass.py"),
             Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
             VIEW_OUT / "protocol.json", VIEW_OUT / "predictions.json", VIEW_OUT / "result.json",
             ROI_OUT / "result.json", ROI_OUT / "protocol.json", ROI_OUT / "rgb_patches.npz",
             WEIGHTS / "model.safetensors", WEIGHTS / "config.json",
             *(PLATES / f"{key}.npz" for key in keys)]
    for key in keys:
        assert digest(PLATES / f"{key}.npz") == chosen["feature_hashes"][key]
    plan = {
        "scope": "Use the unchanged 63 DFood-TJ train-vs-development study pairs from development, "
                 "all with the exact same meal, rice type and complete measured dish/grams vector. "
                 "Pairs have heterogeneous angle/scale and prequalified plate-bbox aspect changes. "
                 "They evaluate repeatability of estimated region areas, not independent weight accuracy.",
        "input": "Frozen original rice locator, fit only on prior true-rice-mask training participants. "
                 "Application uses single RGB image and its automatically located plate box. It never "
                 "uses rice identity, dish weights or a dev mask. A full original RGB rim heuristic "
                 "samples only the vicinity of the predicted plate boundary.",
        "rim_fit": "Sample outer-band gradients on 144 rays in plate-box coordinates. Use constrained "
                   "deterministic ellipse consensus in normalized plate-box coordinates; require "
                   "support over at least 50% of all rays, at least three quadrants and a limited "
                   "largest angular gap, projected contour mostly in frame and plausibly tied to the box. "
                   "No metric scale, camera homography, mound height, or real volume inferred.",
        "statistics": "On paired ROI support compare symmetric relative area difference and absolute log area "
                      "ratio. On pairs with two robust rim fits compare all methods on identical pairs. "
                      "Use cluster bootstrap over participant and report the pair/frame abstention counts.",
        "roi_parameters": {"ridge": roi_reference["roi_ridge"], "cutoff": roi_reference["roi_cutoff"]},
        "rim_parameters": {"rays": ANGLE_COUNT, "radius_interval": [float(RADII.min()), float(RADII.max())],
                           "ellipse_inlier_radius": INLIER_RADIUS, "min_edge": MIN_EDGE,
                           "min_arc_ratio": MIN_ARC_RATIO, "min_visible_contour": MIN_VISIBLE_CONTOUR},
        "device": device, "files": {str(path.relative_to(ROOT)): digest(path) for path in files},
    }
    output.mkdir(parents=True, exist_ok=False)
    save(output / "protocol.json", plan)
    rice = {}
    missing = [key for key in keys if key not in cache]
    if missing:
        torch.set_num_threads(threads)
        encoder = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True).eval().to(device)
        shift = torch.tensor([.485, .456, .406])[:, None, None]
        scale = torch.tensor([.229, .224, .225])[:, None, None]
        with torch.inference_mode():
            for start in range(0, len(missing), 12):
                data, identifiers = [], []
                for identifier in missing[start:start + 12]:
                    result = crop(identifier, [{"source_photo": identifier}])
                    if result is None:
                        continue
                    image, _, _ = result
                    val = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.
                    data.append((val - shift) / scale)
                    identifiers.append(identifier)
                if not data:
                    continue
                batch = encoder(pixel_values=torch.stack(data).to(device)).last_hidden_state[:, 1:].cpu().numpy()
                for identifier, item in zip(identifiers, batch, strict=True):
                    # Reproduce the earlier fp16 cache handoff prior to ordinary float32 normalization.
                    item = item.astype(np.float16).astype(np.float32)
                    item /= np.maximum(np.linalg.norm(item, axis=1, keepdims=True), 1e-6)
                    rice[identifier] = item.reshape(GRID, GRID, -1)
    for identifier in set(keys) & set(cache):
        rice[identifier] = cache[identifier][0]
    proposals = {}
    for identifier, grid in rice.items():
        proposal = region(heatmap((grid, None, None), head), roi_reference["roi_cutoff"])
        if proposal is not None:
            _, soft = proposal
            proposals[identifier] = float(soft * DISK.sum() / GRID ** 2)
    return records, keys, proposals, {"cached_embeddings": len(keys) - len(missing),
                                      "reencoded_embeddings": len(missing), "located_rice_frames": len(proposals)}


def rim_points(image, box):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    scale = RIM_SAMPLING / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (5, 5), .9).astype(np.float32)
    left, top, right, bottom = np.asarray(box) * scale
    w, h = right - left, bottom - top
    center = np.array([(right + left) / 2., (bottom + top) / 2.])
    angles = np.arange(ANGLE_COUNT) * 2. * np.pi / ANGLE_COUNT
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    scale_xy = np.r_[w, h] / 2.
    xy = center + unit[:, None, :] * RADII[None, :, None] * scale_xy
    values = cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    legal = ((xy[..., 0] > 4) & (xy[..., 0] < gray.shape[1] - 5)
             & (xy[..., 1] > 4) & (xy[..., 1] < gray.shape[0] - 5))
    difference = values[:, :-4] - values[:, 4:]
    allowed = legal[:, :-4] & legal[:, 4:]
    # A darker exterior is mildly preferred, but allow an actual pale tabletop outside the rim.
    response = np.abs(difference) * np.where(difference >= 0., 1., .70)
    radius = RADII[2:-2]
    response *= .40 + .60 * np.exp(-.5 * ((radius - .99) / .115) ** 2)
    response[~allowed] = 0.
    chosen = response.argmax(axis=1)
    strong = response[np.arange(ANGLE_COUNT), chosen] >= MIN_EDGE
    return unit[strong] * radius[chosen[strong], None] / 2., np.flatnonzero(strong)


def contour(ellipse, size=180):
    center, extent, angle = ellipse
    theta = np.radians(angle)
    transform = np.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    unit = np.linspace(0., 2 * np.pi, size, endpoint=False)
    coords = np.column_stack((np.cos(unit), np.sin(unit))) * np.asarray(extent) / 2
    return np.asarray(center) + coords @ transform.T


def cv_ellipse(points):
    fit = cv2.fitEllipseDirect(np.asarray(points * 2000., dtype=np.float32))
    return np.asarray(fit[0]) / 2000., np.asarray(fit[1]) / 2000., float(fit[2])


def rim_distance(ellipse, points):
    center, extent, angle = ellipse
    theta = math.radians(angle)
    local = (points - center) @ np.asarray([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    return np.abs(np.linalg.norm(2 * local / extent, axis=1) - 1.)


def plausible(ellipse):
    center, extent, _ = ellipse
    if not all(np.isfinite(a).all() for a in (center, extent)) or min(extent) < .40:
        return False
    shape = contour(ellipse)
    size = np.ptp(shape, axis=0)
    return max(abs(center)) <= .19 and min(size) >= .65 and max(size) <= 1.32


def rim_estimate(image, box, key):
    points, bins = rim_points(image, box)
    stats = {"edge_rays": int(len(points)), "supported_rays": 0}
    if len(points) < round(MIN_ARC_RATIO * ANGLE_COUNT):
        return stats | {"status": "weak_edge_arc"}
    seed = int(sha256(key.encode()).hexdigest()[:16], 16)
    random = np.random.default_rng(seed)
    trials = [points, *[points[random.choice(len(points), size=12, replace=False)] for _ in range(CANDIDATE_COUNT)]]
    best = None
    for trial in trials:
        ellipse = cv_ellipse(trial)
        if not plausible(ellipse):
            continue
        distances = rim_distance(ellipse, points)
        count = int((distances <= INLIER_RADIUS).sum())
        score = (count, -float(np.median(distances)))
        if best is None or score > best[0]:
            best = score, ellipse
    if best is None:
        return stats | {"status": "unstable_ellipse"}
    _, estimate = best
    for _ in range(2):
        accepted = rim_distance(estimate, points) <= INLIER_RADIUS
        refined = cv_ellipse(points[accepted]) if accepted.sum() >= 8 else None
        if refined is None or not plausible(refined):
            break
        estimate = refined
    distances = rim_distance(estimate, points)
    inliers = bins[distances <= INLIER_RADIUS]
    stats["supported_rays"] = int(len(inliers))
    if len(inliers) < round(MIN_ARC_RATIO * ANGLE_COUNT):
        return stats | {"status": "incomplete_boundary_support"}
    distinct = len(set(inliers // (ANGLE_COUNT // 4)))
    largest_gap_deg = float(np.diff(np.r_[inliers, inliers[0] + ANGLE_COUNT]).max() * 360. / ANGLE_COUNT)
    if distinct < 3 or largest_gap_deg > 115.:
        return stats | {"status": "unbalanced_boundary_support", "max_gap_deg": largest_gap_deg}
    w, h = box[2] - box[0], box[3] - box[1]
    shift = (np.asarray(box[:2]) + np.asarray(box[2:])) / 2
    curve = contour(estimate) * [w, h] + shift
    visible = ((curve[:, 0] >= 2) & (curve[:, 0] < image.width - 2)
               & (curve[:, 1] >= 2) & (curve[:, 1] < image.height - 2)).mean()
    if visible < MIN_VISIBLE_CONTOUR:
        return stats | {"status": "ellipse_too_far_outside_image", "visible_contour": float(visible)}
    return stats | {"status": "fit", "visible_contour": float(visible), "max_gap_deg": largest_gap_deg,
                    "area_pixels": float(np.pi / 4 * np.prod(estimate[1]) * w * h),
                    "ellipse": [estimate[0].tolist(), estimate[1].tolist(), estimate[2]],
                    "plate_wh": [w, h], "plate_center": shift.tolist()}


def frame_data(keys, proposals):
    data = {}
    for index, key in enumerate(keys, 1):
        image, box = read_plate_box(key)
        rim = rim_estimate(image, box, key)
        w, h = math.ceil(box[2]) - math.floor(box[0]), math.ceil(box[3]) - math.floor(box[1])
        proxy = proposals.get(key)
        raw_area = proxy * w * h if proxy is not None else None
        normalized = raw_area / rim["area_pixels"] if proxy is not None and rim["status"] == "fit" else None
        data[key] = {"plate_box": box, "rim": rim, "pixel_area": raw_area,
                     "area_over_plate_box": proxy, "area_over_fitted_rim": normalized}
        if index % 20 == 0:
            print("Rim proposals", index, "/", len(keys), flush=True)
    return data


def difference(a, b):
    return {"relative_difference": 2. * abs(a - b) / (a + b), "absolute_log_ratio": abs(math.log(b / a))}


def score(pairs, arm):
    if not pairs:
        return None
    by_group = defaultdict(list)
    for row in pairs:
        by_group[row["group"]].append(row["differences"][arm]["relative_difference"])
    values = [row["differences"][arm]["relative_difference"] for row in pairs]
    return {"pairs": len(pairs), "people": len(by_group), "median_symmetric_relative_jitter": median(values),
            "mean_symmetric_relative_jitter": mean(values), "person_macro_symmetric_relative_jitter": mean(map(mean, by_group.values())),
            "median_absolute_log_jitter": median([row["differences"][arm]["absolute_log_ratio"] for row in pairs]),
            "p90_symmetric_relative_jitter": float(np.quantile(values, .9))}


def interval(pairs, arm, reference):
    if len(pairs) < 2:
        return None
    by_group = defaultdict(list)
    for row in pairs:
        observed = row["differences"]
        by_group[row["group"]].append(observed[arm]["relative_difference"] - observed[reference]["relative_difference"])
    if len(by_group) < 2:
        return None
    groups = sorted(by_group)
    draws = np.random.default_rng(42).integers(0, len(groups), (3000, len(groups)))
    sums = np.asarray([sum(by_group[g]) for g in groups])
    sizes = np.asarray([len(by_group[g]) for g in groups])
    return np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [.025, .975]).tolist()


def paired_scores(inputs, frames):
    pairs = []
    for record in inputs:
        one, two = (frames[record[key]] for key in ("photo", "alternate"))
        comparisons = {arm: difference(one[arm], two[arm]) for arm in ARMS if one[arm] is not None and two[arm] is not None}
        pairs.append({**{k: record[k] for k in ("photo", "alternate", "group", "meal", "food_id", "grams_signature")},
                      "differences": comparisons,
                      "rim_quality": [one["rim"]["status"], two["rim"]["status"]]})
    components = {"all_automatic_rice_pairs": [r for r in pairs if ARMS[0] in r["differences"]],
                  "matched_two_rim_pairs": [r for r in pairs if ARMS[2] in r["differences"]]}
    statistics = {key: {arm: score(values, arm) for arm in (ARMS if key == "matched_two_rim_pairs" else ARMS[:2])}
                  for key, values in components.items()}
    statistics["box_minus_raw_ci"] = interval(components["all_automatic_rice_pairs"], ARMS[1], ARMS[0])
    statistics["rim_minus_box_ci"] = interval(components["matched_two_rim_pairs"], ARMS[2], ARMS[1])
    return pairs, statistics


def montage(output, frames):
    """Freeze an outcome-blind sample from fit and failure status for visual geometry inspection."""
    fits = [k for k, row in frames.items() if row["rim"]["status"] == "fit"]
    failures = [k for k, row in frames.items() if row["rim"]["status"] != "fit"]
    selected = sorted(fits, key=lambda k: stable("rim-review:" + k))[:20] + sorted(failures, key=lambda k: stable("rim-review:" + k))[:4]
    canvas = Image.new("RGB", (5 * 240, math.ceil(len(selected) / 5) * 206), "white")
    layout = ImageDraw.Draw(canvas)
    for index, key in enumerate(selected):
        original, box = read_plate_box(key)
        image = ImageOps.contain(original, (232, 178))
        w, h = image.width / original.width, image.height / original.height
        brush = ImageDraw.Draw(image)
        brush.rectangle((np.asarray(box) * [w, h, w, h]).tolist(), outline="#ffe950", width=1)
        rim = frames[key]["rim"]
        if rim["status"] == "fit":
            points = contour(rim["ellipse"]) * rim["plate_wh"] + rim["plate_center"]
            points = points * [w, h]
            brush.line(list(map(tuple, np.vstack((points, points[0])))), fill="#04f0e8", width=2)
        x, y = (index % 5) * 240, (index // 5) * 206
        canvas.paste(image, (x, y))
        label = "fit" if rim["status"] == "fit" else "abstained"
        layout.text((x + 3, y + 182), f"{key} {label}", fill="black")
    canvas.save(output / "plate_rim_visual_audit.jpg", quality=90)
    save(output / "plate_rim_visual_audit_sample.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    inputs, keys, areas, receipt = fixed_inputs(args.output, args.threads, args.device)
    frames = frame_data(keys, areas)
    rows, stats = paired_scores(inputs, frames)
    save(args.output / "frames.json", frames)
    save(args.output / "pairs.json", rows)
    result = {"planned_pairs": len(inputs), "planned_participants": len({r["group"] for r in inputs}),
              "roi": receipt, "rim_frame_status": dict(Counter(row["rim"]["status"] for row in frames.values())),
              "paired": stats, "heldout_opened": False, "deployed": False,
              "protocol_sha256": digest(args.output / "protocol.json"),
              "saved_frames_sha256": digest(args.output / "frames.json"), "saved_pairs_sha256": digest(args.output / "pairs.json")}
    save(args.output / "result.json", result)
    montage(args.output, frames)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
