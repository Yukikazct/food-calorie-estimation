"""Develop a participant-isolated, rice-specific RGB localization and mass model."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_dilation, label

from study_dfood_roi_depth_mass import (
    HISTORY, ROOT, SOURCE, digest, fit, load_source, predict, read, save, summary,
)

OUT = ROOT / "runs/dfood_rgb_rice_localization_v1"
WEIGHTS = ROOT / "models/dinov2-small"
WEIGHT_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
PLATES = ROOT / "runs/chinese_portion_study_v1/features"
RAW = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
COMPONENTS = ROOT / "runs/dfood_plate_fragment_audit_v1/source_components.json"
HEIGHT = WIDTH = 224
PATCH = 14
GRID = 16
SIDE = (GRID, GRID)
YY, XX = np.meshgrid((np.arange(GRID) + .5) * 2 / GRID - 1,
                     (np.arange(GRID) + .5) * 2 / GRID - 1, indexing="ij")
DISK = XX**2 + YY**2 <= .98**2
ROI_RIDGE = (.05, .2, 1.)
ROI_CUTOFF = (.30, .40, .50)
REGRESSION = (.2, 1., 5.)
MASS_ARMS = {"area": ("log_area",), "area_shape": ("log_area", "log_width", "log_height", "log_plate_aspect")}


def stable(value):
    return sha256(f"dfood-rice-rgb-v1/{value}".encode()).hexdigest()


def cohort():
    official = load_source(SOURCE / "accepted.jsonl")
    receipt = read(HISTORY / "cohort_receipt.json")
    if digest(COMPONENTS) != receipt["source_metadata_hashes"][COMPONENTS.relative_to(ROOT).as_posix()]:
        raise ValueError("Verified foreground component graph changed")
    component_of = {key: name for name, photos in read(COMPONENTS).items() for key in photos}
    roles = defaultdict(list)
    annotated = {row["group"] for row in official if row["role"] == "train"}
    mask_components = {component_of[r["nutr"]] for r in official if r["role"] == "train"}
    for row in official:
        role = "mask_train" if row["role"] == "train" else "mask_development"
        roles[role].append({**row, "source_photo": row["nutr"], "role": role})
    for role in ("train", "development"):
        path = HISTORY / f"cohort_{role}.jsonl"
        if digest(path) != receipt["role_artifact_hashes"][path.name]:
            raise ValueError(f"Pinned cohort changed: {path.name}")
        by_meal = defaultdict(list)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["food_id"] in (0, 15):
                by_meal[row["meal"]].append(row)
        for rows in by_meal.values():
            if len(rows) != 1:
                continue
            row = rows[0]
            if role == "train" and (row["person"] in annotated or component_of[row["id"]] in mask_components):
                continue
            qualified = "mass_train" if role == "train" else "mass_development"
            roles[qualified].append({**row, "source_photo": row["id"], "group": row["person"], "role": qualified})
    people = {r: {row["group"] for row in roles[r]} for r in roles}
    if people["mask_train"] & people["mass_train"] or (
        people["mask_train"] | people["mass_train"]
    ) & (people["mask_development"] | people["mass_development"]):
        raise ValueError("Participants cross region fitting, weight fitting or development")
    parts = (("mask_train",), ("mass_train",), ("mask_development", "mass_development"))
    ids = [{row["source_photo"] for role in group for row in roles[role]} for group in parts]
    signatures = []
    for photo_ids in ids:
        values = []
        for key in photo_ids:
            with np.load(PLATES / f"{key}.npz", allow_pickle=False) as feature:
                values.append((str(feature["source_sha"]), int(str(feature["dhash"]), 16)))
        signatures.append(values)
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            if {component_of[key] for key in ids[left]} & {component_of[key] for key in ids[right]} or any(
                a == b or (x ^ y).bit_count() <= 5 for a, x in signatures[left] for b, y in signatures[right]
            ):
                raise ValueError("Photo or foreground component crosses study roles")
    return roles


def protocol(rows):
    if digest(WEIGHTS / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Reused DINO checkpoint differs from frozen source")
    files = [Path(__file__), Path(__file__).with_name("study_dfood_roi_depth_mass.py"),
             SOURCE / "accepted.jsonl", SOURCE / "overlap_audit.json", HISTORY / "cohort_receipt.json",
             HISTORY / "cohort_train.jsonl", HISTORY / "cohort_development.jsonl",
             COMPONENTS, PLATES.parent / "feature_protocol.json", WEIGHTS / "model.safetensors", WEIGHTS / "config.json"]
    hashes = {row["source_photo"]: digest(PLATES / f'{row["source_photo"]}.npz')
              for role in rows.values() for row in role}
    return {
        "scope": "Known source menu says exactly one of plain rice and mixed grain rice. No image-based name recognition is tested. One train or development image per weighed meal, broader audited foreground dedup. No calibration or final test role is opened.",
        "isolation": "Use the verified official true masks and one set of participants to fit rice patch localization. Exclude all their participants and foreground components from portion regression fitting. Development participants are disjoint with both fit groups. Require no shared foreground component, exact image hash or dHash <=5 among the three groups. Known source rice names are used only to choose the comparison rows and category medians, never as a patch encoder input.",
        "mask": "Reuse pinned plate crop, repaint its exterior, derive a 16x16 grid of DINOv2-S patch embeddings then predict patch-wise area fractions using participant-balanced linear ridge. Compare a small fixed ridge/cutoff grid on train-only participant folds. Select by equal participant average of (1 - coarse IoU) + min(2, relative area error). Foreground region is strongest connected component. Reject if fewer than two centers or most proposal strength is split. Sum soft patch area in its one-patch rim.",
        "mass": "In the mask-free independent training group, fit known-rice category-centered log mass from predicted normalized area, or area, bounding width & height and dish aspect. Log adjustment is robust with grouped training-only penalty selection. Compare both to a same-class train median and a broad original training median, report matched targets and missing coverage. Primary model selected by participant-held-out train MAE and cannot be chosen on development.",
        "parameters": {"ridge": list(ROI_RIDGE), "cutoff": list(ROI_CUTOFF), "mass_penalties": list(REGRESSION)},
        "success": "Development minimum 40 independent meals, 8 people, 65% coverage and >=5% lower matched row and participant MAE than both median controls. True-mask subset reports localization coverage and IoU as a separate endpoint, with fixed no-go if median IoU below 0.5.",
        "inputs": {path.resolve().relative_to(ROOT).as_posix(): digest(path) for path in files},
        "plate_feature_receipts": hashes,
    }


def crop(photo_id, records):
    feature = PLATES / f"{photo_id}.npz"
    with np.load(feature, allow_pickle=False) as receipt:
        plate = receipt["plate"].tolist()
        source_sha = str(receipt["source_sha"])
    path = RAW / f"{photo_id}.png"
    if digest(path) != source_sha:
        raise ValueError(f"Photo bytes changed: {photo_id}")
    if len(plate) != 4:
        return None
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    left, top, right, bottom = np.asarray(plate) * ([photo.width, photo.height] * 2)
    rectangle = math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)
    frame = photo.crop(rectangle).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
    xy = (np.arange(WIDTH) + .5) * 2 / WIDTH - 1
    ellipse = (xy**2 + xy[:, None]**2) <= .98**2
    image = Image.composite(frame, Image.new("RGB", frame.size, (124, 116, 104)),
                             Image.fromarray(ellipse.astype(np.uint8) * 255))
    truth = None
    if mask_record := next((row for row in records if "mask_path" in row), None):
        mask_path = ROOT / mask_record["mask_path"]
        if digest(mask_path) != mask_record["mask_sha256"] or source_sha != mask_record["image_sha256"]:
            raise ValueError(f"Mask source changed: {photo_id}")
        with Image.open(mask_path) as original:
            full = np.asarray(original) == mask_record["mask_index"]
            region = full[rectangle[1]:rectangle[3], rectangle[0]:rectangle[2]]
            if full.sum() >= 64 and region.sum() >= .90 * full.sum():
                mask = np.asarray(Image.fromarray(region).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST)) & ellipse
                truth = mask.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).astype(np.float32)
    return image, (right - left) / (bottom - top), truth


def extract(rows, output, threads):
    import torch
    from transformers import Dinov2Model

    torch.set_num_threads(threads)
    model = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True).eval()
    sources = defaultdict(list)
    for role in rows.values():
        for row in role:
            sources[row["source_photo"]].append(row)
    entries = sorted(sources)
    identifiers, tokens, aspects, targets = [], [], [], []
    shift = torch.tensor([.485, .456, .406])[:, None, None]
    scale = torch.tensor([.229, .224, .225])[:, None, None]
    with torch.inference_mode():
        for start in range(0, len(entries), 8):
            images = []
            context = []
            for photo_id in entries[start:start + 8]:
                inputs = crop(photo_id, sources[photo_id])
                if inputs is None:
                    continue
                image, aspect, truth = inputs
                data = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
                images.append((data - shift) / scale)
                context.append((photo_id, aspect, truth))
            if images:
                grids = model(pixel_values=torch.stack(images)).last_hidden_state[:, 1:].numpy()
                if grids.shape[1:] != (GRID**2, 384) or not np.isfinite(grids).all():
                    raise ValueError("Unexpected RGB token encoding")
                for (photo_id, aspect, truth), grid in zip(context, grids, strict=True):
                    identifiers.append(photo_id)
                    aspects.append(aspect)
                    targets.append(truth if truth is not None else np.zeros(SIDE, dtype=np.float32))
                    tokens.append(grid.astype(np.float16))
            if start % 40 == 0 or start + 8 >= len(entries):
                print(f"Encoded {min(start + 8, len(entries))}/{len(entries)} photos on CPU", flush=True)
    with (output / "rgb_patches.npz").open("xb") as stream:
        np.savez(stream, ids=identifiers, embeddings=tokens, aspects=aspects, targets=targets)


def read_features(output):
    rows = {}
    with np.load(output / "rgb_patches.npz", allow_pickle=False) as table:
        for key, values, aspect, truth in zip(
            table["ids"], table["embeddings"], table["aspects"], table["targets"], strict=True
        ):
            x = values.astype(np.float32)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
            x = x.reshape(GRID, GRID, -1)
            rows[str(key)] = (x, float(aspect), truth)
    return rows


def fit_heatmap(rows, features, ridge):
    participants = Counter(row["group"] for row in rows)
    xs = np.concatenate([features[row["source_photo"]][0][DISK] for row in rows])
    ys = np.concatenate([features[row["source_photo"]][2][DISK] for row in rows])
    weights = np.repeat([1 / participants[row["group"]] for row in rows], DISK.sum()).astype(np.float32)
    weights /= weights.sum()
    x_mean = weights @ xs
    target_mean = float(weights @ ys)
    scale = np.maximum(np.sqrt(weights @ ((xs - x_mean) ** 2)), .005)
    standardized = (xs - x_mean) / scale
    covariance = standardized.T @ (weights[:, None] * standardized)
    cross = standardized.T @ (weights * (ys - target_mean))
    beta = np.linalg.solve(covariance + ridge * np.eye(xs.shape[-1]), cross) / scale
    return beta.astype(np.float32), float(target_mean - x_mean @ beta)


def heatmap(record, model):
    grid, _, _ = record
    return np.clip(grid @ model[0] + model[1], 0., 1.) * DISK


def region(scores, cutoff):
    labels, count = label(scores >= cutoff)
    if not count:
        return None
    score_by = np.bincount(labels.ravel(), weights=scores.ravel(), minlength=count + 1)
    score_by[0] = 0
    strongest = int(np.argmax(score_by))
    mask = labels == strongest
    if not 2 <= mask.sum() <= .55 * DISK.sum() or score_by[strongest] < .7 * score_by.sum():
        return None
    soft = (scores * binary_dilation(mask) * (scores >= cutoff / 2)).sum()
    if soft <= 0:
        return None
    return mask, float(soft / DISK.sum())


def evaluate_region(record, scores, cutoff):
    _, _, support = record
    picked = region(scores, cutoff)
    truth = support >= .5
    if picked is None:
        return {"iou": 0., "area_ape": 1., "covered": False}
    mask, area = picked
    return {"iou": float((mask & truth).sum() / (mask | truth).sum()),
            "area_ape": float(abs(area * DISK.sum() - support[DISK].sum()) / support[DISK].sum()),
            "covered": True}


def choose_mask_model(rows, features):
    people = sorted({row["group"] for row in rows}, key=stable)
    configurations = [(a, b) for a in ROI_RIDGE for b in ROI_CUTOFF]
    outcomes = {p: defaultdict(list) for p in configurations}
    for fold in range(5):
        held = set(people[fold::5])
        train = [r for r in rows if r["group"] not in held]
        validation = [r for r in rows if r["group"] in held]
        for ridge in ROI_RIDGE:
            model = fit_heatmap(train, features, ridge)
            for row in validation:
                info = features[row["source_photo"]]
                scores = heatmap(info, model)
                for cutoff in ROI_CUTOFF:
                    score = evaluate_region(info, scores, cutoff)
                    loss = 1 - score["iou"] + min(2, score["area_ape"])
                    outcomes[ridge, cutoff][row["group"]].append(loss)
    means = {pair: mean(mean(losses) for losses in by_group.values()) for pair, by_group in outcomes.items()}
    ridge, cutoff = min(configurations, key=means.get)
    return fit_heatmap(rows, features, ridge), ridge, cutoff, {str(pair): val for pair, val in means.items()}


def observed(rows, features, model, cutoff):
    accepted = []
    for row in rows:
        info = features.get(row["source_photo"])
        if info is None or (derived := region(heatmap(info, model), cutoff)) is None:
            continue
        mask, area = derived
        yy, xx = np.where(mask)
        accepted.append(dict(row, log_area=math.log(area), log_width=math.log((xx.max() - xx.min() + 1) / GRID),
                             log_height=math.log((yy.max() - yy.min() + 1) / GRID), log_plate_aspect=math.log(info[1])))
    return accepted


def select_mass(train):
    people = sorted({row["group"] for row in train}, key=stable)
    scores = {}
    for arm, fields in MASS_ARMS.items():
        for penalty in REGRESSION:
            predicted = {}
            for fold in range(5):
                held = set(people[fold::5])
                fit_rows = [row for row in train if row["group"] not in held]
                test = [row for row in train if row["group"] in held]
                predicted.update(predict(test, fields, fit(fit_rows, fields, penalty)))
            scores[arm, penalty] = summary(list(predicted.values()), "prediction")
    selected = {arm: min(REGRESSION, key=lambda p: scores[arm, p]["participant_mae_g"]) for arm in MASS_ARMS}
    model = min(MASS_ARMS, key=lambda arm: scores[arm, selected[arm]]["participant_mae_g"])
    return model, selected, {str(key): value for key, value in scores.items()}


def score(rows, root):
    features = read_features(root)
    mask_train, mask_dev = ([r for r in rows[role] if r["source_photo"] in features
                             and features[r["source_photo"]][2].sum() >= 3]
                            for role in ("mask_train", "mask_development"))
    model, ridge, cutoff, roi_cv = choose_mask_model(mask_train, features)
    known_loc = [dict(row, **evaluate_region(features[row["source_photo"]],
                                             heatmap(features[row["source_photo"]], model), cutoff))
                 for row in mask_dev]
    train, dev = (observed(rows[role], features, model, cutoff) for role in ("mass_train", "mass_development"))
    chosen, parameters, mass_cv = select_mass(train)
    methods = {arm: predict(dev, fields, fit(train, fields, parameters[arm])) for arm, fields in MASS_ARMS.items()}
    broad = defaultdict(list)
    for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines():
        row = json.loads(line)
        broad[row["food_id"]].append(row["grams"])
    comparable = []
    for key, value in methods[chosen].items():
        row = {k: v for k, v in value.items() if k != "prediction"}
        row["source_photo"] = key
        row["broad_median"] = median(broad[row["food_id"]])
        comparable.append(dict(row, **{arm: table[key]["prediction"] for arm, table in methods.items()}))
    stats = {arm: summary(comparable, arm) for arm in ("matched_median", "broad_median", *MASS_ARMS)}
    candidate = stats[chosen]
    localized = [r for r in known_loc if r["covered"]]
    known_iou = median(row["iou"] for row in localized) if localized else None
    gate = (candidate and candidate["meals"] >= 40 and candidate["people"] >= 8 and known_iou is not None and known_iou >= .5
            and candidate["targets"] >= .65 * len(rows["mass_development"])
            and all(candidate[k] <= .95 * stats[baseline][k] for baseline in ("matched_median", "broad_median")
                    for k in ("mae_g", "participant_mae_g")))
    result = {
        "input_coverage": {role: {"targets": len(table), "participants": len({r["group"] for r in table})}
                           for role, table in rows.items()},
        "roi_training_targets": len(mask_train), "roi_training_select": roi_cv, "roi_ridge": ridge, "roi_cutoff": cutoff,
        "verified_mask_development": {"geometry_valid": len(known_loc), "covered": sum(r["covered"] for r in known_loc),
                                      "median_iou_when_covered": known_iou,
                                      "median_area_ape_when_covered": median(r["area_ape"] for r in localized) if localized else None},
        "mass_training_after_roi": len(train), "mass_development_after_roi": len(dev),
        "mass_training_cv": mass_cv, "selected_mass": chosen, "parameters": parameters,
        "development": stats, "gate_passed": bool(gate), "holdout_opened": False, "deployed": False,
        "features_sha256": digest(root / "rgb_patches.npz"),
    }
    save(root / "verified_mask_development.json", known_loc)
    save(root / "development_predictions.json", comparable)
    save(root / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_cv")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "extract", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    rows = cohort()
    current = protocol(rows)
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "protocol.json", current)
    else:
        if read(args.output / "protocol.json") != current:
            raise ValueError("Frozen inputs changed")
        if args.stage == "extract":
            extract(rows, args.output, args.threads)
        else:
            score(rows, args.output)
