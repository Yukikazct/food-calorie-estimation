"""Test whether texture inside a confirmed DFood rice mask improves weight estimates."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image

from prepare_dishseg_pilot import ROOT, digest_file, write_json
from study_weighed_meal_allocation import meal_rows


MANIFEST = ROOT / "runs/dfood_weighed_masks_v1/accepted.jsonl"
OUTPUT = ROOT / "runs/dfood_rice_masked_rgb_v1"
ROLE_ORDER = ("train", "development", "calibration", "held_out")
ARMS = ("geometry", "texture", "combined")
REGULARIZATION = (.25, 1., 4.)
MIN_CLASS_ROWS = 8
MIN_CLASS_PEOPLE = 3


def read_json(path):
    return json.loads(path.read_text())


def protocol(manifest):
    return {
        "manifest": digest_file(manifest),
        "script": digest_file(Path(__file__)),
        "scope": "Exactly matched published photo, confirmed rice and manually reviewed source mask. "
                 "Raw RGB outside the labeled rice pixels is replaced before interpolation.",
        "features": "Log visible rice area relative to plate-box area, bounding geometry, solidity proxy and plate aspect. "
                    "Frozen DINOv2-S CLS on the rice-only crop, with aspect-preserving padding.",
        "classes": [0, 15],
        "selection": "Select ridge strengths and one texture-bearing arm by participant-held-out folds of train. "
                     "Gate the frozen arm on development using participant-balanced and per-dish MAE. "
                     "Compare on common coverage against same-dish full training median and geometry-only arm. "
                     "A passed gate allows one fixed run on calibration and held-out.",
        "release_gate": "Require at least 20 matched development targets, 5 independent participants, at least 65% "
                        "of the reviewed development cohort scored, and a 5% lower error on both metrics versus "
                        "all geometry and median controls. An offline result requires a separately evaluated "
                        "source of rice masks before a photo-based deployment.",
        "alpha_candidates": REGULARIZATION,
    }


def checked_manifest(manifest):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    ids = set()
    people_roles = {}
    meals = set()
    images = set()
    for row in rows:
        role = row["role"]
        food = row["food_id"]
        meal_food = (row["meal"], food)
        image_food = (row["nutr"], food)
        if (role not in ROLE_ORDER or food not in (0, 15) or row["id"] in ids
                or meal_food in meals or image_food in images):
            raise ValueError("Invalid or repeated reviewed portion")
        if people_roles.setdefault(row["group"], role) != role:
            raise ValueError("A participant crossed splits")
        ids.add(row["id"])
        meals.add(meal_food)
        images.add(image_food)
    return rows


def reviewed_paths(row):
    photo = ROOT / row["image_path"]
    mask = ROOT / row["mask_path"]
    if digest_file(photo) != row["image_sha256"] or digest_file(mask) != row["mask_sha256"]:
        raise ValueError(f"Source bytes changed after review for {row['id']}")
    return photo, mask


def rice_crop(image, mask, plate):
    """Isolate the labeled rice before resizing, and return measured geometry."""
    if mask.shape != (image.height, image.width) or not plate or len(plate) != 4:
        return None
    a, b, c, d = plate
    if not 0 <= a < c <= 1 or not 0 <= b < d <= 1:
        return None
    ys, xs = mask.nonzero()
    if len(xs) < 64:
        return None
    left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    pw, ph = (c - a) * image.width, (d - b) * image.height
    inside = (xs >= a * image.width) & (xs < c * image.width) & (ys >= b * image.height) & (ys < d * image.height)
    bw, bh = right - left, bottom - top
    occupancy = len(xs) / (pw * ph)
    if not 0 < occupancy < 1 or inside.mean() < .9:
        return None
    geometry = np.log([occupancy, bw / pw, bh / ph, len(xs) / (bw * bh), ph / pw])
    crop = image.crop((left, top, right, bottom)).convert("RGB")
    allowed = Image.fromarray(mask[top:bottom, left:right].astype(np.uint8) * 255)
    fill = (124, 116, 104)
    rgb = Image.composite(crop, Image.new("RGB", crop.size, fill), allowed)
    rgb.thumbnail((200, 200), Image.Resampling.BICUBIC)
    normalized = Image.new("RGB", (224, 224), fill)
    normalized.paste(rgb, ((224 - rgb.width) // 2, (224 - rgb.height) // 2))
    return normalized, geometry


def extract(rows, role, output, protocol_data):
    import torch
    from transformers import Dinov2Model
    from foodcal.chinese_portions import DINO_SHA, encoder_tokens

    weights = ROOT / "models/dinov2-small"
    if digest_file(weights / "model.safetensors") != DINO_SHA:
        raise ValueError("Local DINOv2 weights do not match the frozen source")
    settings = {**protocol_data, "dino_sha256": DINO_SHA}
    record = output / "protocol.json"
    output.mkdir(parents=True, exist_ok=True)
    if record.is_file() and read_json(record) != settings:
        raise ValueError("The fixed input or protocol changed. Choose a separate output.")
    if not record.is_file():
        write_json(record, settings)
    if role in ("calibration", "held_out") and not read_json(output / "development.json")["gate_passed"]:
        raise ValueError("Development has not approved inspection of this split")
    destination = output / (role + "_features.npz")
    if destination.exists():
        raise FileExistsError(destination)
    planned = [r for r in rows if r["role"] == role]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    dino = Dinov2Model.from_pretrained(weights, local_files_only=True).to(device).eval()
    ids, geometries, embeddings, excluded = [], [], [], []
    for start in range(0, len(planned), 8):
        crops, batch_rows = [], []
        for row in planned[start:start + 8]:
            photo_path, mask_path = reviewed_paths(row)
            with Image.open(photo_path) as photo, Image.open(mask_path) as mask:
                labels = np.asarray(mask)
                view = rice_crop(photo, labels == row["mask_index"], row["plate_bbox"])
            if view is None:
                excluded.append(row["id"])
                continue
            crop, geometry = view
            crops.append(crop)
            batch_rows.append((row["id"], geometry))
        if crops:
            with torch.inference_mode():
                features = encoder_tokens(dino, crops, "dino")[:, 0].float().cpu().numpy()
            for (identifier, geometry), encoded in zip(batch_rows, features, strict=True):
                if not np.isfinite(encoded).all() or not np.linalg.norm(encoded) > 0:
                    raise ValueError(f"Invalid embedding for {identifier}")
                ids.append(identifier)
                geometries.append(geometry)
                embeddings.append(encoded / np.linalg.norm(encoded))
    with destination.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, geometry=geometries, embedding=embeddings)
    write_json(output / (role + "_coverage.json"),
               {"reviewed": len(planned), "encoded": len(ids), "plate_or_mask_unusable": excluded})
    print(role, len(ids), "of", len(planned), "encoded on", device)


def records(rows, role, out):
    index = {r["id"]: r for r in rows if r["role"] == role}
    with np.load(out / (role + "_features.npz"), allow_pickle=False) as table:
        features = zip(table["ids"], table["geometry"], table["embedding"], strict=True)
        return [dict(index[key], geometry=geometry, embedding=embedding) for key, geometry, embedding in features]


def design(train, validation):
    known = np.array([r["geometry"] for r in train])
    new = np.array([r["geometry"] for r in validation])
    scale = np.maximum(.10, known.std(axis=0))
    train_vis = np.array([r["embedding"] for r in train])
    dev_vis = np.array([r["embedding"] for r in validation])

    def geom(left, right):
        return np.exp(-.5 * np.mean(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=-1))

    def texture(left, right):
        return ((1 + left @ right.T) * .5) ** 2

    geo = (geom(known, known), geom(new, known))
    rgb = (texture(train_vis, train_vis), texture(dev_vis, train_vis))
    return {"geometry": geo, "texture": rgb,
            "combined": tuple((a + b) * .5 for a, b in zip(geo, rgb, strict=True))}


def predict(train, val, settings):
    output = {}
    for food in (0, 15):
        known = [r for r in train if r["food_id"] == food]
        targets = [r for r in val if r["food_id"] == food]
        if not targets or len(known) < MIN_CLASS_ROWS or len({r["group"] for r in known}) < MIN_CLASS_PEOPLE:
            continue
        grams = np.array([r["grams"] for r in known])
        prior = float(np.median(grams))
        clipped = np.clip(grams, *np.quantile(grams, [.05, .95]))
        kernels = design(known, targets)
        estimates = {}
        for arm, alpha in settings.items():
            kernel, projection = kernels[arm]
            coeffs = np.linalg.solve(kernel + alpha * np.eye(len(kernel)), clipped - prior)
            estimates[arm] = np.clip(prior + projection @ coeffs, 1., float(grams.max()) * 1.25)
        for i, row in enumerate(targets):
            output[row["id"]] = {"id": row["id"], "group": row["group"], "food_id": food,
                                 "grams": row["grams"], "matched_median": prior,
                                 **{arm: float(values[i]) for arm, values in estimates.items()}}
    return output


def metrics(rows, method):
    if not rows:
        return {"mae": None, "participant_mae": None, "p90": None}
    errors = np.array([abs(r["grams"] - r[method]) for r in rows])
    people = np.array([r["group"] for r in rows])
    return {"mae": float(errors.mean()), "participant_mae": mean(float(errors[people == p].mean()) for p in set(people)),
            "p90": float(np.quantile(errors, .9))}


def selected_strengths(train):
    cv = {arm: {} for arm in ARMS}
    for alpha in REGULARIZATION:
        validation = []
        for person in sorted({r["group"] for r in train}):
            fold = predict([r for r in train if r["group"] != person], [r for r in train if r["group"] == person],
                           {arm: alpha for arm in ARMS})
            validation.extend(fold.values())
        if not validation:
            raise ValueError("Insufficient training groups for participant-held-out selection")
        for arm in ARMS:
            cv[arm][alpha] = metrics(validation, arm)
    settings = {arm: min(REGULARIZATION, key=lambda alpha: cv[arm][alpha]["participant_mae"]) for arm in ARMS}
    selected = min(("texture", "combined"), key=lambda arm: cv[arm][settings[arm]]["participant_mae"])
    return settings, selected, cv


def report(rows, role, output):
    train = records(rows, "train", output)
    settings_file = output / "fit.json"
    if settings_file.is_file():
        lock = read_json(settings_file)
    else:
        if role != "development":
            raise ValueError("Training and development must precede this split")
        settings, selected, cv = selected_strengths(train)
        lock = {"alpha": settings, "selected": selected, "train_cv": cv,
                "train_features": digest_file(output / "train_features.npz")}
        write_json(settings_file, lock)
    if lock["train_features"] != digest_file(output / "train_features.npz"):
        raise ValueError("Training features changed after model selection")
    if role != "development" and not read_json(output / "development.json")["gate_passed"]:
        raise ValueError("Development did not pass its frozen gate")
    val = records(rows, role, output)
    predicted = list(predict(train, val, lock["alpha"]).values())
    source_train, _ = meal_rows("train")
    for r in predicted:
        key = f"dfood_{r['food_id']:03d}"
        r["full_median"] = median(p["grams"][key] for p in source_train if key in p["grams"])
    methods = [*ARMS, "matched_median", "full_median"]
    overall = {method: metrics(predicted, method) for method in methods}
    counts = read_json(output / (role + "_coverage.json"))
    supported = len(predicted)
    people = len({r["group"] for r in predicted})
    chosen = lock["selected"]
    comparisons = overall[chosen]
    passed = supported >= 20 and people >= 5 and supported >= counts["reviewed"] * .65 and all(
        comparisons[field] <= .95 * overall[baseline][field]
        for field in ("mae", "participant_mae") for baseline in ("geometry", "matched_median", "full_median"))
    result = {"role": role, "reviewed": counts["reviewed"], "encoded": counts["encoded"], "scored": supported,
              "people": people, "selected": chosen, "metrics": overall, "gate_passed": passed,
              "by_food": {food: {method: metrics([r for r in predicted if r["food_id"] == food], method)
                                for method in methods} for food in (0, 15)}}
    for name, data in ((role + ".json", result), (role + "_predictions.json", predicted)):
        if (output / name).exists():
            raise FileExistsError(output / name)
        write_json(output / name, data)
    print(json.dumps({k: v for k, v in result.items() if k != "by_food"}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "score"))
    parser.add_argument("role", choices=ROLE_ORDER)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    frozen = protocol(args.manifest)
    frozen["alpha_candidates"] = list(REGULARIZATION)
    rows = checked_manifest(args.manifest)
    if args.stage == "extract":
        extract(rows, args.role, args.output, frozen)
    else:
        receipt = read_json(args.output / "protocol.json")
        if not all(receipt.get(key) == value for key, value in frozen.items()):
            raise ValueError("Dataset or protocol changed")
        if args.role == "train":
            parser.error("Train scoring is run with the development report")
        report(rows, args.role, args.output)


if __name__ == "__main__":
    main()
