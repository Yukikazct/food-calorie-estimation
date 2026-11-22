"""Replay previously weighed, visually reviewed single-dish photos across distinct meals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image, ImageOps

from prepare_dishseg_pilot import ROOT, digest_file, write_json

SOURCE = ROOT / "data/processed/chinese_portions_v2/photos.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
STUDY = ROOT / "runs/chinese_portion_study_v1"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
OUT = ROOT / "runs/fixed_container_reference_v1/personal_v2"
FOODS = {15: "杂粮饭", 18: "青菜", 42: "白菜"}
ROLES = ("development", "calibration", "held_out")
METHODS = ("training_median", "first_reference", "history_median", "visually_nearest")
# Source-image/meal inspection, no predicted errors used. Other reviewed images show
# a circular metal weighing pan and a near-overhead view. No physical serial IDs exist.
EXCLUDED = {"001471": "ambiguous pan appearance", "003196": "cropped pan"}


def read(path):
    return json.loads(path.read_text())


def rows_by_meal():
    roles = {k: role for role, members in read(STUDY / "menu/splits.json").items() for k in members}
    meals = read(MEALS)
    grouped = {}
    people_roles = {}
    for row in sorted(read(SOURCE), key=lambda r: r["id"]):
        key = row["id"]
        entries = row["portions"]
        if key not in roles or not meals[key] or len(entries) != 1 or entries[0]["food_id"] not in FOODS:
            continue
        person = row["patient_group"]
        role = roles[key]
        if people_roles.setdefault(person, role) != role or not meals[key].startswith(person + "-m"):
            raise ValueError("Anonymous meal or participant split mismatch")
        food = entries[0]["food_id"]
        grouped.setdefault((person, meals[key], food), {
            "id": key, "person": person, "meal": meals[key], "food_id": food, "role": role,
            "grams": entries[0]["grams"],
        })
    return list(grouped.values())


def descriptor(row):
    """Use only central food pixels; discard tray edge, scale display, and all text."""
    key = row["id"]
    path = PHOTOS / (key + ".png")
    with np.load(STUDY / "features" / (key + ".npz")) as data:
        source_sha = str(data["source_sha"])
        fingerprint = int(str(data["dhash"]), 16)
        box = data["plate"]
    if digest_file(path) != source_sha:
        raise ValueError("Input image changed " + key)
    if len(box) != 4:
        return None
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    l, t, r, b = np.asarray(box) * [image.width, image.height, image.width, image.height]
    # Some automatic boxes encompass the pan and the scale display below.
    # Use an upper-centre patch, and archive its exact pixels for visual QC.
    cx, cy = (l + r) / 2, t + (b - t) * .37
    rx, ry = (r - l) * .12, (b - t) * .12
    inner = image.crop(tuple(round(v) for v in (cx-rx, cy-ry, cx+rx, cy+ry)))
    patch = inner.resize((64, 64), Image.Resampling.BILINEAR)
    y, x = np.mgrid[-31.5:32.5, -31.5:32.5]
    radius = (x*x + y*y) / (32*32)
    hsv = np.asarray(patch.convert("HSV"))
    feature = []
    # Two rotation-invariant zones. Hellinger distance weights each zone equally.
    for mask in (radius <= .5, (.5 < radius) & (radius <= 1)):
        counts, _ = np.histogramdd(hsv[mask], bins=(12, 4, 4), range=((0, 256),)*3)
        feature.extend(np.sqrt(counts.ravel() / counts.sum()))
    patch.putalpha(Image.fromarray((radius <= 1).astype("uint8") * 255))
    return {"vector": np.array(feature), "sha256": source_sha, "dhash": fingerprint, "patch": patch}


def protocol():
    return {
        "source": "https://doi.org/10.57760/sciencedb.28012",
        "data_sha256": digest_file(SOURCE), "meal_groups_sha256": digest_file(MEALS),
        "source_split_sha256": digest_file(STUDY / "menu/splits.json"),
        "code_sha256": digest_file(Path(__file__)), "food_ids": FOODS,
        "roles": list(ROLES), "manual_exclusions": EXCLUDED,
        "population": "Single-food images of three frequent foods. Existing participant-disjoint splits, one lowest-ID capture per participant/date/meal/dish. All source train meals define same-food population medians. Every evaluation participant-dish with two or more recorded meals was inspected on a contact sheet. Keep near-overhead photographs in a visually matching circular metal weighing pan. Same model or physical container serial number unavailable; eligibility is visually supervised.",
        "pairing": "Each query can use only earlier distinct meals of that participant and dish. Repeated bytes or raw-image dHash distance <=5 cannot be a reference for the query. Each earlier eligible meal may provide its measured reference after it takes place. No target weight participates in choosing that meal's references. The first meal is a cold start.",
        "arms": "Training-dish median, first eligible weighed personal reference, median of previously weighed eligible meals, and earlier reference nearest in upper-centre pan two-zone HSV histogram Hellinger distance. Ties use earliest meal. All predictions use the identical accepted query rows. No parameters or models fitted on evaluation participants.",
        "image_quality_correction": "The first extraction retained scale digits on the lower edge of several patches and its scores were discarded. The rectangle was narrowed uniformly for all roles after visual QC. The original analysis had already read the targets, so this corrected replay is not a pristine new blind test. Exact masked inputs are archived for reinspection.",
        "reports": "All three roles are reported separately; no selection among methods. Primary comparison is visually nearest versus training median AND personal history median. Report count, MAE, equally weighted participant MAE, per-food and per-participant values; small samples do not establish household-user accuracy.",
    }


def metrics(rows):
    by_person = sorted({r["person"] for r in rows})
    def score(arm, sample):
        return mean(abs(r["grams"] - r[arm]) for r in sample)
    return {
        "queries": len(rows), "participants": len(by_person),
        "unique_meals": len({r["meal"] for r in rows}),
        "errors": {arm: {"mae_g": score(arm, rows),
                         "participant_mae_g": mean(score(arm, [r for r in rows if r["person"] == p]) for p in by_person)}
                   for arm in METHODS} if rows else {},
    }


def evaluate(rows, medians, folder):
    total = Counter()
    series = defaultdict(list)
    all_predictions = []
    patches = []
    for row in rows:
        series[row["person"], row["food_id"]].append(row)
    for _, meals in sorted(series.items()):
        total["source_meal_dishes"] += len(meals)
        if len(meals) < 2:
            total["only_one_source_meal"] += len(meals)
            continue
        history = []
        for row in sorted(meals, key=lambda r: r["meal"]):
            if row["id"] in EXCLUDED:
                total["container_view_exclusions"] += 1
                continue
            features = descriptor(row)
            if features is None:
                total["no_localized_pan"] += 1
                continue
            patches.append((row["id"], features.pop("patch")))
            eligible = [(r, f) for r, f in history if f["sha256"] != features["sha256"]
                        and (f["dhash"] ^ features["dhash"]).bit_count() > 5]
            if not eligible:
                total["near_duplicate_history_only" if history else "cold_start"] += 1
            else:
                nearest = min(eligible, key=lambda pair: np.linalg.norm(pair[1]["vector"] - features["vector"]))[0]
                refs = [r for r, _ in eligible]
                if any(r["meal"] >= row["meal"] or r["person"] != row["person"] or
                       r["food_id"] != row["food_id"] for r in refs):
                    raise ValueError("Reference query leakage")
                all_predictions.append({
                    **row, "reference_ids": [r["id"] for r in refs], "nearest_id": nearest["id"],
                    "training_median": medians[row["food_id"]], "first_reference": refs[0]["grams"],
                    "history_median": median(r["grams"] for r in refs), "visually_nearest": nearest["grams"],
                })
            history.append((row, features))
    total["comparable_queries"] = len(all_predictions)
    if sum(total[k] for k in ("only_one_source_meal", "container_view_exclusions", "no_localized_pan",
                               "cold_start", "near_duplicate_history_only", "comparable_queries")) != len(rows):
        raise ValueError("Coverage counts differ")
    # The archived mosaics show the exact masked pixels inspected by the descriptor.
    from PIL import ImageDraw
    for start in range(0, len(patches), 70):
        batch = patches[start:start + 70]
        page = Image.new("RGB", (10 * 74, ((len(batch) + 9) // 10) * 81), "white")
        draw = ImageDraw.Draw(page)
        for index, (key, patch) in enumerate(batch):
            x, y = index % 10 * 74, index // 10 * 81
            page.paste(patch, (x, y), patch); draw.text((x, y + 64), key, fill="black")
        page.save(folder / f"food_pixels_{start:03d}.jpg", quality=92)
    return {
        "coverage": dict(total), "all": metrics(all_predictions),
        "by_food": {name: metrics([r for r in all_predictions if r["food_id"] == k]) for k, name in FOODS.items()},
        "by_person": {p: metrics([r for r in all_predictions if r["person"] == p])
                      for p in sorted({r["person"] for r in all_predictions})},
        "two_or_more_previous": metrics([r for r in all_predictions if len(r["reference_ids"]) >= 2]),
    }, all_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    rows = rows_by_meal()
    training = [r for r in rows if r["role"] == "train"]
    baselines = {c: median(r["grams"] for r in training if r["food_id"] == c) for c in FOODS}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", protocol())
    write_json(args.output / "training_medians.json", {c: {"grams": g, "meal_dishes": sum(r["food_id"] == c for r in training)}
                                                       for c, g in baselines.items()})
    results = {}
    for role in ROLES:
        folder = args.output / role
        folder.mkdir()
        result, predictions = evaluate([r for r in rows if r["role"] == role], baselines, folder)
        write_json(folder / "predictions.json", predictions)
        results[role] = result
        print(role, result["all"], flush=True)
    write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()
