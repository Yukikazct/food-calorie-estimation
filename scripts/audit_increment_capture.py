"""Audit fixed-camera photo pairs before interpreting a meal-weight difference."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "runs/dpf_plate_increment_v1"
TEST = ROOT / "runs/dpf_plate_increment_test_v1"
DFOOD_CSV = ROOT / "runs/chinese_portion_study_v1/depth/development_predictions.csv"
DFOOD_MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
DFOOD_PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
GEOMETRY = {
    "size": [320, 240],
    "maximum_relative_aspect_change": .01,
    "outer_margin": .10,
    "maximum_outer_changed_fraction": .08,
    "color_difference": 27,
    "minimum_local_changed_fraction": .01,
    "maximum_local_changed_fraction": .28,
    "minimum_largest_component_fraction": .55,
    "maximum_stable_match_displacement": .02,
    "minimum_stable_matches": 8,
    "minimum_stable_grid_cells": 3,
    "sift_features": 400,
    "sift_contrast_threshold": .02,
    "sift_lowe_ratio": .75,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def nutrition_pairs():
    development = read(DEVELOPMENT / "protocol.json")["cohorts"]["val"]
    test = read(TEST / "protocol.json")["official_test_pairs"]
    test_sessions = {pair["before"]["capture_session"] for pair in test}
    rows, excluded = [], []
    for label, pairs in (("n5k_dev", development), ("n5k_official_test", test)):
        for pair in pairs:
            session = pair["before"]["capture_session"]
            if session != pair["after"]["capture_session"]:
                raise ValueError("The historical Nutrition5k pair crosses capture sessions")
            frames = [
                {"id": frame["dish_id"], "path": frame["image_path"], "sha256": frame["sha256"]}
                for frame in (pair["before"], pair["after"])
            ]
            if label == "n5k_dev" and session in test_sessions:
                excluded.append([session, *[frame["id"] for frame in frames]])
                continue
            rows.append({"cohort": label, "group": session, "frames": frames})
    return rows, excluded


def dfood_pairs():
    meals = read(DFOOD_MEALS)
    photos = defaultdict(dict)
    participants = {}
    with DFOOD_CSV.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            photo, group = row["photo"], row["anonymous_group"]
            key = (group, meals[photo])
            photos[key].setdefault(photo, []).append((row["food_id"], row["actual_grams"]))
            if participants.setdefault(meals[photo], group) != group:
                raise ValueError("One DFood meal was assigned to more than one participant")
    cohort, by_menu = [], defaultdict(list)
    cache = {}

    def frame(photo):
        if photo not in cache:
            path = DFOOD_PHOTOS / (photo + ".png")
            cache[photo] = {"id": photo, "path": str(path.relative_to(ROOT)), "sha256": digest(path)}
        return cache[photo]

    for (group, meal), photo_rows in sorted(photos.items()):
        if len(photo_rows) != 2:
            continue
        before, after = sorted(photo_rows)
        if sorted(photo_rows[before]) != sorted(photo_rows[after]):
            continue
        cohort.append({"cohort": "dfood_same_meal_unchanged", "group": group,
                       "meals": [meal, meal], "frames": [frame(before), frame(after)]})
        by_menu[(group, tuple(sorted(code for code, _ in photo_rows[before])))].append((meal, before))
    for (group, _), examples in sorted(by_menu.items()):
        # Consecutive pairs in this list are distinct meals with the same full stated menu.
        for (first_meal, first_photo), (second_meal, second_photo) in zip(examples[::2], examples[1::2]):
            cohort.append({"cohort": "dfood_distinct_meals_same_menu", "group": group,
                           "meals": [first_meal, second_meal], "frames": [frame(first_photo), frame(second_photo)]})
    return cohort


def freeze(output):
    nutrition, excluded = nutrition_pairs()
    dfood = dfood_pairs()
    rows = nutrition + dfood
    inputs = [DEVELOPMENT / "protocol.json", TEST / "protocol.json", DFOOD_CSV, DFOOD_MEALS, Path(__file__).resolve()]
    plan = {
        "description": "Image-only capture screening. Fixed thresholds are not tuned by paired mass error. Both original Nutrition5k roles are diagnostic replays, not new development or final test decisions.",
        "inputs_sha256": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "thresholds": GEOMETRY,
        "rules": [
            "Exclude Nutrition5k development captures sharing the unsuffixed acquisition session with official-test pairs.",
            "Check prior-file SHA-256 and verify that no repeated decoded image crosses the two Nutrition5k replay roles. Rare repeated endpoints within the same role only contribute to session-grouped statistics.",
            "Use SIFT matches only if stable without a learned transformation. Check outer-frame and interior change separately. Abrupt central changes need one dominant connected component.",
            "DFood same-weight two-photo and distinct-meal same-menu controls are not valid one-addition references regardless of apparent framing. Source file order is not a verified view label.",
            "A smallest change below the threshold is an abstention. Passing verifies only the image-condition screen and cannot certify one added dish, physical identity, an absolute size, or accurate weight.",
            "Compare coverage and DPF errors only after saving the image-only predictions. Also score the all-pairs policy that falls back to the existing one-photo estimate with a previously weighed total when a pair is rejected.",
        ],
        "opencv": cv2.__version__,
        "excluded_shared_nutrition5k_session_pairs": excluded,
        "pairs": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", plan)


def checked_plan(output):
    plan = read(output / "protocol.json")
    if any(digest(ROOT / path) != expected for path, expected in plan["inputs_sha256"].items()):
        raise ValueError("A frozen manifest or this implementation changed")
    return plan


def image_features(frame, sift, settings):
    path = ROOT / frame["path"]
    if digest(path) != frame["sha256"]:
        raise ValueError(f"Source photo changed: {frame['id']}")
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        digest_rgb = hashlib.sha256(str(image.size).encode("ascii") + image.tobytes()).hexdigest()
        aspect = image.width / image.height
        rgb = np.array(image.resize(tuple(settings["size"]), Image.Resampling.BILINEAR))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points, descriptors = sift.detectAndCompute(gray, None)
    xy = np.array([point.pt for point in points], dtype=np.float32).reshape(-1, 2)
    return {"aspect": aspect, "digest_rgb": digest_rgb, "rgb": rgb,
            "xy": xy / settings["size"], "descriptors": descriptors}


def stable_matches(before, after, settings, matcher):
    if before["descriptors"] is None or after["descriptors"] is None:
        return 0, 0
    forward = matcher.knnMatch(before["descriptors"], after["descriptors"], k=2)
    reverse = matcher.knnMatch(after["descriptors"], before["descriptors"], k=2)
    ratio = settings["sift_lowe_ratio"]
    backwards = {row[0].queryIdx: row[0].trainIdx for row in reverse
                 if len(row) == 2 and row[0].distance < ratio * row[1].distance}
    cells, count = set(), 0
    for row in forward:
        if len(row) != 2 or row[0].distance >= ratio * row[1].distance:
            continue
        src, dst = row[0].queryIdx, row[0].trainIdx
        if backwards.get(dst) != src:
            continue
        location = before["xy"][src]
        if ((location < .15) | (location > .85)).any():
            continue
        if np.linalg.norm(location - after["xy"][dst]) > settings["maximum_stable_match_displacement"]:
            continue
        cells.add(tuple((location * [4, 3]).astype(int)))
        count += 1
    return count, len(cells)


def image_screen(before, after, settings, matcher, outer):
    color = cv2.GaussianBlur(after["rgb"], (5, 5), 0).astype(np.int16) - cv2.GaussianBlur(
        before["rgb"], (5, 5), 0).astype(np.int16)
    offset = np.median(color[outer], axis=0)
    changed = np.max(abs(color - offset), axis=2) > settings["color_difference"]
    inner = np.uint8(changed & ~outer)
    inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    inner = cv2.morphologyEx(inner, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    count = int(inner.sum())
    _, _, components, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
    stable, grid = stable_matches(before, after, settings, matcher)
    values = {
        "aspect_change": abs(after["aspect"] / before["aspect"] - 1),
        "outer_changed_fraction": float(changed[outer].mean()),
        "local_changed_fraction": count / int((~outer).sum()),
        "largest_component_fraction": int(components[1:, cv2.CC_STAT_AREA].max()) / count if count else 0,
        "stable_matches": stable,
        "stable_grid_cells": grid,
        "same_decoded_rgb": before["digest_rgb"] == after["digest_rgb"],
    }
    failed = []
    if values["same_decoded_rgb"]:
        failed.append("same_pixels")
    if values["aspect_change"] > settings["maximum_relative_aspect_change"]:
        failed.append("aspect_changed")
    if values["outer_changed_fraction"] > settings["maximum_outer_changed_fraction"]:
        failed.append("outer_frame_changed")
    if stable < settings["minimum_stable_matches"] or grid < settings["minimum_stable_grid_cells"]:
        failed.append("too_few_unchanged_points")
    if not settings["minimum_local_changed_fraction"] <= values["local_changed_fraction"] <= settings["maximum_local_changed_fraction"]:
        failed.append("too_little_or_too_much_change")
    if values["largest_component_fraction"] < settings["minimum_largest_component_fraction"]:
        failed.append("change_is_distributed")
    return {"passed": not failed, "failed": failed, **values}


def screen(output):
    plan = checked_plan(output)
    settings = plan["thresholds"]
    width, height = settings["size"]
    x_margin, y_margin = (round(side * settings["outer_margin"]) for side in (width, height))
    outer = np.ones((height, width), dtype=bool)
    outer[y_margin:-y_margin, x_margin:-x_margin] = False
    sift = cv2.SIFT_create(nfeatures=settings["sift_features"], contrastThreshold=settings["sift_contrast_threshold"])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cache, nutrition_roles = {}, {}
    results = []
    for pair in plan["pairs"]:
        frames = [frame["path"] for frame in pair["frames"]]
        for frame in pair["frames"]:
            path = frame["path"]
            if path not in cache:
                cache[path] = image_features(frame, sift, settings)
            if pair["cohort"].startswith("n5k"):
                hash_rgb = cache[path]["digest_rgb"]
                if nutrition_roles.setdefault(hash_rgb, pair["cohort"]) != pair["cohort"]:
                    raise ValueError("One decoded Nutrition5k photo crosses the replay roles")
        results.append({**pair, **image_screen(*(cache[path] for path in frames), settings, matcher, outer)})
    write(output / "image_checks.json", {"protocol_sha256": digest(output / "protocol.json"), "rows": results})


def summarize_errors(rows):
    by_group = defaultdict(list)
    for group, error in rows:
        by_group[group].append(error)
    return {"pairs": len(rows), "groups": len(by_group),
            "mae_g": mean(error for _, error in rows) if rows else None,
            "group_equal_mae_g": mean(map(mean, by_group.values())) if by_group else None}


def score(output):
    plan = checked_plan(output)
    image_rows = read(output / "image_checks.json")
    if image_rows["protocol_sha256"] != digest(output / "protocol.json") or len(image_rows["rows"]) != len(plan["pairs"]):
        raise ValueError("Image-only audit does not match the frozen protocol")
    for observed, frozen in zip(image_rows["rows"], plan["pairs"], strict=True):
        if any(observed.get(key) != value for key, value in frozen.items()):
            raise ValueError("An image-only result is assigned to a different pair")
    predictions = {
        cohort: {(row["before"], row["after"]): row for row in read(directory / "predictions.json")}
        for cohort, directory in (("n5k_dev", DEVELOPMENT), ("n5k_official_test", TEST))
    }
    summaries = {}
    for cohort in sorted({row["cohort"] for row in plan["pairs"]}):
        items = [row for row in image_rows["rows"] if row["cohort"] == cohort]
        passing = [row for row in items if row["passed"]]
        stats = {"pairs": len(items), "groups": len({row["group"] for row in items}),
                 "passed": len(passing), "groups_with_a_pass": len({row["group"] for row in passing}),
                 "pass_fraction": len(passing) / len(items),
                 "failures": {reason: sum(reason in row["failed"] for row in items)
                              for reason in sorted({reason for row in items for reason in row["failed"]})}}
        if cohort in predictions:
            bucket = predictions[cohort]
            scores = defaultdict(list)
            for row in items:
                result = bucket[tuple(frame["id"] for frame in row["frames"])]
                single = abs(result["single_rgb_with_before_scale"] - result["grams"])
                paired = abs(result["paired_rgb"] - result["grams"])
                group = row["group"]
                scores["no_filter_single"].append((group, single))
                scores["no_filter_paired"].append((group, paired))
                scores["paired_when_passed_else_single"].append((group, paired if row["passed"] else single))
                if row["passed"]:
                    scores["passed_single"].append((group, single))
                    scores["passed_paired"].append((group, paired))
            stats["saved_prediction_error"] = {name: summarize_errors(rows) for name, rows in scores.items()}
        summaries[cohort] = stats
    evidence = {"protocol_sha256": digest(output / "protocol.json"),
                "image_checks_sha256": digest(output / "image_checks.json"),
                "predictions_sha256": {directory.name: digest(directory / "predictions.json") for directory in (DEVELOPMENT, TEST)},
                "cohorts": summaries}
    write(output / "summary.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "screen", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"plan": freeze, "screen": screen, "score": score}[args.stage](args.output)


if __name__ == "__main__":
    main()
