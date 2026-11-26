"""Pair FLIC served RGB with source masks and separately weighed course labels."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/flic_v1"
DEFAULT_PLAN = ROOT / "data/processed/flic_v1_fixed_rgb_v1/source_plan.json"
COURSES = {
    "first": ("First_full", (50, 183, 250)),
    "second": ("Second_gull", (184, 61, 245)),
    "side": ("Side_full", (170, 240, 209)),
    "bread": ("Bread_full", (250, 250, 55)),
}
MIXED_PLATE_START = "2024-07-22"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_source_tables(plan):
    if "Attribution 4.0 International" not in (RAW / "LICENSE.txt").read_text():
        raise ValueError("Unexpected dataset license")
    for name, expected in plan["source_tables_sha256"].items():
        if digest(RAW / name) != expected:
            raise ValueError(f"The release table changed: {name}")
    with (RAW / "FLIC_grams.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    weighed = {row["Filename_full"]: row for row in rows}
    if len(weighed) != len(rows):
        raise ValueError("Repeated image rows in the source gram table")
    with (RAW / "FLIC_menu.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        if next(rows) != ["Date", "Weekday", "First_ita", "Second_eng", "First_ita", "Second_ita"]:
            raise ValueError("Unexpected fixed-position first-course and second-course columns")
        menu = {datetime.strptime(date, "%d-%m-%Y").date().isoformat(): {"first": first, "second": second,
                                                                       "side": "vegetable side dish"}
                for date, _, first, second, _, _ in rows}
    if set(menu) != {row["Date"] for row in weighed.values()}:
        raise ValueError("Menu dates do not cover the measured dates")
    return weighed, menu


def read_mask(path):
    with Image.open(path) as mask:
        if mask.size != (640, 480) or mask.format != "PNG" or mask.mode != "RGB":
            raise ValueError(f"Unexpected FLIC mask encoding: {path.name}")
        return np.asarray(mask).copy()


def reference_items(mask, row, dish_names):
    included, excluded = [], []
    for course, (prefix, color) in COURSES.items():
        pixel_rows, pixel_cols = np.nonzero(np.all(mask == color, axis=-1))
        measured_grams = int(row[prefix + "_grams"])
        published_pixels = int(row[prefix + "_pixels"])
        if published_pixels != len(pixel_rows):
            excluded.append({"course": course, "reason": "source CSV and RGB mask pixel counts disagree",
                             "source_pixels": published_pixels, "mask_pixels": len(pixel_rows)})
            continue
        if course == "bread":
            if measured_grams or len(pixel_rows):
                excluded.append({"course": course, "reason": "source sets served bread to a nominal 50 g"})
            continue
        if course in {"second", "side"} and row["Date"] >= MIXED_PLATE_START:
            if measured_grams or len(pixel_rows):
                excluded.append({"course": course, "reason": "the final week can contain second and side weighed together"})
            continue
        if measured_grams <= 0 or not len(pixel_rows):
            if measured_grams or len(pixel_rows):
                excluded.append({"course": course, "reason": "positive weighed mass and visible region are both required"})
            continue
        included.append({"course": course, "name": dish_names[course], "weight_g": measured_grams,
                         "mask_rgb": color, "mask_pixels": len(pixel_rows), "bbox_xyxy": [int(pixel_cols.min()),
                             int(pixel_rows.min()), int(pixel_cols.max() + 1), int(pixel_rows.max() + 1)]})
    return included, excluded


def audit_assets(plan):
    weighed, menu = read_source_tables(plan)
    photos, labels = {}, {}
    for source in plan["photos"]:
        filename = source["full_filename"]
        row = weighed[filename]
        day = row["Date"]
        code = row["QR_code"]
        if (source["capture_day"], source["meal_code"], source["left_filename"]) != (day, code, row["Filename_left"]):
            raise ValueError(f"Plan and source pair don't match: {filename}")
        if filename != f"{day}_{code}_pre.png" or row["Filename_left"] != f"{day}_{code}_post.png" or filename in photos:
            raise ValueError(f"Inconsistent photo-pair name: {filename}")
        image_path = RAW / "full_images" / filename
        mask_path = RAW / "full_masks" / filename
        with Image.open(image_path) as image:
            if image.size != (640, 480) or image.format != "PNG" or image.mode != "RGB":
                raise ValueError(f"Unexpected FLIC RGB encoding: {filename}")
            image.verify()
        image_hash = digest(image_path)
        photos[filename] = {"image_path": str(image_path.relative_to(ROOT)), "image_sha256": image_hash,
                            "capture_day": day, "meal_group": f"{day}_{code}", "width": 640, "height": 480}
        items, exclusions = reference_items(read_mask(mask_path), row, menu[day])
        labels[filename] = {"image_sha256": image_hash, "mask_path": str(mask_path.relative_to(ROOT)),
                            "mask_sha256": digest(mask_path), "items": items, "excluded_courses": exclusions}
    if len({row["image_sha256"] for row in photos.values()}) != len(photos):
        raise ValueError("Duplicate RGB image. Group it before opening the benchmark.")
    return photos, labels


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, help="Defaults to the plan directory")
    args = parser.parse_args()
    output = args.output or args.plan.parent
    if not output.resolve().is_relative_to(ROOT / "data/processed") or (output / "audit.json").exists():
        parser.error("Choose an unaudited output directory under data/processed")
    plan = json.loads(args.plan.read_text())
    photos, labels = audit_assets(plan)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "photos.json", photos)
    write(output / "answer_key.json", labels)
    weights_by_food = defaultdict(list)
    for filename, label in labels.items():
        for item in label["items"]:
            weights_by_food[item["name"]].append((photos[filename]["capture_day"], item["weight_g"]))
    report = {"source": plan["source"], "source_license": plan["source_license"], "planned_images": len(plan["photos"]),
              "source_plan_sha256": digest(args.plan), "photos_verified": len(photos),
              "photos_with_scoreable_course": sum(bool(label["items"]) for label in labels.values()),
              "photos_by_capture_day": Counter(photo["capture_day"] for photo in photos.values()),
              "scoreable_courses": Counter(item["course"] for label in labels.values() for item in label["items"]),
              "coarse_side_name": "vegetable side dish", "exclusions": Counter(item["reason"] for label in labels.values() for item in label["excluded_courses"]),
              "rice_named_examples": {name: {"portions": len(rows), "days": sorted({day for day, _ in rows}),
                                               "min_g": min(mass for _, mass in rows), "max_g": max(mass for _, mass in rows)}
                                      for name, rows in weights_by_food.items() if name.casefold().startswith("rice")},
              "output_sha256": {name: digest(output / name) for name in ("photos.json", "answer_key.json")},
              "scope": "Fixed overhead Italian canteen RGB. Original published mask counts were verified against the full course tables. Do not give menu/date, QR code, weights, or source regions to an RGB-only predictor. Use capture day for grouped study splits; no stable participant ID is published."}
    write(output / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
