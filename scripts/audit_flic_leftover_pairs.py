"""Bind frozen served and leftover FLIC photos to the same measured course."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from audit_flic_portions import COURSES, DEFAULT_PLAN, RAW, ROOT, audit_assets, digest, read_mask, read_source_tables, write


DATE_PROTOCOL = ROOT / "runs/flic_portion_depth_v3/protocol.json"
AFTER_PREFIX = {course: course.capitalize() + "_left" for course in ("first", "second", "side")}


def read_date_split(path, plan):
    protocol = json.loads(path.read_text())
    all_days = {row["capture_day"] for row in plan["photos"]}
    date_order = sorted(all_days, key=lambda day: sha256((protocol["seed"] + day).encode()).hexdigest())
    final_size = max(4, round(len(date_order) * .23))
    if date_order[:final_size] != protocol["final_days"] or date_order[final_size:] != protocol["fit_days"]:
        raise ValueError("The measured pairs must reuse the parent study's frozen date groups")
    return {day: ("final" if day in protocol["final_days"] else "development") for day in date_order}


def after_asset(filename):
    photo_path = RAW / "left_images" / filename
    mask_path = RAW / "left_masks" / filename
    with Image.open(photo_path) as photo:
        if photo.size != (640, 480) or photo.format != "PNG" or photo.mode != "RGB":
            raise ValueError(f"Unexpected post-meal RGB encoding: {filename}")
        photo.verify()
    return {"image_path": str(photo_path.relative_to(ROOT)), "image_sha256": digest(photo_path),
            "mask_path": str(mask_path.relative_to(ROOT)), "mask_sha256": digest(mask_path),
            "width": 640, "height": 480}, read_mask(mask_path)


def assemble_course(item, mask, row):
    course = item["course"]
    prefix = AFTER_PREFIX[course]
    color = COURSES[course][1]
    ys, xs = np.nonzero(np.all(mask == color, axis=-1))
    pixels = len(ys)
    csv_pixels = int(row[prefix + "_pixels"])
    before_g = item["weight_g"]
    after_g = int(row[prefix + "_grams"])
    observation = {"course": course, "name": item["name"], "mask_rgb": color,
                   "before_weight_g": before_g, "after_weight_g": after_g,
                   "before_pixels": item["mask_pixels"], "after_pixels": pixels,
                   "before_bbox_xyxy": item["bbox_xyxy"],
                   "after_bbox_xyxy": ([int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)] if pixels else None)}
    if pixels != csv_pixels:
        return None, observation | {"reason": "leftover CSV and mask pixel counts disagree", "source_after_pixels": csv_pixels}
    if after_g < 0 or after_g > before_g:
        return None, observation | {"reason": "leftover weight is outside zero to served weight"}
    if pixels and after_g:
        visibility = "visible_positive_mass"
    elif pixels:
        visibility = "visible_zero_mass"
    elif after_g:
        visibility = "not_visible_positive_mass"
    else:
        visibility = "no_pixels_no_mass"
    return observation | {"visibility_state": visibility, "consumed_weight_g": before_g - after_g}, None


def prepare(plan, date_split):
    served_photos, served_labels = audit_assets(plan)
    weighed, _ = read_source_tables(plan)
    photos, labels = {}, {}
    seen_photos = set()
    for source in plan["photos"]:
        before_filename, after_filename = source["full_filename"], source["left_filename"]
        day = source["capture_day"]
        pre_photo = served_photos[before_filename]
        pre_truth = served_labels[before_filename]
        before = {key: pre_photo[key] for key in ("image_path", "image_sha256", "width", "height")}
        before.update({key: pre_truth[key] for key in ("mask_path", "mask_sha256")})
        after, mask = after_asset(after_filename)
        photo_hashes = {before["image_sha256"], after["image_sha256"]}
        if len(photo_hashes) != 2 or photo_hashes & seen_photos:
            raise ValueError(f"Repeated released RGB source in {before_filename}")
        seen_photos.update(photo_hashes)
        photos[before_filename] = {"capture_day": day, "meal_group": pre_photo["meal_group"],
                                   "date_split": date_split[day], "before": before, "after": after}
        items = []
        excluded = [{"phase": "served"} | entry for entry in pre_truth["excluded_courses"]]
        for reference in pre_truth["items"]:
            item, issue = assemble_course(reference, mask, weighed[before_filename])
            if issue:
                excluded.append({"phase": "leftover"} | issue)
            else:
                items.append(item)
        labels[before_filename] = {"before_sha256": before["image_sha256"], "after_sha256": after["image_sha256"],
                                   "items": items, "excluded_courses": excluded}
    return photos, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--date-protocol", type=Path, default=DATE_PROTOCOL)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/flic_v1_leftover_pairs_v1")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Choose a new output directory under data/processed")
    plan = json.loads(args.plan.read_text())
    date_split = read_date_split(args.date_protocol, plan)
    photos, labels = prepare(plan, date_split)
    args.output.mkdir(parents=True)
    write(args.output / "photos.json", photos)
    write(args.output / "answer_key.json", labels)
    audit = {"source": plan["source"], "license": plan["source_license"], "source_plan_sha256": digest(args.plan),
             "date_protocol_sha256": digest(args.date_protocol), "date_split": date_split,
             "meal_pairs": len(photos), "photo_pairs_per_split": Counter(row["date_split"] for row in photos.values()),
             "scoreable_courses_per_split": Counter(photos[key]["date_split"] for key, label in labels.items() for _ in label["items"]),
             "scoreable_courses_by_course": Counter(item["course"] for label in labels.values() for item in label["items"]),
             "visibility_counts": Counter(item["visibility_state"] for label in labels.values() for item in label["items"]),
             "exclusions": Counter(item["reason"] for label in labels.values() for item in label["excluded_courses"]),
             "output_sha256": {name: digest(args.output / name) for name in ("photos.json", "answer_key.json")},
             "scope": "Follows the locked served tray sampling and date split. Measured positive mass without a visible mask and a visible mask with zero measured mass remain scoreable as labeled visibility cases. Missing or mismatched source mask counts and impossible weight changes are reported by course."}
    write(args.output / "audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
