"""Pair train-only dish pastes with and without occlusion; freeze fresh real validation."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from prepare_dishseg_pilot import (ANNOTATIONS_SHA, ARCHIVE_BYTES, OTHER, RANGE_BYTES, ROOT, SOURCE,
                                   annotations_for_image, difference_hash, digest_file, dish_image,
                                   read_tar_range, stable_key, write_json, yolo_box)
from train_dishseg_pilot import DATA, validate_data


OFFSETS = (536870912, 2684354560, 4831838208, 6979321856)
ARMS = ("nonoverlap", "overlap")
MAX_PAIRS = 240
SHAPE = (384, 384)


def hard_pairs(objects):
    found = []
    for (first, left), (second, right) in combinations(enumerate(objects), 2):
        if left["source_label"] == right["source_label"]:
            continue
        lbox, rbox = left["bbox"], right["bbox"]
        intersection = (max(0., min(lbox[2], rbox[2]) - max(lbox[0], rbox[0]))
                        * max(0., min(lbox[3], rbox[3]) - max(lbox[1], rbox[1])))
        areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (lbox, rbox)]
        if intersection > 0 and intersection / (sum(areas) - intersection) >= .1 and intersection / min(areas) < .9:
            found.append((first, second))
    return found


def rasterize(polygons, source_size, size):
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) >= 6 and len(polygon) % 2 == 0:
            draw.polygon([(left / source_size[0] * size[0], top / source_size[1] * size[1])
                          for left, top in zip(polygon[::2], polygon[1::2], strict=True)], fill=255)
    return mask


def positions(masks, patch, target, rng):
    height, width = masks.shape[1:]
    patch_height, patch_width = patch.shape
    if patch_width >= width or patch_height >= height:
        return None
    areas = masks.sum(axis=(1, 2))
    if not areas.all():
        return None
    py, px = np.nonzero(masks[target])
    pad_x = (width - patch_width, min(width - patch_width, max(0, int(px.max()))))
    pad_y = (height - patch_height, min(height - patch_height, max(0, int(py.max()))))
    foreground, control = None, None
    occupied = np.any(masks, axis=0)
    covered = np.count_nonzero(patch)
    for _ in range(90):
        left = rng.randint(max(0, int(px.min()) - patch_width + 1), pad_x[1])
        top = rng.randint(max(0, int(py.min()) - patch_height + 1), pad_y[1])
        fractions = ((masks[:, top:top + patch_height, left:left + patch_width] & patch).sum(axis=(1, 2)) / areas)
        if .15 <= fractions[target] <= .38 and (np.delete(fractions, target) <= .08).all():
            foreground = (left, top, float(fractions[target]))
            break
    if foreground is None:
        return None
    for _ in range(90):
        left = rng.randint(0, pad_x[0])
        top = rng.randint(0, pad_y[0])
        if np.count_nonzero(occupied[top:top + patch_height, left:left + patch_width] & patch) <= .01 * covered:
            control = (left, top, 0.)
            break
    return (control, foreground) if control is not None else None


def paste_version(image, masks, objects, donor, alpha, position, target=None):
    left, top, _ = position
    result = image.copy()
    result.paste(donor, (left, top), alpha)
    updated = [dict(item) for item in objects]
    width, height = image.size
    bounds = [left, top, left + donor.width, top + donor.height]
    if target is not None:
        for index, original in enumerate(masks):
            visible = original.copy()
            visible[top:bounds[3], left:bounds[2]] &= ~np.asarray(alpha, dtype=bool)
            if np.count_nonzero(visible) < .99 * np.count_nonzero(original):
                lval, tval, rval, bval = Image.fromarray(visible).getbbox()
                updated[index]["bbox"] = [lval / width, tval / height, rval / width, bval / height]
    return result, updated, [bounds[0] / width, bounds[1] / height, bounds[2] / width, bounds[3] / height]


def load_polygons(entries, metadata, row):
    meta = metadata[int(row["id"].split("_")[1])]
    annotations = entries[meta["id"]]
    if len(annotations) != len(row["objects"]):
        raise ValueError(f"Mask/box count disagrees for {row['id']}")
    return [rasterize(item["segmentation"], (meta["width"], meta["height"]), SHAPE) for item in annotations]


def crop_and_scale(image, alpha, area):
    bounds = alpha.getbbox()
    if bounds is None:
        return None
    patch = image.crop(bounds)
    alpha = alpha.crop(bounds)
    factor = (area / np.count_nonzero(np.asarray(alpha))) ** .5
    size = max(2, round(patch.width * factor)), max(2, round(patch.height * factor))
    return patch.resize(size, Image.Resampling.LANCZOS), alpha.resize(size, Image.Resampling.NEAREST)


def paired_views(train, entries, metadata):
    for base in sorted(train, key=lambda row: stable_key("base/" + row["id"])):
        rng = random.Random(stable_key("paste/" + base["id"]))
        source_masks = load_polygons(entries, metadata, base)
        masks = np.asarray([np.asarray(mask) > 0 for mask in source_masks])
        with Image.open(DATA / base["path"]) as photo:
            image = photo.resize(SHAPE, Image.Resampling.LANCZOS)
        for _ in range(6):
            target = rng.randrange(len(source_masks))
            target_area = np.count_nonzero(masks[target])
            if target_area < 450:
                continue
            donor = rng.choice(train)
            if donor["id"] == base["id"]:
                continue
            choices = [index for index, item in enumerate(donor["objects"])
                       if item["source_label"] != base["objects"][target]["source_label"]]
            if not choices:
                continue
            donor_index = rng.choice(choices)
            donor_mask = load_polygons(entries, metadata, donor)[donor_index]
            with Image.open(DATA / donor["path"]) as donor_photo:
                scaled = crop_and_scale(donor_photo.resize(SHAPE, Image.Resampling.LANCZOS), donor_mask, .65 * target_area)
            if scaled is None:
                continue
            patch, alpha = scaled
            locations = positions(masks, np.asarray(alpha, dtype=bool), target, rng)
            if locations is None:
                continue
            views = []
            for arm, position in zip(ARMS, locations, strict=True):
                rendered, objects, donor_box = paste_version(image, masks, base["objects"], patch, alpha, position,
                                                            target if arm == "overlap" else None)
                views.append((rendered, objects + [{**donor["objects"][donor_index], "bbox": donor_box}]))
            yield base, donor, target, donor_index, locations, views
            break


def fresh_validation(output, prior, meta, entries, names, labels, offsets=OFFSETS):
    old_names = {row["source_name"] for row in prior}
    known_hashes = {row["source_sha256"] for row in prior}
    dhashes = [int(row["dhash"], 16) for row in prior]
    wanted = {row["file_name"]: row for row in meta.values() if row["file_name"] not in old_names
              and re.match(r"^(?:jsy|yfd)_", row["file_name"])}
    rows, chunks = [], []
    (output / "validation").mkdir()
    for start in offsets:
        archive = SOURCE / f"range_{start}.tar"
        header = archive.with_suffix(".headers.part").read_text().lower()
        if archive.stat().st_size != RANGE_BYTES or f"bytes {start}-{start+RANGE_BYTES-1}/{ARCHIVE_BYTES}" not in header:
            raise ValueError(f"Source range differs: {start}")
        chunks.append({"offset": start, "size": RANGE_BYTES, "sha256": digest_file(archive)})
        for name, content in read_tar_range(archive, wanted):
            entry = wanted.pop(name)
            size = (entry["width"], entry["height"])
            objects = annotations_for_image(entries[entry["id"]], names, size)
            if len({item["source_label"] for item in objects}) < 2:
                continue
            image = dish_image(content, size)
            fingerprint = sha256(content).hexdigest()
            if image is None or fingerprint in known_hashes:
                continue
            dhash = difference_hash(image)
            if any((dhash ^ other).bit_count() <= 5 for other in dhashes):
                continue
            dhashes.append(dhash)
            known_hashes.add(fingerprint)
            for item in objects:
                item["class_id"] = labels.index(item["source_label"]) if item["source_label"] in labels else labels.index(OTHER)
            path = f"validation/real_{entry['id']:05d}.jpg"
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            image.save(output / path, quality=95)
            rows.append({"id": f"real_{entry['id']:05d}", "source_name": name, "group": name[:3], "path": path,
                         "sha256": digest_file(output / path), "source_sha256": fingerprint, "dhash": f"{dhash:016x}",
                         "objects": objects, "hard_pairs": hard_pairs(objects)})
    return rows, chunks


def label_file(path, objects):
    with path.open("x", encoding="utf-8") as stream:
        for item in objects:
            stream.write(f"{item['class_id']} " + " ".join(f"{value:.8f}" for value in yolo_box(item["bbox"])) + "\n")


def link_case(output, row, split):
    (output / "images" / split / f"{row['id']}.jpg").hardlink_to(DATA / row["path"])
    (output / "labels" / split / f"{row['id']}.txt").hardlink_to(DATA / "labels" / row["split"] / f"{row['id']}.txt")


def preview(samples, output):
    canvas = Image.new("RGB", (660, 240 * len(samples)), "#eee")
    draw = ImageDraw.Draw(canvas)
    for index, views in enumerate(samples):
        for column, (image, objects) in enumerate(views):
            thumbnail = ImageOps.contain(image, (310, 212))
            xval, yval = 330 * column + 5, 240 * index + 23
            canvas.paste(thumbnail, (xval, yval))
            draw.text((xval, yval - 18), ARMS[column], fill="black")
            for box_id, item in enumerate(objects):
                left, top, right, bottom = item["bbox"]
                draw.rectangle((xval + left * thumbnail.width, yval + top * thumbnail.height,
                                xval + right * thumbnail.width, yval + bottom * thumbnail.height),
                               outline="#ffcd24" if box_id == len(objects) - 1 else "#35ef88", width=2)
    canvas.save(output / "paired_preview.jpg", quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dishseg_overlap_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    protocol, prior = validate_data()
    source_path = SOURCE / "instances_train.json"
    if digest_file(source_path) != ANNOTATIONS_SHA:
        raise ValueError("Training annotations changed")
    coco = json.loads(source_path.read_text())
    meta = {item["id"]: item for item in coco["images"]}
    if {item["file_name"] for item in meta.values()} != set((SOURCE / "split_train.txt").read_text().splitlines()):
        raise ValueError("COCO contains non-training IDs")
    entries = defaultdict(list)
    for item in coco["annotations"]:
        entries[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in coco["categories"]}
    labels = protocol["labels"]
    output.mkdir()
    fresh, ranges = fresh_validation(output, prior, meta, entries, names, labels)
    train = [row for row in prior if row["split"] == "train"]
    configs = {}
    for arm in ARMS:
        folder = output / arm
        for kind in ("images", "labels"):
            for split in ("train", "val"):
                (folder / kind / split).mkdir(parents=True)
        for row in prior:
            if row["split"] == "val" and row["group"] == "yfd":
                link_case(folder, row, "val")
        write_json(folder / "data.yaml", {"path": str(folder), "train": "images/train", "val": "images/val", "names": labels})
        configs[arm] = digest_file(folder / "data.yaml")
    paired, examples = {}, []
    for base, donor, target, donor_index, locations, views in paired_views(train, entries, meta):
        row_id = base["id"]
        paired[row_id] = {"donor": donor["id"], "target_instance": target, "donor_instance": donor_index,
                          "occluded_fraction": locations[1][2], "arms": {}}
        for arm, (image, objects) in zip(ARMS, views, strict=True):
            path = output / arm / "images/train" / f"{row_id}.jpg"
            label = output / arm / "labels/train" / f"{row_id}.txt"
            image.save(path, quality=95)
            label_file(label, objects)
            paired[row_id]["arms"][arm] = {"image_sha256": digest_file(path), "label_sha256": digest_file(label), "box_count": len(objects)}
        if len(examples) < 4:
            examples.append(views)
        if len(paired) >= MAX_PAIRS:
            break
    if len(paired) < 100 or sum(bool(row["hard_pairs"]) for row in fresh) < 8:
        raise ValueError("Too few prepared pairs or real hard cases")
    for row in train:
        if row["id"] not in paired:
            for arm in ARMS:
                link_case(output / arm, row, "train")
    preview(examples, output)
    write_json(output / "pairs.json", paired)
    write_json(output / "validation.json", fresh)
    header = {"base_manifest_sha256": protocol["manifest_sha256"], "annotations_sha256": ANNOTATIONS_SHA,
              "ranges": ranges, "train_images_per_arm": len(train), "changed_pairs": len(paired),
              "real_validation_groups": dict(Counter(row["group"] for row in fresh)),
              "hard_images": sum(bool(row["hard_pairs"]) for row in fresh),
              "hard_box_total": sum(len({index for pair in row["hard_pairs"] for index in pair}) for row in fresh),
              "pairs_sha256": digest_file(output / "pairs.json"), "validation_sha256": digest_file(output / "validation.json"),
              "labels": labels, "configs": configs, "test_used": False,
              "hard_pair_rule": "different source classes, bbox IoU >= 0.10, intersection < 90% of smaller box",
              "audit_scope": "new real images from the same previously used validation prefixes, not a new capture source"}
    write_json(output / "protocol.json", header)
    print(json.dumps(header, indent=2))


if __name__ == "__main__":
    main()
