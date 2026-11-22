"""Freeze new prefix-held and previously unused numeric-name DishSeg audit photos."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from prepare_dish_crop_growth import REPLAY_OFFSETS, TRAIN_OFFSETS
from prepare_dishseg_overlap import fresh_validation
from prepare_dishseg_pilot import (ANNOTATIONS_SHA, ARCHIVE_BYTES, RANGE_BYTES, ROOT, SOURCE, RANGE_PATHS,
                                   annotations_for_image, difference_hash, digest_file, dish_image, read_tar_range,
                                   write_json)
from train_dishseg_pilot import validate_data


NEW_OFFSETS = (1610612736, 3758096384, 6174015488, 8053063680)
NUMERIC_OFFSETS = tuple(sorted(set(TRAIN_OFFSETS + REPLAY_OFFSETS + NEW_OFFSETS +
                                   tuple(int(path.stem.split('_')[-1]) for path in RANGE_PATHS))))
NUMERIC = "numeric_names"


def freeze_numeric(output, history, meta, annotations, names, labels, offsets=NUMERIC_OFFSETS):
    used_names = {row["source_name"] for row in history}
    sha = {row["source_sha256"] for row in history}
    dhashes = [int(row["dhash"], 16) for row in history]
    wanted = {row["file_name"]: row for row in meta.values()
              if re.fullmatch(r"\d{7}\.jpg", row["file_name"]) and row["file_name"] not in used_names}
    rows, ranges = [], []
    (output / NUMERIC).mkdir()
    for start in offsets:
        archive = SOURCE / f"range_{start}.tar"
        header = archive.with_suffix(".headers.part").read_text().casefold()
        if archive.stat().st_size != RANGE_BYTES or f"bytes {start}-{start+RANGE_BYTES-1}/{ARCHIVE_BYTES}" not in header:
            raise ValueError(f"Source range differs: {start}")
        ranges.append({"offset": start, "size": RANGE_BYTES, "sha256": digest_file(archive)})
        for name, content in read_tar_range(archive, wanted):
            entry = wanted.pop(name)
            size = (entry["width"], entry["height"])
            objects = annotations_for_image(annotations[entry["id"]], names, size)
            fingerprint = sha256(content).hexdigest()
            if not objects or fingerprint in sha:
                continue
            image = dish_image(content, size)
            if image is None:
                continue
            dhash = difference_hash(image)
            if any((dhash ^ previous).bit_count() <= 5 for previous in dhashes):
                continue
            for item in objects:
                item["class_id"] = labels.index(item["source_label"]) if item["source_label"] in labels else len(labels) - 1
            photo_id = f"numeric_{entry['id']:05d}"
            path = f"{NUMERIC}/{photo_id}.jpg"
            image.thumbnail((640, 640))
            image.save(output / path, quality=95)
            sha.add(fingerprint)
            dhashes.append(dhash)
            rows.append({"id": photo_id, "source_name": name, "group": NUMERIC, "path": path,
                         "sha256": digest_file(output / path), "source_sha256": fingerprint, "dhash": f"{dhash:016x}",
                         "objects": objects})
    return rows, ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dish_tofu_audit_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    pilot, history = validate_data()
    prior = {}
    for name, filename, field in (("dishseg_overlap_v1", "validation.json", "validation_sha256"),
                                  ("dish_crop_audit_v1", "validation.json", "manifest_sha256"),
                                  ("dish_crop_growth_v1", "additional.json", "sha256"),
                                  ("dish_crop_growth_v1", "replay.json", "sha256")):
        folder = ROOT / "data/processed" / name
        protocol = json.loads((folder / "protocol.json").read_text())
        manifest = folder / filename
        expected = protocol[field][filename] if field == "sha256" else protocol[field]
        if expected != digest_file(manifest) or protocol["base_manifest_sha256"] != pilot["manifest_sha256"]:
            raise ValueError(f"Prior data changed: {manifest}")
        prior[f"{name}/{filename}"] = expected
        history.extend(json.loads(manifest.read_text()))
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source training annotations changed")
    source = json.loads(annotation_path.read_text())
    meta = {entry["id"]: entry for entry in source["images"]}
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if {row["file_name"] for row in meta.values()} != official_train or official_train & official_test:
        raise ValueError("Official split mismatch")
    annotations = defaultdict(list)
    for item in source["annotations"]:
        annotations[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in source["categories"]}
    labels = pilot["labels"]
    output.mkdir()
    prefix, new_ranges = fresh_validation(output, history, meta, annotations, names, labels, NEW_OFFSETS)
    numeric, scanned = freeze_numeric(output, history + prefix, meta, annotations, names, labels)
    if not prefix or not numeric:
        raise ValueError("Audit strata unexpectedly empty")
    available = {"prefixed": prefix, "numeric": numeric}
    for key, rows in available.items():
        write_json(output / f"{key}.json", rows)
    write_json(output / "protocol.json", {"base_manifest_sha256": pilot["manifest_sha256"], "prior_manifests": prior,
               "annotation_sha256": ANNOTATIONS_SHA, "labels": labels, "prefixed_ranges": new_ranges, "numeric_ranges": scanned,
               "strata": {key: {"photos": len(rows), "sha256": digest_file(output / f"{key}.json"),
                                "targets": Counter(item["source_label"] for row in rows for item in row["objects"])}
                          for key, rows in available.items()},
               "scope": "unused official-train photos; filename strata are not verified cafeterias, dates or capture identities"})
    print(f"Prefixed {len(prefix)}, numeric {len(numeric)}", flush=True)


if __name__ == "__main__":
    main()
