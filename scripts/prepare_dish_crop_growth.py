"""Add targeted real train trays and freeze a disjoint, previously unused replay set."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from prepare_dishseg_overlap import fresh_validation
from prepare_dishseg_pilot import (ANNOTATIONS_SHA, ARCHIVE_BYTES, RANGE_BYTES, ROOT, SOURCE, SOURCE_GROUP,
                                   annotations_for_image, difference_hash, digest_file, dish_image,
                                   read_tar_range, write_json)
from train_dishseg_pilot import validate_data


TRAIN_OFFSETS = (536870912, 1073741824, 2684354560, 3221225472, 4831838208, 5368709120, 6979321856, 7516192768)
REPLAY_OFFSETS = (805306368, 2952790016, 5637144576, 7247757312)
TARGETS = ("Staple-Rice", "Vegetarian-Tofu")
HARD_OTHER = frozenset(("Fruit-Banana", "Staple-Cake", "Staple-Flatbread", "Vegetarian-ShiitakeMushroom",
                        "Vegetarian-Peanut", "MeatOnly-PorkLiver"))
QUOTAS = {TARGETS[0]: 30, TARGETS[1]: 30, "hard_other": 24}


def selection_reason(objects, group, enrolled):
    names = {item["source_label"] for item in objects}
    eligible = [label for label in TARGETS if label in names]
    if names & HARD_OTHER:
        eligible.append("hard_other")
    return min((label for label in eligible if enrolled[group, label] < QUOTAS[label]),
               key=lambda label: enrolled[group, label] / QUOTAS[label], default=None)


def targeted_rows(output, known, meta, annotations, names, pilot):
    groups = set(pilot["train_groups"])
    ids = {label: index for index, label in enumerate(pilot["labels"])}
    known_ids = {entry["source_name"] for entry in known}
    fingerprints = {entry["source_sha256"] for entry in known}
    hashes = [int(entry["dhash"], 16) for entry in known]
    wanted = {}
    for row in meta.values():
        source = row["file_name"]
        prefix = SOURCE_GROUP.match(source)
        if source not in known_ids and prefix and prefix[1] in groups:
            wanted[source] = row
    enrolled, rows, ranges = Counter(), [], []
    (output / "train").mkdir()
    for start in TRAIN_OFFSETS:
        archive = SOURCE / f"range_{start}.tar"
        header = archive.with_suffix(".headers.part").read_text().casefold()
        if archive.stat().st_size != RANGE_BYTES or f"bytes {start}-{start+RANGE_BYTES-1}/{ARCHIVE_BYTES}" not in header:
            raise ValueError(f"Source range differs: {start}")
        ranges.append({"offset": start, "size": RANGE_BYTES, "sha256": digest_file(archive)})
        for source, content in read_tar_range(archive, wanted):
            entry = wanted.pop(source)
            group = SOURCE_GROUP.match(source)[1]
            size = (entry["width"], entry["height"])
            objects = annotations_for_image(annotations[entry["id"]], names, size)
            if len({item["source_label"] for item in objects}) < 2:
                continue
            reason = selection_reason(objects, group, enrolled)
            if reason is None:
                continue
            fingerprint = sha256(content).hexdigest()
            if fingerprint in fingerprints:
                continue
            image = dish_image(content, size)
            if image is None:
                continue
            dhash = difference_hash(image)
            if any((dhash ^ prior).bit_count() <= 5 for prior in hashes):
                continue
            image.thumbnail((640, 640))
            photo_id = f"growth_{entry['id']:05d}"
            path = f"train/{photo_id}.jpg"
            image.save(output / path, quality=95)
            for item in objects:
                item["class_id"] = ids.get(item["source_label"], ids["other_dish"])
            rows.append({"id": photo_id, "source_name": source, "group": group, "path": path,
                         "sha256": digest_file(output / path), "source_sha256": fingerprint, "dhash": f"{dhash:016x}",
                         "objects": objects, "reason": reason})
            fingerprints.add(fingerprint)
            hashes.append(dhash)
            enrolled[group, reason] += 1
    return rows, ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dish_crop_growth_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    pilot, prior = validate_data()
    previous = {}
    for name, field in (("dishseg_overlap_v1", "validation_sha256"), ("dish_crop_audit_v1", "manifest_sha256")):
        folder = ROOT / "data/processed" / name
        protocol = json.loads((folder / "protocol.json").read_text())
        manifest = folder / "validation.json"
        previous[name] = digest_file(manifest)
        if protocol["base_manifest_sha256"] != pilot["manifest_sha256"] or previous[name] != protocol[field]:
            raise ValueError(f"Prior development data changed: {name}")
        prior.extend(json.loads(manifest.read_text()))
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source annotations changed")
    source = json.loads(annotation_path.read_text())
    meta = {row["id"]: row for row in source["images"]}
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if {row["file_name"] for row in meta.values()} != official_train or official_train & official_test:
        raise ValueError("Official splits changed")
    annotations = defaultdict(list)
    for item in source["annotations"]:
        annotations[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in source["categories"]}
    output.mkdir()
    additional, train_ranges = targeted_rows(output, prior, meta, annotations, names, pilot)
    replay, replay_ranges = fresh_validation(output, prior + additional, meta, annotations, names,
                                             pilot["labels"], REPLAY_OFFSETS)
    if not additional or not replay or {row["group"] for row in additional} & {row["group"] for row in replay}:
        raise ValueError("Empty or overlapping training/replay source groups")
    write_json(output / "additional.json", additional)
    write_json(output / "replay.json", replay)
    write_json(output / "protocol.json", {"base_manifest_sha256": pilot["manifest_sha256"], "prior_manifests": previous,
               "annotations_sha256": ANNOTATIONS_SHA, "labels": pilot["labels"], "train_source_ranges": train_ranges,
               "replay_source_ranges": replay_ranges, "sha256": {name: digest_file(output / name) for name in
               ("additional.json", "replay.json")}, "targets": TARGETS, "hard_other": sorted(HARD_OTHER), "quotas": QUOTAS,
               "photos_added": len(additional), "replay_photos": len(replay),
               "reason_counts": Counter(row["reason"] for row in additional),
               "added_objects": Counter(item["source_label"] for row in additional for item in row["objects"]),
               "split": "official train only, held-out filename prefixes, exact and dHash<=5 similarity exclusions"})
    print(f"New train photos: {len(additional)}; new replay photos: {len(replay)}", flush=True)


if __name__ == "__main__":
    main()
