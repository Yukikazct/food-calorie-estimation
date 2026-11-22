"""Independently recheck saved Nutrition5k image, mass and split evidence.

This verifier does not import the preparation implementation, fit a model, or
calculate model performance. It re-reads upstream mass metadata and split IDs.
"""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def expected_validation_ids(rows, *, seed, fraction):
    """Reproduce the frozen group split independently of preparation code.

    Graph components connect training IDs with identical bytes or capture
    groups. Component representatives are independently reconstructed with
    the same sorted-row root convention recorded by preparation.
    """
    train = sorted((row for row in rows if row["official_split"] == "train"),
                   key=lambda row: row["source_name"])
    parents = {row["dish_id"]: row["dish_id"] for row in train}

    def root(identifier):
        while parents[identifier] != identifier:
            identifier = parents[identifier]
        return identifier

    buckets = ({}, {})
    for row in train:
        identifier = row["dish_id"]
        for index, key in enumerate((row["sha256"], row["group_id"])):
            if key in buckets[index]:
                parents[root(buckets[index][key])] = root(identifier)
            else:
                buckets[index][key] = identifier
    members = defaultdict(set)
    for row in train:
        members[root(row["dish_id"])].add(row["dish_id"])
    labels = sorted(members)
    random.Random(seed).shuffle(labels)
    selected = set()
    for label in labels[:-1]:
        if len(selected) < len(train) * fraction:
            selected.update(members[label])
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/processed/nutrition5k_mass_v1")
    parser.add_argument("--raw", default="data/raw/nutrition5k")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    dataset, raw = Path(args.dataset).resolve(), Path(args.raw).resolve()
    manifest, protocol_path = dataset / "manifest.csv", dataset / "protocol.json"
    manifest_sha = sha256(manifest)
    protocol_sha = sha256(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    if protocol["manifest_sha256"] != manifest_sha:
        raise ValueError("Frozen dataset manifest changed")
    for relative, expected in protocol["source_hashes"].items():
        if sha256(raw / relative) != expected:
            raise ValueError("Frozen upstream metadata/splits/license changed: " + relative)
    inventory_path = raw / "source_inventory.json"
    if sha256(inventory_path) != protocol["source_inventory_sha256"]:
        raise ValueError("Frozen upstream object inventory changed")
    inventory = json.loads(inventory_path.read_text())
    source_objects = {obj["name"]: obj for obj in inventory["objects"]}
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    official = {split: set((raw / f"dish_ids/splits/depth_{split}_ids.txt").read_text().split())
                for split in ("train", "test")}
    if official["train"] & official["test"]:
        raise ValueError("Official train/test IDs overlap")
    source_masses = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with (raw / "metadata" / name).open(newline="") as stream:
            for row in csv.reader(stream):
                if row[0] in source_masses and source_masses[row[0]] != float(row[2]):
                    raise ValueError("Conflicting upstream weight labels")
                source_masses[row[0]] = float(row[2])
    expected_ids = {identifier for split in official.values() for identifier in split
                    if 0 < source_masses.get(identifier, 0) <= 5000
                    and f"nutrition5k_dataset/imagery/realsense_overhead/{identifier}/rgb.png" in source_objects}
    excluded_copies = {item["dish_id"] for item in protocol["exclusions"]
                       if item["reason"] == "exact_image_copy_of_official_test"}
    identifiers = [row["dish_id"] for row in rows]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != expected_ids - excluded_copies:
        raise ValueError("Prepared sample selection disagrees with upstream availability and exclusions")
    by_hash, by_group = defaultdict(set), defaultdict(set)
    masses_by_hash = defaultdict(set)
    dimensions = Counter()
    for row in rows:
        identifier, split = row["dish_id"], row["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("Unexpected derived split")
        expected_official = "test" if identifier in official["test"] else "train"
        if row["official_split"] != expected_official or (split == "test") != (expected_official == "test"):
            raise ValueError("Official test was reassigned or official train entered test")
        mass = float(row["total_mass_grams"])
        if source_masses[identifier] != mass:
            raise ValueError("Model target differs from measured upstream total mass")
        path = (ROOT / row["image_path"]).resolve()
        if not path.is_relative_to(raw / "imagery/realsense_overhead"):
            raise ValueError("Unexpected prepared image location")
        if sha256(path) != row["sha256"]:
            raise ValueError("Prepared image bytes changed")
        name = f"nutrition5k_dataset/imagery/realsense_overhead/{identifier}/rgb.png"
        obj = source_objects[name]
        if row["source_generation"] != obj["generation"]:
            raise ValueError("Prepared source generation differs from frozen upstream inventory")
        upstream_md5 = base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()
        if path.stat().st_size != int(obj["size"]) or upstream_md5 != obj["md5Hash"]:
            raise ValueError("Prepared image differs from upstream object bytes")
        with Image.open(path) as image:
            size = image.size
            image.verify()
        if size != (int(row["width"]), int(row["height"])):
            raise ValueError("Prepared image dimensions differ from actual PNG")
        dimensions[f"{size[0]}x{size[1]}"] += 1
        row["source_name"] = name
        by_hash[row["sha256"]].add(split)
        by_group[row["group_id"]].add(split)
        masses_by_hash[row["sha256"]].add(mass)
    if any(len(splits) > 1 for splits in by_hash.values()):
        raise ValueError("Identical image bytes cross derived splits")
    if any(len(splits) > 1 for splits in by_group.values()):
        raise ValueError("Training capture group crosses train/validation")
    if any(len(masses) > 1 for masses in masses_by_hash.values()):
        raise ValueError("Identical images have conflicting measured mass targets")
    expected_val = expected_validation_ids(rows, seed=protocol["seed"],
                                           fraction=protocol["validation_fraction_requested"])
    if expected_val != {row["dish_id"] for row in rows if row["split"] == "val"}:
        raise ValueError("Derived validation differs from the frozen random grouped split")
    # Independently reproduce conservative adjacent-timestamp session grouping.
    group_by_id, previous, group_start = {}, None, None
    for identifier in sorted(official["train"] | official["test"], key=lambda value: int(value[5:])):
        timestamp = int(identifier[5:])
        if previous is None or timestamp - previous > protocol["capture_session_max_gap_seconds"]:
            group_start = identifier
        group_by_id[identifier] = "capture_session_" + group_start
        previous = timestamp
    for row in rows:
        if (row["capture_session"] != group_by_id[row["dish_id"]]
                or row["group_id"] != row["official_split"] + "_" + row["capture_session"]):
            raise ValueError("Capture-session grouping disagrees with timestamp protocol")
    if sha256(manifest) != manifest_sha or sha256(protocol_path) != protocol_sha:
        raise ValueError("Dataset changed during independent verification")
    result = {"passed": True, "scope": "Source, target, image and split verification, not model accuracy",
              "target_scope": "whole_dish", "measured_mass_column": "total_mass_grams",
              "images_rehashed": len(rows), "split_counts": dict(Counter(row["split"] for row in rows)),
              "images_checked_against_upstream_md5": len(rows),
              "decoded_png_dimensions": dict(dimensions),
              "validation_assignment_independently_reproduced": True,
              "capture_group_counts": {split: len({row["group_id"] for row in rows if row["split"] == split})
                                       for split in ("train", "val", "test")},
              "exact_image_duplicate_groups": sum(1 for sha in by_hash if sum(row["sha256"] == sha for row in rows) > 1),
              "official_ids_unavailable_or_invalid": sorted(set.union(*official.values()) - expected_ids),
              "source_repository": inventory["source_repository"], "license": inventory["license"],
              "manifest_sha256": manifest_sha, "protocol_sha256": protocol_sha,
              "verifier_sha256": sha256(Path(__file__))}
    destination = Path(args.output) if args.output else dataset / "verification.json"
    if destination.exists():
        raise ValueError("Verification output exists; preserve it and choose another --output")
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
