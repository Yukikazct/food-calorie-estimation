"""Freeze a larger train set and a separate, untouched DishSeg localization audit."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from compare_dish_localizers import AUDIT
from prepare_dishseg_overlap import hard_pairs
from prepare_dishseg_pilot import (ANNOTATIONS_SHA, ARCHIVE_BYTES, RANGE_BYTES, ROOT, SOURCE, SOURCE_GROUP,
                                   annotations_for_image, difference_hash, digest_file, dish_image, read_tar_range,
                                   write_json)
from train_dish_localizers import DATA, GROWTH, label_text, validate_data


BLIND_BYTES = 100663296
BLIND_OFFSETS = (167772160, 704643072, 1241513984, 2046820352, 2583691264, 3657433088,
                 4462739456, 5268045824, 6073352192, 7415529472)
TRAIN_OFFSETS = tuple(index * 268435456 for index in (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 26, 27, 28, 30))
OUTPUT = ROOT / "data/processed/dish_localizer_expansion_v1"


def source_bucket(name, pilot):
    prefix = SOURCE_GROUP.match(name)
    if prefix:
        group = prefix[1].lower()
        if group in pilot["train_groups"]:
            return "train", group
        if group in pilot["val_groups"]:
            return "prefixed", group
    if re.fullmatch(r"\d{7}\.jpg", name):
        return "numeric", "numeric_names"
    structured = re.match(r"^([23]_0_\d+)[_-]", name)
    if structured:
        return "train", structured[1]
    return None, None


def verified_ranges(offsets, size):
    for offset in offsets:
        archive = SOURCE / f"range_{offset}.tar"
        header = archive.with_suffix(".headers.part").read_text().casefold()
        if archive.stat().st_size != size or f"bytes {offset}-{offset+size-1}/{ARCHIVE_BYTES}" not in header:
            raise ValueError(f"Unexpected source range: {offset}")
        yield archive, {"offset": offset, "size": size, "sha256": digest_file(archive)}


class UniquePhotos:
    def __init__(self, history):
        self.names = {row["source_name"] for row in history}
        self.exact = {row["source_sha256"] for row in history}
        self.fingerprints = {int(row["dhash"], 16) for row in history}

    def add(self, name, digest, fingerprint):
        if (name in self.names or digest in self.exact
                or any((fingerprint ^ previous).bit_count() <= 5 for previous in self.fingerprints)):
            return False
        self.names.add(name)
        self.exact.add(digest)
        self.fingerprints.add(fingerprint)
        return True


def select(output, pilot, photos, annotations, names, unique, archives, buckets):
    wanted = {row["file_name"]: row for row in photos
              if row["file_name"] not in unique.names and source_bucket(row["file_name"], pilot)[0] in buckets}
    rows = defaultdict(list)
    for archive, record in archives:
        for name, content in read_tar_range(archive, wanted):
            photo = wanted.pop(name)
            bucket, group = source_bucket(name, pilot)
            size = photo["width"], photo["height"]
            objects = annotations_for_image(annotations[photo["id"]], names, size)
            if not objects or (bucket == "prefixed" and len({item["source_label"] for item in objects}) < 2):
                continue
            image = dish_image(content, size)
            if image is None:
                continue
            digest, fingerprint = sha256(content).hexdigest(), difference_hash(image)
            if not unique.add(name, digest, fingerprint):
                continue
            image.thumbnail((640, 640))
            photo_id = f"expand_{photo['id']:05d}"
            path = ("images/train" if bucket == "train" else bucket) + f"/{photo_id}.jpg"
            image.save(output / path, quality=95)
            rows[bucket].append({"id": photo_id, "path": path, "source_name": name, "group": group,
                                 "offset": record["offset"], "source_sha256": digest, "dhash": f"{fingerprint:016x}",
                                 "sha256": digest_file(output / path), "objects": objects, "hard_pairs": hard_pairs(objects)})
        print(f"Scanned {record['offset']}: {len(wanted)} candidate names remaining", flush=True)
    return rows


def collect_history(pilot, base):
    audit = json.loads((AUDIT / "protocol.json").read_text())
    if audit["base_manifest_sha256"] != pilot["manifest_sha256"]:
        raise ValueError("Prior evaluation does not use the pilot manifest")
    inputs = dict(audit["prior_manifests"])
    inputs.update({f"{AUDIT.name}/{name}.json": item["sha256"] for name, item in audit["strata"].items()})
    history = list(base)
    for name, expected in inputs.items():
        path = DATA.parent / name
        if digest_file(path) != expected:
            raise ValueError(f"Changed prior manifest: {name}")
        history.extend(json.loads(path.read_text()))
    return history, inputs


def prepare(output):
    if any(blind < train + RANGE_BYTES and train < blind + BLIND_BYTES
           for blind in BLIND_OFFSETS for train in TRAIN_OFFSETS):
        raise ValueError("Source byte ranges overlap")
    pilot, base = validate_data()
    history, prior = collect_history(pilot, base)
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source train annotations changed")
    dataset = json.loads(annotation_path.read_text())
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if ({item["file_name"] for item in dataset["images"]} != official_train or official_train & official_test
            or {row["source_name"] for row in history} - official_train):
        raise ValueError("Source splits or earlier samples disagree")
    annotations = defaultdict(list)
    for item in dataset["annotations"]:
        annotations[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in dataset["categories"]}
    blind = list(verified_ranges(BLIND_OFFSETS, BLIND_BYTES))
    train = list(verified_ranges(TRAIN_OFFSETS, RANGE_BYTES))
    output.mkdir()
    for directory in ("images/train", "images/val", "labels/train", "labels/val", "prefixed", "numeric"):
        (output / directory).mkdir(parents=True)
    unique = UniquePhotos(history)
    strata = select(output, pilot, dataset["images"], annotations, names, unique, blind, {"prefixed", "numeric"})
    extra = select(output, pilot, dataset["images"], annotations, names, unique, train, {"train"})["train"]
    add_base = json.loads((GROWTH / "additional.json").read_text())
    sources = [(DATA, row) for row in base] + [(GROWTH, dict(row, split="train")) for row in add_base]
    training = []
    for folder, row in sources + [(output, dict(row, split="train")) for row in extra]:
        path = folder / row["path"]
        if digest_file(path) != row["sha256"]:
            raise ValueError(f"Training input changed: {path}")
        split, photo_id = row["split"], row["id"]
        destination = f"images/{split}/{photo_id}.jpg"
        if path != output / destination:
            (output / destination).hardlink_to(path)
        label = f"labels/{split}/{photo_id}.txt"
        with (output / label).open("x") as stream:
            stream.write(label_text(row["objects"], True))
        training.append(dict(row, path=destination, label=label, label_sha256=digest_file(output / label)))
    train_groups = set(row["group"] for row in training if row["split"] == "train")
    if not extra or any(not strata[name] for name in ("prefixed", "numeric")) \
            or train_groups & {row["group"] for group in strata.values() for row in group}:
        raise ValueError("Empty or overlapping experiment partitions")
    manifests = {"train_and_dev": training, **strata}
    for name, rows in manifests.items():
        write_json(output / f"{name}.json", rows)
    write_json(output / "data.yaml", {"path": str(output), "train": "images/train", "val": "images/val", "names": ["food"]})
    summary = {"train": sum(row["split"] == "train" for row in training), "added": len(extra),
               "development": sum(row["split"] == "val" for row in training),
               "prefixed": len(strata["prefixed"]), "numeric": len(strata["numeric"]),
               "added_groups": Counter(row["group"] for row in extra)}
    write_json(output / "protocol.json", {"summary": summary, "pilot_sha256": pilot["manifest_sha256"],
               "historical_manifests": prior, "annotation_sha256": ANNOTATIONS_SHA,
               "train_ranges": [item for _, item in train], "blind_ranges": [item for _, item in blind],
               "preparation_script_sha256": digest_file(Path(__file__)),
               "hashes": {f"{name}.json": digest_file(output / f"{name}.json") for name in manifests} |
                         {"data.yaml": digest_file(output / "data.yaml")},
               "scope": "Official train only; file patterns do not establish capture site or participant"})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    prepare(output)
