"""Prepare a grouped DishSeg24k detection pilot from verified train annotations and TAR ranges."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import median
import tarfile

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
REVISION = "749b5c07f088cafafae2159c69a7ea0d697c4e70"
ANNOTATIONS_SHA = "2810df92f9519d8e7c35409930beed21b4c048b84390eb6793f94db4c9fa13c6"
SOURCE = ROOT / "data/raw/dishseg24k_749b5c0"
ARCHIVE_BYTES = 8223092224
RANGE_PATHS = tuple(SOURCE / f"range_{offset}.tar" for offset in (0, 2147483648, 4294967296, 6442450944))
RANGE_BYTES = 167772160
SEED = 27128
SOURCE_GROUP = re.compile(r"^(jsy|wcg|xdx|xsf|xwc|xxj|yfd|zzw)_", re.I)
OTHER = "other_dish"


def digest_file(path):
    with path.open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def stable_key(value):
    return sha256(f"{SEED}:{value}".encode()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_tar_range(path, wanted):
    """Only accept complete, checksum-valid regular entries named by the train list."""
    with path.open("rb") as stream:
        last = path.stat().st_size
        while stream.tell() + tarfile.BLOCKSIZE <= last:
            block = stream.read(tarfile.BLOCKSIZE)
            try:
                entry = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
            except (tarfile.HeaderError, UnicodeError):
                continue
            start = stream.tell()
            end = start + entry.size
            name = PurePosixPath(entry.name)
            if (entry.isfile() and tuple(name.parts[:-1]) == ("images",) and name.name in wanted
                    and 0 < entry.size <= 32 * 1024**2 and end <= last):
                yield name.name, stream.read(entry.size)
            stream.seek(start + tarfile.BLOCKSIZE * math.ceil(max(entry.size, 0) / tarfile.BLOCKSIZE))


def annotations_for_image(annotations, names, size):
    width, height = size
    boxes = []
    for item in annotations:
        if item.get("ignore") or item.get("iscrowd"):
            return []
        left, top, box_width, box_height = item["bbox"]
        right, bottom = left + box_width, top + box_height
        if (not all(math.isfinite(value) for value in (left, top, right, bottom))
                or not -1 <= left < right <= width + 1 or not -1 <= top < bottom <= height + 1):
            return []
        box = [max(left, 0) / width, max(top, 0) / height, min(right, width) / width, min(bottom, height) / height]
        if box[2] <= box[0] or box[3] <= box[1]:
            return []
        boxes.append({"bbox": box, "source_label": names[item["category_id"]]})
    return boxes


def dish_image(content, size):
    with Image.open(BytesIO(content)) as source:
        if source.size == size:
            return source.convert("RGB")
        oriented = ImageOps.exif_transpose(source)
        return oriented.convert("RGB") if oriented.size == size else None


def difference_hash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = (pixels[row * 9 + col] > pixels[row * 9 + col + 1] for row in range(8) for col in range(8))
    return sum(int(bit) << position for position, bit in enumerate(bits))


def assign_groups(rows):
    counts = Counter(row["group"] for row in rows)
    if len(counts) < 5:
        raise ValueError("Not enough source groups for a held-out pilot")
    groups = min(combinations(sorted(counts), 2), key=lambda pair: (
        abs(sum(counts[group] for group in pair) / len(rows) - .25), stable_key("/".join(pair))))
    return set(groups)


def training_labels(rows, limit=8):
    counts = Counter()
    groups = defaultdict(set)
    for row in rows:
        if row["split"] != "train":
            continue
        for item in row["objects"]:
            label = item["source_label"]
            if "-Other" not in label:
                counts[label] += 1
                groups[label].add(row["group"])
    return [label for label, total in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            if total >= 12 and len(groups[label]) >= 2][:limit] + [OTHER]


def yolo_box(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def review_grid(rows, output):
    picked = {}
    for row in sorted(rows, key=lambda item: stable_key(item["source_name"])):
        picked.setdefault(row["group"], row)
    canvas = Image.new("RGB", (900, 250 * math.ceil(len(picked) / 3)), "#eee")
    draw = ImageDraw.Draw(canvas)
    for index, (group, row) in enumerate(sorted(picked.items())):
        with Image.open(output / row["path"]) as source:
            photo = ImageOps.contain(source, (294, 220))
        left, top = index % 3 * 300 + 3, index // 3 * 250 + 24
        draw.text((left, top - 20), f"{group} | {row['split']} | {len(row['objects'])} instances", fill="black")
        canvas.paste(photo, (left, top))
        for item in row["objects"]:
            box = item["bbox"]
            bounds = (left + box[0] * photo.width, top + box[1] * photo.height,
                      left + box[2] * photo.width, top + box[3] * photo.height)
            draw.rectangle(bounds, outline="#40ff7f", width=2)
    canvas.save(output / "review.jpg", quality=90)


def prepare(output):
    source_json = SOURCE / "instances_train.json"
    if digest_file(source_json) != ANNOTATIONS_SHA or "CC BY 4.0" not in (SOURCE / "LICENSE").read_text():
        raise ValueError("Annotation hash or data license differs from the frozen dataset revision")
    train_names = set((SOURCE / "split_train.txt").read_text().splitlines())
    excluded_names = set((SOURCE / "split_test.txt").read_text().splitlines())
    if train_names & excluded_names or (len(train_names), len(excluded_names)) != (19365, 4731):
        raise ValueError("Unexpected canonical splits")
    source = json.loads(source_json.read_text())
    if {item["file_name"] for item in source["images"]} != train_names:
        raise ValueError("Training IDs differ from source train list")
    names = {item["id"]: item["name"] for item in source["categories"]}
    annotations = defaultdict(list)
    for item in source["annotations"]:
        annotations[item["image_id"]].append({key: item[key] for key in ("category_id", "bbox", "ignore", "iscrowd")})
    wanted = {item["file_name"]: item for item in source["images"] if SOURCE_GROUP.match(item["file_name"])}
    del source

    rows, stats, chunks = [], Counter(), []
    output.mkdir()
    scratch = output / "_staging"
    scratch.mkdir()
    used_names, hashes, perceptual = set(), set(), []
    for archive in RANGE_PATHS:
        start = int(archive.stem.split("_")[1])
        headers = archive.with_suffix(".headers.part").read_text().casefold()
        if archive.stat().st_size != RANGE_BYTES or f"content-range: bytes {start}-{start + RANGE_BYTES - 1}/{ARCHIVE_BYTES}" not in headers:
            raise ValueError(f"Unexpected source byte range: {archive.name}")
        chunks.append({"offset": start, "length": RANGE_BYTES, "sha256": digest_file(archive)})
        for name, content in read_tar_range(archive, wanted):
            if name in used_names:
                raise ValueError(f"Duplicate source TAR entry: {name}")
            used_names.add(name)
            meta = wanted[name]
            size = meta["width"], meta["height"]
            objects = annotations_for_image(annotations[meta["id"]], names, size)
            if len(objects) < 2 or len({item["source_label"] for item in objects}) < 2:
                stats["not_multi_class_or_invalid"] += 1
                continue
            image = dish_image(content, size)
            if image is None:
                stats["dimension_mismatch"] += 1
                continue
            image_sha = sha256(content).hexdigest()
            image_hash = difference_hash(image)
            if image_sha in hashes or any((image_hash ^ existing).bit_count() <= 5 for existing in perceptual):
                stats["duplicate_sha_or_dhash"] += 1
                continue
            hashes.add(image_sha)
            perceptual.append(image_hash)
            group = SOURCE_GROUP.match(name)[1].lower()
            row_id = f"dish_{meta['id']:05d}"
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            image.save(scratch / f"{row_id}.jpg", quality=95)
            rows.append({"id": row_id, "source_name": name, "group": group, "source_sha256": image_sha,
                         "dhash": f"{image_hash:016x}", "objects": objects})

    val_groups = assign_groups(rows)
    for row in rows:
        row["split"] = "val" if row["group"] in val_groups else "train"
    labels = training_labels(rows)
    if len(labels) != 9:
        raise ValueError("Insufficient distinct supported labels in training")
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for row in rows:
        split, row_id = row["split"], row["id"]
        row["path"] = f"images/{split}/{row_id}.jpg"
        (scratch / f"{row_id}.jpg").rename(output / row["path"])
        row["sha256"] = digest_file(output / row["path"])
        with (output / "labels" / split / f"{row_id}.txt").open("x") as stream:
            for item in row["objects"]:
                label = item["source_label"] if item["source_label"] in labels else OTHER
                item["class_id"] = class_id = labels.index(label)
                stream.write(f"{class_id} " + " ".join(f"{value:.8f}" for value in yolo_box(item["bbox"])) + "\n")
    scratch.rmdir()
    with (output / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "data.yaml", {"path": str(output), "train": "images/train", "val": "images/val", "names": labels})
    review_grid(rows, output)
    summary = {"revision": REVISION, "license": "CC-BY-4.0", "seed": SEED, "archives": chunks,
               "annotations_sha256": ANNOTATIONS_SHA, "test_used_for_metrics_or_training": False,
               "grouping": "filename-prefix proxy; not confirmed diner, tray or location identity",
               "similarity_exclusion": "SHA-256 exact or 64-bit dHash distance <= 5",
               "train_groups": sorted({row["group"] for row in rows} - val_groups), "val_groups": sorted(val_groups),
               "labels": labels, "excluded": dict(stats), "photos": {}, "objects": {}, "per_label": {},
               "manifest_sha256": digest_file(output / "manifest.jsonl"), "median_objects": median(len(row["objects"]) for row in rows)}
    for split in ("train", "val"):
        split_rows = [row for row in rows if row["split"] == split]
        summary["photos"][split] = len(split_rows)
        summary["objects"][split] = sum(len(row["objects"]) for row in split_rows)
        counts = Counter(labels[item["class_id"]] for row in split_rows for item in row["objects"])
        summary["per_label"][split] = dict(counts)
    write_json(output / "protocol.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dishseg_pilot_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    prepare(output)


if __name__ == "__main__":
    main()
