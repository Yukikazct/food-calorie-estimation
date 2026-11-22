"""Prepare official Nutrition5k overhead RGB and measured whole-dish mass.

Only RGB PNGs are fetched, never the 194 GB archive, videos, or depth maps.
The official depth train/test partition is preserved. Validation comes only
from official train, grouped conservatively into one-hour capture sessions.
No per-region mass labels or calorie targets are inferred from these records.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from html import unescape
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import threading
import time

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset/"
SOURCE_URL = "https://github.com/google-research-datasets/Nutrition5k"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
MEDIA = f"https://storage.googleapis.com/{BUCKET}/"
THREAD_LOCAL = threading.local()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    partial.replace(path)


def session():
    if not hasattr(THREAD_LOCAL, "http"):
        THREAD_LOCAL.http = requests.Session()
    return THREAD_LOCAL.http


def get(url, **kwargs):
    failure = None
    for attempt in range(4):
        try:
            response = session().get(url, timeout=(10, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            failure = exc
            if attempt != 3:
                time.sleep(min(2 ** attempt, 5))
    raise failure


def list_objects(prefix):
    token, items = None, []
    while True:
        params = {"prefix": prefix, "maxResults": 1000,
                  "fields": "nextPageToken,items(name,size,generation,md5Hash,crc32c)"}
        if token:
            params["pageToken"] = token
        document = get(API, params=params).json()
        items.extend(document.get("items", []))
        token = document.get("nextPageToken")
        if not token:
            return items


def verify_object(path, obj):
    if not path.is_file() or path.stat().st_size != int(obj["size"]):
        return False
    result = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return base64.b64encode(result.digest()).decode() == obj["md5Hash"]


def download_object(obj, raw_root):
    name = obj["name"]
    if not name.startswith(PREFIX) or ".." in Path(name).parts:
        raise ValueError("Unexpected upstream object path")
    path = raw_root / name[len(PREFIX):]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not verify_object(path, obj):
        response = get(MEDIA + name, params={"generation": obj["generation"]})
        partial = path.with_suffix(path.suffix + ".partial")
        partial.write_bytes(response.content)
        if not verify_object(partial, obj):
            raise ValueError(f"Upstream content checksum/size mismatch: {name}")
        partial.replace(path)
    return path


def parse_masses(paths):
    masses, excluded = {}, []
    for path in paths:
        with Path(path).open(newline="") as stream:
            for index, row in enumerate(csv.reader(stream), 1):
                if len(row) < 6 or not re.fullmatch(r"dish_\d{10}", row[0]):
                    raise ValueError(f"Invalid official metadata row {path.name}:{index}")
                mass = float(row[2])
                if not math.isfinite(mass) or not 0 < mass <= 5000:
                    excluded.append({"dish_id": row[0], "reason": "invalid_measured_total_mass", "value": row[2]})
                    continue
                if row[0] in masses and masses[row[0]] != mass:
                    raise ValueError(f"Conflicting measured masses for {row[0]}")
                masses[row[0]] = mass
    return masses, excluded


def capture_groups(dish_ids, max_gap_seconds=3600):
    """Conservative grouping, not a claim to recover exact physical plate IDs.

    All scans within a contiguous session whose neighboring timestamps are at
    most one hour apart share a group. This intentionally over-groups plates.
    """
    groups, previous, start = {}, None, None
    for identifier in sorted(dish_ids, key=lambda value: int(value.split("_")[1])):
        timestamp = int(identifier.split("_")[1])
        if previous is None or timestamp - previous > max_gap_seconds:
            start = identifier
        groups[identifier] = "capture_session_" + start
        previous = timestamp
    return groups


def assign_validation(rows, *, seed=42, validation_fraction=.2):
    """Group exact copies and capture sessions before splitting official train."""
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(first, second):
        parent[find(second)] = find(first)

    train = [row for row in rows if row["official_split"] == "train"]
    by_hash, by_session = {}, {}
    for row in train:
        identifier = row["dish_id"]
        for table, value in ((by_hash, row["sha256"]), (by_session, row["group_id"])):
            if value in table:
                union(identifier, table[value])
            else:
                table[value] = identifier
        find(identifier)
    groups = defaultdict(list)
    for row in train:
        groups[find(row["dish_id"])].append(row)
    if len(groups) < 2:
        raise ValueError("Fewer than two independent training capture groups")
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    target = len(train) * validation_fraction
    selected, count = set(), 0
    for name in names[:-1]:
        if count < target:
            selected.add(name)
            count += len(groups[name])
    for row in rows:
        row["split"] = ("test" if row["official_split"] == "test" else
                        "val" if find(row["dish_id"]) in selected else "train")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/nutrition5k")
    parser.add_argument("--output", default="data/processed/nutrition5k_mass_v1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--max-download-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16 or not 0 < args.validation_fraction < .5:
        parser.error("Use 1–16 workers and a validation fraction between 0 and .5")
    raw_root, output = Path(args.raw).resolve(), Path(args.output).resolve()
    if not raw_root.is_relative_to(ROOT / "data/raw") or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Raw and processed data must stay under their project directories")
    if (output / "manifest.csv").exists():
        parser.error("Completed output exists; preserve it and choose a new version")
    raw_root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    inventory_path = raw_root / "source_inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
    else:
        # License evidence is an exact text snapshot from the official repository.
        page = get(SOURCE_URL).text
        articles = re.findall(r"<article\b[^>]*>(.*?)</article>", page, flags=re.S)
        article = next((text for text in articles if "Creative Commons" in text), "")
        if not article or "https://creativecommons.org/licenses/by/4.0/" not in article:
            raise ValueError("Could not verify official CC BY 4.0 license notice")
        plain = unescape(re.sub(r"<[^>]+>", " ", article))
        (raw_root / "SOURCE_README.txt").write_text(plain + "\n")
        objects = (list_objects(PREFIX + "metadata/") + list_objects(PREFIX + "dish_ids/")
                   + list_objects(PREFIX + "imagery/realsense_overhead/"))
        inventory = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                     "source_repository": SOURCE_URL, "license": "CC-BY-4.0",
                     "license_url": "https://creativecommons.org/licenses/by/4.0/",
                     "license_evidence_sha256": digest(raw_root / "SOURCE_README.txt"),
                     "objects": objects}
        write_json(inventory_path, inventory)
    objects = inventory["objects"]
    small = [obj for obj in objects if not obj["name"].startswith(PREFIX + "imagery/")]
    for obj in small:
        download_object(obj, raw_root)
    splits = {}
    for split in ("train", "test"):
        path = raw_root / f"dish_ids/splits/depth_{split}_ids.txt"
        ids = path.read_text().split()
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate official split identifiers")
        splits[split] = set(ids)
    if splits["train"] & splits["test"]:
        raise ValueError("Official train/test splits overlap")
    masses, exclusions = parse_masses([raw_root / "metadata/dish_metadata_cafe1.csv",
                                      raw_root / "metadata/dish_metadata_cafe2.csv"])
    selected = []
    for obj in objects:
        if not obj["name"].endswith("/rgb.png"):
            continue
        identifier = obj["name"].split("/")[-2]
        if identifier in (splits["train"] | splits["test"]) and identifier in masses:
            selected.append(obj)
    available = {obj["name"].split("/")[-2] for obj in selected}
    for identifier in sorted((splits["train"] | splits["test"]) - available):
        exclusions.append({"dish_id": identifier, "reason": "no_overhead_rgb_or_valid_mass"})
    total = sum(int(obj["size"]) for obj in selected)
    summary = {"selected_rgb_images": len(selected), "rgb_bytes": total,
               "official_train_ids": len(splits["train"]), "official_test_ids": len(splits["test"]),
               "no_videos_or_depth_downloaded": True, "target": "whole_dish_measured_mass_g",
               "source_inventory_sha256": digest(inventory_path)}
    write_json(output / "inventory_summary.json", summary)
    print(json.dumps(summary), flush=True)
    if total > args.max_download_bytes:
        raise ValueError("Selected RGB files exceed the explicit download budget")
    if args.inventory_only:
        return
    paths = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(download_object, obj, raw_root): obj for obj in selected}
        for completed, future in enumerate(as_completed(tasks), 1):
            obj = tasks[future]
            paths[obj["name"]] = future.result()
            if completed % 100 == 0 or completed == len(tasks):
                print(json.dumps({"downloaded_or_verified": completed, "total": len(tasks)}), flush=True)
    # Include all IDs when making conservative capture sessions, never labels.
    groups = capture_groups(splits["train"] | splits["test"])
    rows = []
    for obj in selected:
        path = paths[obj["name"]]
        identifier = obj["name"].split("/")[-2]
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        official_split = "train" if identifier in splits["train"] else "test"
        rows.append({"dish_id": identifier, "image_path": str(path.relative_to(ROOT)),
                     "total_mass_grams": masses[identifier], "official_split": official_split,
                     "capture_session": groups[identifier],
                     "group_id": official_split + "_" + groups[identifier], "sha256": digest(path),
                     "width": width, "height": height, "source_url": MEDIA + obj["name"],
                     "source_generation": obj["generation"]})
    # Preserve official test, remove its exact source copies from train/validation.
    test_hashes = {row["sha256"] for row in rows if row["official_split"] == "test"}
    kept = []
    for row in rows:
        if row["official_split"] == "train" and row["sha256"] in test_hashes:
            exclusions.append({"dish_id": row["dish_id"], "reason": "exact_image_copy_of_official_test"})
        else:
            kept.append(row)
    rows = assign_validation(kept, seed=args.seed, validation_fraction=args.validation_fraction)
    rows.sort(key=lambda row: row["dish_id"])
    fields = ["dish_id", "image_path", "total_mass_grams", "split", "official_split", "group_id", "capture_session",
              "sha256", "width", "height", "source_url", "source_generation"]
    manifest_path = output / "manifest.csv"
    with manifest_path.with_suffix(".csv.partial").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest_path.with_suffix(".csv.partial").replace(manifest_path)
    protocol = {**summary, "seed": args.seed, "validation_fraction_requested": args.validation_fraction,
                "split_counts": dict(Counter(row["split"] for row in rows)),
                "validation_policy": "Derived only from official depth train; exact-copy and contiguous capture-session groups stay together",
                "capture_session_max_gap_seconds": 3600,
                "capture_group_limitation": "Conservative timestamp sessions; exact physical plate identities are not provided. Official train/test plate grouping is retained.",
                "target_scope": "whole_dish", "input": "overhead_RGB_only_no_depth",
                "not_targets": ["individual_region_mass", "foodcal_class_labels", "calories"],
                "license": inventory["license"], "source_repository": SOURCE_URL,
                "manifest_sha256": digest(manifest_path), "script_sha256": digest(Path(__file__)),
                "source_hashes": {str(path.relative_to(raw_root)): digest(path)
                                  for path in [raw_root / "SOURCE_README.txt"] +
                                  [raw_root / obj["name"][len(PREFIX):] for obj in small]},
                "exclusions": exclusions}
    write_json(output / "protocol.json", protocol)
    print(json.dumps({"manifest": str(manifest_path), "split_counts": protocol["split_counts"],
                      "training_performed": False}), flush=True)


if __name__ == "__main__":
    main()
