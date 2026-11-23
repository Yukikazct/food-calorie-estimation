"""Freeze and fetch one paired RGB-D scan per existing official-training capture group."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_nutrition5k_mass import ROOT, PREFIX, digest, download_object, verify_object, write_json


RAW = ROOT / "data/raw/nutrition5k"
DEPTH = ROOT / "data/raw/nutrition5k_rgbd_v1"
DEST = ROOT / "runs/nutrition5k_rgbd_v1"
MANIFEST = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
TRAIN_IDS = RAW / "dish_ids/splits/depth_train_ids.txt"
INVENTORY = RAW / "source_inventory.json"
SALT = "foodcal/nutrition5k_rgbd_v1/20261123/"
QUOTAS = {"train": 192, "val": 80}


def rank(kind, value):
    return sha256((SALT + kind + "/" + value).encode()).hexdigest()


def freeze():
    allowed = set(TRAIN_IDS.read_text().split())
    # Match against the official training allowlist BEFORE decoding any other CSV fields.
    # The nutrition5k manifest has a single physical line per simple record with dish_id first.
    with MANIFEST.open(newline="") as stream:
        header = next(csv.reader([next(stream)]))
        if header[0] != "dish_id":
            raise ValueError("Unexpected first manifest field")
        eligible = list(csv.DictReader((line for line in stream if line.partition(",")[0] in allowed), fieldnames=header))
    groups = defaultdict(list)
    present = set()
    for row in eligible:
        name = row["dish_id"]
        if name in present or row["split"] not in QUOTAS or row["official_split"] != "train":
            raise ValueError("Unexpected project split or duplicate source identifier")
        groups[row["group_id"]].append(row)
        present.add(name)
    objects = {}
    for obj in json.loads(INVENTORY.read_text())["objects"]:
        parts = obj["name"].split("/")
        if len(parts) >= 2 and parts[-2] in present and parts[-1] in {"rgb.png", "depth_raw.png"}:
            objects[(parts[-2],parts[-1])] = obj
    kept, excluded = [], []
    for name in sorted(allowed - present):
        excluded.append({"dish_id": name, "reason": "absent_from_existing_quality_controlled_official_training_manifest"})
    used_rgb, used_depth = set(), set()
    used_groups = Counter()
    for group, candidates in sorted(groups.items(), key=lambda g:rank("group",g[0])):
        roles = {row["split"] for row in candidates}
        if len(roles) != 1:
            raise ValueError("Cross-split source group")
        split = roles.pop()
        representative = None
        for row in sorted(candidates, key=lambda r:rank("dish",r["dish_id"])):
            name = row["dish_id"]
            rgb, depth = objects.get((name,"rgb.png")), objects.get((name,"depth_raw.png"))
            if representative is not None:
                reason = "same_capture_group_as_selected"
            elif used_groups[split] >= QUOTAS[split]:
                reason = "split_group_quota_reached"
            elif rgb is None or depth is None:
                reason = "missing_paired_official_object_metadata"
            elif int(rgb["size"]) <= 0 or int(depth["size"]) <= 0:
                reason = "empty_official_rgb_or_depth_object"
            elif row["sha256"] in used_rgb or depth["md5Hash"] in used_depth:
                reason = "exact_selected_rgb_or_depth_duplicate"
            else:
                reason = ""
            if reason:
                excluded.append({"dish_id":name, "group_id":group, "split":split, "reason":reason,
                                 "selected_peer": representative})
                continue
            if int(row["source_generation"]) != int(rgb["generation"]):
                raise ValueError("RGB object generation mismatch")
            representative = name
            used_groups[split] += 1
            used_rgb.add(row["sha256"])
            used_depth.add(depth["md5Hash"])
            kept.append({"dish_id":name, "group_id":group, "split":split, "official_split":"train",
                         "rgb_path":row["image_path"], "depth_path":str((DEPTH / depth["name"][len(PREFIX):]).relative_to(ROOT)),
                         "total_mass_grams":float(row["total_mass_grams"]), "rgb_sha256":row["sha256"],
                         "rgb_generation":rgb["generation"], "rgb_md5_base64":rgb["md5Hash"],
                         "depth_generation":depth["generation"], "depth_md5_base64":depth["md5Hash"],
                         "depth_bytes":int(depth["size"]), "width":int(row["width"]), "height":int(row["height"]),
                         "selection_sha256":rank("dish", name)})
    if len(excluded) + len(kept) != len(allowed):
        raise ValueError("Selection ledger does not cover all official train ids")
    records = {"version":1, "source":"https://github.com/google-research-datasets/Nutrition5k",
               "selection":"Official training allowlist only. Retain project capture groups and train/val split. Rank groups and samples lexicographically by SHA-256(SALT + group or dish + / + key). Select first paired nonempty objects with previously unseen RGB SHA-256 and depth object MD5 per group up to the requested split quota. No target values used for ranking.",
               "hash_salt":SALT, "group_limitation":"Project groups are contiguous one-hour capture sessions, without participant or physical plate identifiers.",
               "requested_groups":QUOTAS, "official_train_ids":len(allowed), "project_rows":dict(Counter(r["split"] for r in eligible)),
               "project_groups":dict(Counter(c[0]["split"] for c in groups.values())),
               "selected_groups":dict(used_groups), "exclusion_counts":dict(Counter(r["reason"] for r in excluded)),
               "rows":kept, "units_per_m":10000,
               "train_ids_sha256":digest(TRAIN_IDS), "inventory_sha256":digest(INVENTORY),
               "exclusion_ledger":"runs/nutrition5k_rgbd_v1/excluded.json"}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (("excluded.json",excluded),("cohort.json",records)):
        path = DEST / name
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError("Previously frozen cohort differs: " + str(path))
        if not path.exists():
            write_json(path,data)
    return kept, objects


def fetch(row, objects):
    name = row["dish_id"]
    rgb_meta, depth_meta = objects[name, "rgb.png"], objects[name, "depth_raw.png"]
    rgb_path = ROOT / row["rgb_path"]
    if not verify_object(rgb_path, rgb_meta) or digest(rgb_path) != row["rgb_sha256"]:
        raise ValueError("Local RGB mismatch: " + name)
    path = download_object(depth_meta, DEPTH)
    with Image.open(path) as depth, Image.open(rgb_path) as rgb:
        array = np.asarray(depth)
        if depth.format != "PNG" or depth.mode != "I;16" or array.dtype != np.uint16 or array.ndim != 2:
            raise ValueError("Expected raw single-channel unsigned 16-bit depth")
        if depth.size != rgb.size or rgb.size != (row["width"],row["height"]):
            raise ValueError("Depth/RGB grid mismatch")
        zero = int(np.count_nonzero(array == 0))
        above = int(np.count_nonzero(array > 4000))
    return {"dish_id":name, "split":row["split"], "group_id":row["group_id"], "depth_sha256":digest(path),
            "width":row["width"], "height":row["height"], "uint16":True, "invalid_zero_pixels":zero,
            "pixels_above_readme_limit":above, "rgb_verified":True, "depth_verified":True, "depth_bytes":row["depth_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("Use 1–16 workers")
    rows, objects = freeze()
    print("Frozen",dict(Counter(r["split"] for r in rows)), flush=True)
    if args.plan_only:
        return
    early = []
    for role, n in (("train",32), ("val",20)):
        early.extend([r for r in rows if r["split"] == role][:n])
    early_ids = {r["dish_id"] for r in early}
    done = {}
    failures = {}
    for tag, phase in (("early",early),("full",[r for r in rows if r["dish_id"] not in early_ids])):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_to_row = {pool.submit(fetch,r,objects):r for r in phase}
            for future in as_completed(future_to_row):
                row = future_to_row[future]
                try:
                    done[row["dish_id"]] = future.result()
                except (OSError, ValueError, RuntimeError) as error:
                    failures[row["dish_id"]] = str(error)
        counts = dict(Counter(receipt["split"] for receipt in done.values()))
        receipt = {"frozen_cohort_sha256":digest(DEST/"cohort.json"), "frozen_counts":dict(Counter(r["split"] for r in rows)),
                   "verified_counts":counts,"total_verified_bytes":sum(v["depth_bytes"] for v in done.values()),"failures":failures,
                   "rows":[done[r["dish_id"]] for r in rows if r["dish_id"] in done]}
        write_json(DEST / (tag+"_verification.json"), receipt)
        print(tag,counts,"failures",len(failures),flush=True)
    if failures:
        raise SystemExit("Some frozen members could not be verified. Rerun this downloader.")


if __name__ == "__main__":
    main()
