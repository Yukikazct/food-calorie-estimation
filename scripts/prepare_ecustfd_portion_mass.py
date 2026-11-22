"""Prepare measured per-food ECUSTFD RGB crops with conservative held-out groups.

Source data stay under data/raw. Only top-view image blobs needed by valid food
ROIs are fetched; coins are used for exclusion, never as regression features.
The original data repository does not include a complete data license. This
script records that uncertainty and makes no public redistribution promise.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/Liang-yc/ECUSTFD-resized-"
COMMIT = "59603e70c99807af46df9af3c2c507995fdd0029"
XLRD_URL = "https://files.pythonhosted.org/packages/1a/62/c8d562e7766786ba6587d09c5a8ba9f718ed3fa8af7f4553e8f91c36f302/xlrd-2.0.2-py2.py3-none-any.whl"
XLRD_SHA256 = "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob_sha1(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def command(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", str(repo), *args], **kwargs)


def source_tree(raw):
    repo = raw / "official_git_metadata"
    if not repo.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1",
                        REPOSITORY + ".git", str(repo)], check=True)
    text = command(repo, "ls-tree", "-r", COMMIT, text=True)
    objects = {}
    for line in text.splitlines():
        header, name = line.split("\t", 1)
        objects[name] = header.split()[2]
    return repo, objects


def fetch_objects(repo, objects, names):
    text = command(repo, "rev-list", "--objects", "--missing=print", COMMIT, text=True)
    missing = {line[1:].split()[0] for line in text.splitlines() if line.startswith("?")}
    wanted = sorted({objects[name] for name in names} & missing)
    if wanted:
        print(json.dumps({"fetching_fixed_git_blobs": len(wanted)}), flush=True)
        subprocess.run(["git", "-C", str(repo), "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin",
                        "--no-tags", "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none",
                        "--stdin"], input="\n".join(wanted) + "\n", text=True, check=True)


def source_bytes(repo, objects, name):
    data = command(repo, "cat-file", "blob", objects[name])
    if git_blob_sha1(data) != objects[name]:
        raise ValueError("Official Git blob verification failed: " + name)
    return data


def read_weights(raw, workbook_bytes):
    """Use a checksum-pinned reader by zipimport, without package installation."""
    tools = raw / "tools"
    tools.mkdir(exist_ok=True)
    wheel = tools / "xlrd-2.0.2-py2.py3-none-any.whl"
    if not wheel.exists():
        response = requests.get(XLRD_URL, timeout=(10, 30))
        response.raise_for_status()
        if sha256(response.content) != XLRD_SHA256:
            raise ValueError("Excel reader differs from pinned PyPI wheel")
        wheel.write_bytes(response.content)
    if sha256(wheel.read_bytes()) != XLRD_SHA256:
        raise ValueError("Existing temporary Excel reader changed")
    sys.path.insert(0, str(wheel))
    import xlrd
    workbook = xlrd.open_workbook(file_contents=workbook_bytes)
    values = []
    for sheet in workbook.sheets():
        if sheet.row_values(0) != ["id", "type", "volume(mm^3)", "weight(g)"]:
            raise ValueError("Original workbook column layout changed")
        for index in range(1, sheet.nrows):
            identifier, name, volume, grams = sheet.row_values(index)
            if type(grams) not in (float, int) or not 0 < grams <= 5000:
                raise ValueError("Invalid measured food mass")
            values.append({"portion_id": identifier, "class_name": name,
                           "raw_source_volume": volume, "measured_grams": grams,
                           "source_sheet": sheet.name, "source_excel_row": index + 1})
    keys = [(row["portion_id"], row["class_name"]) for row in values]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated source mass key is ambiguous")
    return values


def physical_groups(weights):
    """Conservatively link mixed scenes with matching single-food measurements."""
    parent = {row["portion_id"]: row["portion_id"] for row in weights}

    def find(name):
        while parent[name] != name:
            name = parent[name]
        return name

    seen = {}
    for row in weights:
        signature = (row["class_name"], row["measured_grams"], row["raw_source_volume"])
        if signature in seen:
            parent[find(seen[signature])] = find(row["portion_id"])
        else:
            seen[signature] = row["portion_id"]
    groups = defaultdict(list)
    for identifier in parent:
        groups[find(identifier)].append(identifier)
    return {identifier: "ecust_component_" + min(group)
            for group in groups.values() for identifier in group}


def voc_box(value):
    """VOC uses one-based inclusive coordinates; PIL uses zero-based half-open."""
    return [value[0] - 1, value[1] - 1, value[2], value[3]]


def intersects(first, second):
    return (min(first[2], second[2]) > max(first[0], second[0])
            and min(first[3], second[3]) > max(first[1], second[1]))


def annotation_rows(xml_bytes, xml_name, weights, groups):
    from xml.etree import ElementTree
    tree = ElementTree.fromstring(xml_bytes)
    match = re.fullmatch(r"(.+?)([TtSs])\((\d+)\)\.xml", Path(xml_name).name)
    if not match:
        raise ValueError("Unrecognized official image identifier: " + xml_name)
    portion, view, scan = match.groups()
    if view.upper() != "T":
        return [], [{"source_xml": xml_name, "reason": "side_view_not_used"}]
    width, height = int(tree.findtext("size/width")), int(tree.findtext("size/height"))
    objects = []
    for index, obj in enumerate(tree.findall("object")):
        source_box = [int(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        objects.append({"index": index, "class_name": obj.findtext("name"),
                        "source_voc_bbox": source_box, "bbox": voc_box(source_box)})
    foods = [obj for obj in objects if obj["class_name"] != "coin"]
    # Reject the entire anomalous mixed image rather than relabel its mango.
    if any((portion, obj["class_name"]) not in weights for obj in foods):
        return [], [{"source_xml": xml_name, "reason": "image_contains_food_without_matching_measured_weight"}]
    if len({obj["class_name"] for obj in foods}) != len(foods):
        return [], [{"source_xml": xml_name, "reason": "same_class_multiple_boxes_have_no_instance_weight_join"}]
    coins = [obj for obj in objects if obj["class_name"] == "coin"]
    if len(coins) != 1:
        return [], [{"source_xml": xml_name, "reason": "missing_or_multiple_coin_annotation"}]
    accepted, excluded = [], []
    for obj in foods:
        box = obj["bbox"]
        reason = None
        if not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height:
            reason = "food_bbox_outside_source_image"
        elif intersects(box, coins[0]["bbox"]):
            reason = "food_roi_intersects_annotated_coin_pixels"
        if reason:
            excluded.append({"source_xml": xml_name, "object_index": obj["index"], "reason": reason})
            continue
        measured = weights[portion, obj["class_name"]]
        accepted.append({"instance_id": re.sub(r"[^A-Za-z0-9_-]", "_", Path(xml_name).stem) + f"_obj{obj['index']}",
                         "image_file": Path(xml_name).stem + ".JPG", "class_name": obj["class_name"],
                         "measured_grams": measured["measured_grams"], "bbox_xmin": box[0], "bbox_ymin": box[1],
                         "bbox_xmax": box[2], "bbox_ymax": box[3], "width": width, "height": height,
                         "source_portion_id": portion, "physical_group_id": groups[portion],
                         "view": "T", "source_scan": int(scan), "source_xml": xml_name,
                         "source_xml_sha256": sha256(xml_bytes),
                         "source_voc_bbox": json.dumps(obj["source_voc_bbox"]),
                         "source_sheet": measured["source_sheet"], "source_excel_row": measured["source_excel_row"]})
    return accepted, excluded


def assign_splits(rows, seed=42):
    """Class-covering fixed grouping; no model results choose the partition."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["physical_group_id"]].append(row)
    labels = {group: {row["class_name"] for row in members} for group, members in groups.items()}
    by_class = defaultdict(set)
    for group, names in labels.items():
        for name in names:
            by_class[name].add(group)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    rank = {group: index for index, group in enumerate(order)}
    assigned, coverage = {}, defaultdict(Counter)

    def put(group, split):
        assigned[group] = split
        for name in labels[group]:
            coverage[name][split] += 1

    for name in sorted(by_class, key=lambda name: (len(by_class[name]), name)):
        n = len(by_class[name])
        targets = ["train"] if n == 1 else (["test", "train"] if n == 2 else ["test", "val", "train"])
        for split in targets:
            if coverage[name][split]:
                continue
            choices = [group for group in by_class[name] if group not in assigned]
            if not choices:
                raise ValueError("Class coverage cannot be achieved without reassigning a physical group")
            def score(group):
                return (sum(1 / len(by_class[other]) for other in sorted(labels[group]) if not coverage[other][split]),
                        -rank[group])
            put(max(choices, key=score), split)
    counts = Counter()
    for group, split in assigned.items():
        counts[split] += len(groups[group])
    targets = {"train": len(rows) * .7, "val": len(rows) * .15, "test": len(rows) * .15}
    for group in order:
        if group not in assigned:
            split = max(targets, key=lambda split: (targets[split] - counts[split]) / targets[split])
            put(group, split)
            counts[split] += len(groups[group])
    for row in rows:
        row["split"] = assigned[row["physical_group_id"]]
    return {"row_counts": dict(counts), "group_counts": dict(Counter(assigned.values())),
            "class_group_coverage": {name: {split: coverage[name][split] for split in targets}
                                     for name in sorted(by_class)},
            "missing_validation_classes": sorted(name for name in by_class if not coverage[name]["val"])}


def group_exact_source_copies(rows, objects):
    """A fixed source Git blob identifies duplicate image bytes before download."""
    parent = {row["physical_group_id"]: row["physical_group_id"] for row in rows}
    source_group, labels = {}, {}

    def find(value):
        while parent[value] != value:
            value = parent[value]
        return value

    for row in rows:
        blob = objects["JPEGImages/" + row["image_file"]]
        group = row["physical_group_id"]
        if blob in source_group:
            parent[find(source_group[blob])] = find(group)
        else:
            source_group[blob] = group
        identity = (blob, row["class_name"], *(row[key] for key in
                    ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")))
        if identity in labels and labels[identity] != row["measured_grams"]:
            raise ValueError("Identical source image/region has conflicting measured mass")
        labels[identity] = row["measured_grams"]
    components = defaultdict(list)
    for group in parent:
        components[find(group)].append(group)
    canonical = {group: min(members) for members in components.values() for group in members}
    for row in rows:
        row["physical_group_id"] = canonical[row["physical_group_id"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/ecustfd_audit_v1")
    parser.add_argument("--output", default="data/processed/ecustfd_portion_mass_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    raw, output = Path(args.raw).resolve(), Path(args.output).resolve()
    if not raw.is_relative_to(ROOT / "data/raw") or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Keep raw sources under data/raw and prepared manifests under data/processed")
    if (output / "manifest.csv").exists():
        parser.error("Completed output exists; preserve it and choose a new version")
    raw.mkdir(parents=True, exist_ok=True)
    repo, objects = source_tree(raw)
    xml_names = sorted(name for name in objects if name.startswith("Annotations/") and name.endswith(".xml"))
    metadata_names = xml_names + ["density.xls", "README.md"]
    fetch_objects(repo, objects, metadata_names)
    workbook_bytes = source_bytes(repo, objects, "density.xls")
    weight_rows = read_weights(raw, workbook_bytes)
    weight_map = {(row["portion_id"], row["class_name"]): row for row in weight_rows}
    groups = physical_groups(weight_rows)
    rows, exclusions = [], []
    for name in xml_names:
        accepted, excluded = annotation_rows(source_bytes(repo, objects, name), name, weight_map, groups)
        rows.extend(accepted)
        exclusions.extend(excluded)
    group_exact_source_copies(rows, objects)
    split_info = assign_splits(rows, args.seed)
    names = sorted({"JPEGImages/" + row["image_file"] for row in rows})
    plan = {"images": len(names), "food_regions": len(rows), "classes": sorted({row["class_name"] for row in rows}),
            "split": split_info, "exclusion_counts": dict(Counter(row["reason"] for row in exclusions))}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return
    fetch_objects(repo, objects, names)
    image_info = {}
    image_root = raw / "top_images"
    image_root.mkdir(exist_ok=True)
    for index, name in enumerate(names, 1):
        data = source_bytes(repo, objects, name)
        destination = image_root / Path(name).name
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError("Existing source image changed; preserved: " + name)
        if not destination.exists():
            destination.write_bytes(data)
        with Image.open(destination) as image:
            width, height = image.size
            image.verify()
        image_info[Path(name).name] = {"image_path": str(destination.relative_to(ROOT)),
                                      "image_sha256": sha256(data), "source_image_git_blob_sha1": objects[name],
                                      "actual_width": width, "actual_height": height, "bytes": len(data)}
        if index % 200 == 0 or index == len(names):
            print(json.dumps({"images_verified": index, "total": len(names)}), flush=True)
    by_hash = defaultdict(set)
    for row in rows:
        image = image_info[row["image_file"]]
        if (row["width"], row["height"]) != (image["actual_width"], image["actual_height"]):
            raise ValueError("Original XML dimensions differ from actual RGB image")
        row.update({key: value for key, value in image.items() if key not in ("bytes", "actual_width", "actual_height")})
        row["source_xml_git_blob_sha1"] = objects[row["source_xml"]]
        row["source_commit"] = COMMIT
        row["source_url"] = f"{REPOSITORY}/blob/{COMMIT}/JPEGImages/{row['image_file']}"
        by_hash[row["image_sha256"]].add(row["split"])
    if any(len(splits) > 1 for splits in by_hash.values()):
        raise ValueError("Exact source image duplicates cross dataset splits")
    rows.sort(key=lambda row: row["instance_id"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source_hashes = {name: {"git_blob_sha1": objects[name], "sha256": sha256(source_bytes(repo, objects, name))}
                     for name in metadata_names}
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_repository": REPOSITORY,
                "source_commit": COMMIT, "source_data_license": "Not fully specified by original repository; free public README notice only",
                "redistribution_authorization_claimed": False, "target_scope": "food_portion",
                "mass_source": "original_density_xls_measured_weight_g",
                "input": "top_view_individual_food_RGB_crop_only",
                "not_inputs": ["coin_geometry", "full_image", "side_view", "physical_plate_dimensions", "source_grams"],
                "bbox_convention": "0-based half-open xyxy converted from original 1-based inclusive VOC",
                "source_volume_unit_warning": "Workbook header mm^3 conflicts with apparent numeric scale; volume is not a regression target or density source",
                "group_policy": "Keep scene IDs, exact source image copies and identical class/mass/raw-volume single/mixed signatures in conservative connected groups",
                "group_identity_limitation": "Matching measurements conservatively suspect physical-object reuse but do not prove exact physical IDs",
                "split_policy": "Seeded class-coverage-first groups; two-group class goes to train/test; fill remaining groups toward 70/15/15 ROI counts without using predictions",
                "seed": args.seed, **plan, "rgb_bytes": sum(info["bytes"] for info in image_info.values()),
                "manifest_sha256": sha256(manifest.read_bytes()), "source_hashes": source_hashes,
                "preparer_sha256": sha256(Path(__file__).read_bytes()),
                "reader": {"project": "xlrd", "version": "2.0.2", "wheel_sha256": XLRD_SHA256,
                           "scope": "temporary audit zipimport, no environment installation"},
                "evaluation_limitations": ["Few physical groups and narrow per-class weight ranges", "Fruits/snacks dataset does not validate Chinese cooked dishes", "No arbitrary phone-image accuracy claim"]}
    write_json(output / "protocol.json", protocol)
    write_json(output / "exclusions.json", exclusions)
    print(json.dumps({"manifest": str(manifest), "regions": len(rows), "split": split_info["row_counts"],
                      "rgb_bytes": protocol["rgb_bytes"], "training_performed": False}), flush=True)


if __name__ == "__main__":
    main()
