"""Independently verify ECUSTFD measured ROI sources and split isolation.

This verifier does not import the preparer, fit a model, or report model
accuracy. It rebuilds eligible joins from the original Git XLS/VOC objects.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "59603e70c99807af46df9af3c2c507995fdd0029"
READER_SHA256 = "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def git_sha1(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/processed/ecustfd_portion_mass_v1")
    parser.add_argument("--raw", default="data/raw/ecustfd_audit_v1")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    dataset, raw = Path(args.dataset).resolve(), Path(args.raw).resolve()
    manifest_path, protocol_path = dataset / "manifest.csv", dataset / "protocol.json"
    manifest_bytes, protocol_bytes = manifest_path.read_bytes(), protocol_path.read_bytes()
    manifest_hash, protocol_hash = sha256(manifest_bytes), sha256(protocol_bytes)
    protocol = json.loads(protocol_bytes)
    if protocol["manifest_sha256"] != manifest_hash or protocol["source_commit"] != COMMIT:
        raise ValueError("Frozen manifest or official source revision changed")
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode())))
    repo = raw / "official_git_metadata"
    listing = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", COMMIT], text=True)
    objects = {line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[2] for line in listing.splitlines()}
    metadata_names = {name for name in objects if name.startswith("Annotations/") and name.endswith(".xml")}
    metadata_names.update(("density.xls", "README.md"))
    if set(protocol["source_hashes"]) != metadata_names:
        raise ValueError("Frozen protocol omitted original metadata")
    source = {}
    for name in sorted(metadata_names):
        blob = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", objects[name]])
        entry = protocol["source_hashes"][name]
        if (git_sha1(blob) != objects[name] or entry["git_blob_sha1"] != objects[name]
                or entry["sha256"] != sha256(blob)):
            raise ValueError("Original source metadata changed: " + name)
        source[name] = blob
    reader = raw / "tools/xlrd-2.0.2-py2.py3-none-any.whl"
    if sha256(reader.read_bytes()) != READER_SHA256:
        raise ValueError("Original metadata reader differs from pinned PyPI bytes")
    sys.path.insert(0, str(reader))
    import xlrd
    workbook = xlrd.open_workbook(file_contents=source["density.xls"])
    measured, signatures = {}, defaultdict(list)
    for sheet in workbook.sheets():
        for index in range(1, sheet.nrows):
            portion, name, volume, grams = sheet.row_values(index)
            if (portion, name) in measured:
                raise ValueError("Repeated source portion/class target")
            measured[portion, name] = {"grams": grams, "volume": volume,
                                      "sheet": sheet.name, "row": index + 1}
            signatures[name, grams, volume].append(portion)
    expected, exclusion_counts = {}, Counter()
    for name in sorted(metadata_names):
        if not name.endswith(".xml"):
            continue
        match = re.fullmatch(r"(.+?)([TtSs])\((\d+)\)\.xml", Path(name).name)
        if not match:
            raise ValueError("Original source naming cannot be resolved")
        portion, view, scan = match.groups()
        if view.upper() != "T":
            exclusion_counts["side_view_not_used"] += 1
            continue
        xml = ElementTree.fromstring(source[name])
        width, height = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
        annotations = []
        for index, obj in enumerate(xml.findall("object")):
            box = tuple(int(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax"))
            annotations.append((index, obj.findtext("name"), box))
        foods = [obj for obj in annotations if obj[1] != "coin"]
        if any((portion, obj[1]) not in measured for obj in foods):
            exclusion_counts["image_contains_food_without_matching_measured_weight"] += 1
            continue
        if len({obj[1] for obj in foods}) != len(foods):
            exclusion_counts["same_class_multiple_boxes_have_no_instance_weight_join"] += 1
            continue
        coins = [obj for obj in annotations if obj[1] == "coin"]
        if len(coins) != 1:
            exclusion_counts["missing_or_multiple_coin_annotation"] += 1
            continue
        cx1, cy1, cx2, cy2 = coins[0][2]
        for index, food, (x1, y1, x2, y2) in foods:
            if not 1 <= x1 <= x2 <= width or not 1 <= y1 <= y2 <= height:
                exclusion_counts["food_bbox_outside_source_image"] += 1
                continue
            # Work directly in original inclusive pixels, independently of
            # preparation's half-open-coordinate intersection implementation.
            if not (x2 < cx1 or cx2 < x1 or y2 < cy1 or cy2 < y1):
                exclusion_counts["food_roi_intersects_annotated_coin_pixels"] += 1
                continue
            key = (name, index)
            expected[key] = {"class_name": food, "source_portion_id": portion,
                             "bbox": (x1 - 1, y1 - 1, x2, y2), "size": (width, height),
                             "image_file": Path(name).stem + ".JPG", **measured[portion, food]}
    identities = [(row["source_xml"], int(row["instance_id"].rsplit("_obj", 1)[1])) for row in rows]
    if len(identities) != len(set(identities)) or set(identities) != set(expected):
        raise ValueError("Prepared food-region coverage differs from original eligible joins")
    if dict(exclusion_counts) != protocol["exclusion_counts"]:
        raise ValueError("Excluded source annotations differ from frozen reasons")
    images, by_group, by_hash, by_scene = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    rows_by_blob = defaultdict(list)
    class_groups = defaultdict(lambda: defaultdict(set))
    for key, row in zip(identities, rows):
        target = expected[key]
        box = tuple(int(row["bbox_" + suffix]) for suffix in ("xmin", "ymin", "xmax", "ymax"))
        if (row["class_name"] != target["class_name"] or float(row["measured_grams"]) != target["grams"]
                or row["source_portion_id"] != target["source_portion_id"] or box != target["bbox"]
                or row["image_file"] != target["image_file"] or row["source_sheet"] != target["sheet"]
                or int(row["source_excel_row"]) != target["row"] or row["view"] != "T"):
            raise ValueError("Prepared measured food region differs from original XLS/VOC truth")
        path = (ROOT / row["image_path"]).resolve()
        if not path.is_relative_to(raw / "top_images"):
            raise ValueError("Prepared path escapes the intended source image collection")
        image_name = "JPEGImages/" + target["image_file"]
        if (row["source_image_git_blob_sha1"] != objects[image_name]
                or row["source_xml_git_blob_sha1"] != objects[row["source_xml"]]
                or row["source_xml_sha256"] != sha256(source[row["source_xml"]])):
            raise ValueError("Prepared source reference differs from the fixed official Git tree")
        if path not in images:
            data = path.read_bytes()
            if git_sha1(data) != objects[image_name]:
                raise ValueError("Original RGB differs from its fixed Git object")
            with Image.open(io.BytesIO(data)) as image:
                size = image.size
                image.verify()
            images[path] = {"sha256": sha256(data), "size": size, "bytes": len(data)}
        info = images[path]
        if info["sha256"] != row["image_sha256"] or info["size"] != target["size"]:
            raise ValueError("Source RGB hash or dimensions disagree with original annotation")
        split, group = row["split"], row["physical_group_id"]
        if split not in ("train", "val", "test"):
            raise ValueError("Unsupported prepared split")
        by_group[group].add(split)
        by_hash[row["image_sha256"]].add(split)
        by_scene[row["source_portion_id"]].add(split)
        rows_by_blob[row["source_image_git_blob_sha1"]].append(row)
        class_groups[row["class_name"]][split].add(group)
    if any(len(splits) > 1 for mapping in (by_group, by_hash, by_scene) for splits in mapping.values()):
        raise ValueError("Physical group, source image or photographed scene crosses splits")
    # Reconstruct the conservative source grouping as an undirected graph,
    # independently of preparation's disjoint-set implementation.
    graph = {portion: set() for portion, _ in measured}
    for portions in signatures.values():
        for portion in portions:
            graph[portion].update(portions)
    for members in rows_by_blob.values():
        portions = {row["source_portion_id"] for row in members}
        for portion in portions:
            graph[portion].update(portions)
    canonical = {}
    for start in sorted(graph):
        if start in canonical:
            continue
        stack, component = [start], set()
        while stack:
            node = stack.pop()
            if node not in component:
                component.add(node)
                stack.extend(graph[node] - component)
        identity = "ecust_component_" + min(component)
        canonical.update({node: identity for node in component})
    for row in rows:
        if row["physical_group_id"] != canonical[row["source_portion_id"]]:
            raise ValueError("Physical group differs from independently reconstructed source graph")
    coverage = {name: {split: len(groups[split]) for split in ("train", "val", "test")}
                for name, groups in sorted(class_groups.items())}
    missing_val = sorted(name for name, values in coverage.items() if not values["val"])
    if (coverage != protocol["split"]["class_group_coverage"]
            or missing_val != protocol["split"]["missing_validation_classes"]):
        raise ValueError("Reported class/group coverage differs from actual held-out data")
    for name, values in coverage.items():
        total = sum(values.values())
        if total >= 3 and any(not value for value in values.values()):
            raise ValueError("A sufficiently represented class is absent from a held-out split")
        if total == 2 and (values["train"] != 1 or values["test"] != 1):
            raise ValueError("Two-group class must preserve distinct train/test physical portions")
    if sha256(manifest_path.read_bytes()) != manifest_hash or sha256(protocol_path.read_bytes()) != protocol_hash:
        raise ValueError("Dataset changed during independent verification")
    result = {"passed": True, "scope": "Original per-food mass, ROI geometry, source image and split verification; not model accuracy",
              "target_scope": "food_portion", "mass_unit": "grams", "source_commit": COMMIT,
              "food_regions_verified": len(rows), "source_images_rehashed": len(images),
              "source_metadata_git_objects_verified": len(source),
              "original_source_coin_pixels_intersecting_accepted_roi": 0,
              "source_rgb_bytes": sum(info["bytes"] for info in images.values()),
              "split_counts": dict(Counter(row["split"] for row in rows)),
              "group_counts": dict(Counter(next(iter(splits)) for splits in by_group.values())),
              "class_group_coverage": coverage, "missing_validation_classes": missing_val,
              "source_anomaly_exclusion_counts": dict(exclusion_counts),
              "manifest_sha256": manifest_hash, "protocol_sha256": protocol_hash,
              "verifier_sha256": sha256(Path(__file__).read_bytes()),
              "source_license": "Original repository did not provide a complete data license; no redistribution grant inferred"}
    destination = Path(args.output) if args.output else dataset / "verification.json"
    if destination.exists():
        raise ValueError("Verification output already exists; preserve evidence and select another output")
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
