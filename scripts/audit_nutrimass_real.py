"""Check the NutriMass-Real split against the original physical reference-portion IDs."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nutrimass61_v1"
ARCHIVE = RAW / "NutriMass-61-v1.0.zip"
ARCHIVE_MD5 = "48ad32909ff69cfd7565ed56a2f345c0"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sheet(workbook, index):
    root = ET.fromstring(workbook.read(f"xl/worksheets/sheet{index}.xml"))
    rows = []
    for row in root.findall(".//x:sheetData/x:row", NS):
        values = {}
        for cell in row.findall("x:c", NS):
            column = cell.attrib["r"].rstrip("0123456789")
            values[column] = cell.findtext("x:is/x:t", "", NS) or cell.findtext("x:v", "", NS)
        rows.append(values)
    header = rows.pop(0)
    return [{name: row.get(col, "") for col, name in header.items()} for row in rows]


def audit_source(archive):
    with ZipFile(BytesIO(archive.read("metadata/metadata.xlsx"))) as workbook:
        photo_rows = sheet(workbook, 1)
        references = {row["food_reference_id"]: row for row in sheet(workbook, 2)}
        measured_rows = sheet(workbook, 4)

    by_split = {}
    for split in ("train", "test"):
        source = json.loads(archive.read(f"NutriMass-Real/annotations/instances_{split}.json"))
        photo_ids = {photo["id"] for photo in source["images"]}
        if any(annotation["image_id"] not in photo_ids for annotation in source["annotations"]):
            raise ValueError(f"Dangling region in official {split} split")
        for photo in source["images"]:
            filename = photo["file_name"]
            if filename in by_split:
                raise ValueError(f"Duplicate photo across source splits: {filename}")
            by_split[filename] = split

    coco_all = json.loads(archive.read("NutriMass-Real/annotations/instances_all.json"))
    photo_names = {row["filename"] for row in photo_rows}
    if len(photo_names) != len(photo_rows) or photo_names != by_split.keys() or photo_names != {p["file_name"] for p in coco_all["images"]}:
        raise ValueError("Photo workbook and COCO split do not match")
    photo_split_by_scene = defaultdict(set)
    source_ids_by_scene = defaultdict(set)
    source_mass_by_class = defaultdict(set)
    for row in photo_rows:
        archive.getinfo("NutriMass-Real/images/" + row["filename"])
        photo_split_by_scene[row["scene_id"]].add(by_split[row["filename"]])

    reuse_groups = defaultdict(list)
    for row in measured_rows:
        reference_id = row["food_reference_id"]
        grams = Decimal(row["weight_g"])
        source_grams = Decimal(references[reference_id]["measured_weight_g"])
        if not grams.is_finite() or not grams > 0 or grams != source_grams or row["weight_type"] != "measured_reference_portion":
            raise ValueError(f"Unverified reference weight {reference_id}")
        scene = row["scene_id"]
        name = row["class_name"]
        source_mass_by_class[name].add(grams)
        source_ids_by_scene[scene].add(reference_id)
        reuse_groups[reference_id].append({"scene_id": scene, "source_splits": sorted(photo_split_by_scene[scene]), "name": name})
    if photo_split_by_scene.keys() != source_ids_by_scene.keys() or references.keys() != reuse_groups.keys():
        raise ValueError("Missing links between photos, explicit scene IDs and real measured reference IDs")
    groups = {reference_id: {"food_item": references[reference_id]["food_item"],
                             "weight_g": float(references[reference_id]["measured_weight_g"]),
                             "scenes": scenes, "source_splits": sorted({split for scene in scenes for split in scene["source_splits"]})}
              for reference_id, scenes in sorted(reuse_groups.items())}
    return groups, {
        "real_rgb_photos": len(photo_rows), "real_coco_regions": len(coco_all["annotations"]),
        "real_rgb_photos_by_source_split": Counter(by_split.values()),
        "physical_scene_count": len(photo_split_by_scene), "physical_scenes_by_source_split": dict(Counter(
            split for splits in photo_split_by_scene.values() for split in splits)),
        "physical_scenes_crossing_splits": sum(len(stages) > 1 for stages in photo_split_by_scene.values()),
        "explicit_reference_portions": len(groups), "scene_reference_links": len(measured_rows),
        "physical_reference_portions_crossing_train_test": sum(len(group["source_splits"]) > 1 for group in groups.values()),
        "classes_with_more_than_one_measured_weight": {name: sorted(map(float, values)) for name, values in sorted(source_mass_by_class.items()) if len(values) > 1},
        "rice_reference_ids": sorted(key for key, group in groups.items() if any(scene["name"] == "Rice" for scene in group["scenes"])),
    }


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/nutrimass_real_v1_audit")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Choose a new output directory under data/processed")
    with ARCHIVE.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("The archive must match Zenodo's published MD5")
    with ZipFile(ARCHIVE) as archive:
        groups, counts = audit_source(archive)
        workbook_hash = sha256(archive.read("metadata/metadata.xlsx")).hexdigest()
        archive_license = next(line for line in archive.read("README.md").decode().splitlines() if "License notice:" in line)
    zenodo = json.loads((RAW / "zenodo_23764499.json").read_text())
    args.output.mkdir(parents=True)
    group_file = args.output / "reference_reuse.json"
    write(group_file, groups)
    result = {"zenodo_doi": zenodo["metadata"]["doi"], "zenodo_license": zenodo["metadata"]["license"]["id"],
              "embedded_archive_license_notice": archive_license, "archive_md5": ARCHIVE_MD5,
              "source_workbook_sha256": workbook_hash, "counts": counts,
              "reference_reuse_sha256": sha256(group_file.read_bytes()).hexdigest(),
              "scope": "Author-described controlled iPhone 15 photography. The only physical weights are 33 reference portions. Composed scenes reuse them by explicit reference ID. Synthetic and prompt-assigned observations are outside this audit."}
    write(args.output / "audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
