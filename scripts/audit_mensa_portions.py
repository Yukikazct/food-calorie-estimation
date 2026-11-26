"""Join the fixed author release's smartphone photos, weighed labels and photographer groups."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import json

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mensa_vlm_2025_v1"
COMMIT = "d715df0c0debe65da805618431e67f6d0fa01c71"
SOURCE = f"https://github.com/Metabolic-Intelligence-Lab/vlm-food-benchmark/tree/{COMMIT}"


def read_csv(name):
    with (RAW / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_labels(source, plain_filename):
    labels = defaultdict(list)
    for row in source:
        filename = row["image"] if plain_filename else Path(row["image"]).name.split("-", 1)[1]
        food, mass = row["food"].strip(), Decimal(row["portion"].strip())
        if not food or not mass.is_finite() or mass <= 0:
            raise ValueError(f"Invalid label in {filename}")
        labels[filename].append((food, mass))
    return labels


def compare_label_releases(flat):
    structured = read_labels(read_csv("structured_food_labels.csv"), False)
    if flat.keys() != structured.keys() or any(Counter(rows) != Counter(structured[key]) for key, rows in flat.items()):
        raise ValueError("Flat and structured label exports disagree")
    tasks = json.loads((RAW / "GroundTruth_GTMensa.json").read_text())
    raw_rows = defaultdict(list)
    for task in tasks:
        filename = Path(task["data"]["image"]).name.split("-", 1)[1]
        for result in task["annotations"][0]["result"]:
            if result["type"] != "textarea":
                raise ValueError("Unexpected spatial annotation in the text ground truth")
            for entry in result["value"]["text"][0].splitlines():
                if not entry.strip():
                    continue
                name, mass = entry.strip().rsplit(":", 1)
                raw_rows[filename].append((name.strip(), Decimal(mass.strip().removesuffix("g").strip())))
    if flat.keys() != raw_rows.keys() or any(Counter(rows) != Counter(raw_rows[key]) for key, rows in flat.items()):
        raise ValueError("Flat and raw Label Studio item labels disagree")


def prepare():
    labels = read_labels(read_csv("labels_flat.csv"), True)
    compare_label_releases(labels)
    group_rows = read_csv("image_participants.csv")
    participants = {row["resized_filename"]: row["participant_id"] for row in group_rows}
    images = {path.name: path for path in (RAW / "images").glob("*.jpg")}
    if len(participants) != len(group_rows) or participants.keys() != labels.keys() or labels.keys() != images.keys():
        raise ValueError("The label and participant indices do not equal the image inventory")

    photos, truth = {}, {}
    weights_by_name = defaultdict(list)
    for name, path in sorted(images.items()):
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        with Image.open(path) as image:
            if image.mode != "RGB" or image.format != "JPEG" or max(image.size) > 748 or image.getexif():
                raise ValueError(f"Source image encoding or EXIF differs: {path.name}")
            width, height = image.size
            image.verify()
        photos[name] = {"image_path": str(path.relative_to(ROOT)), "image_sha256": digest, "width": width,
                        "height": height, "participant_group": participants[name]}
        items = [{"source_item_id": f"{name}/{index:02d}", "name": food, "weight_g": float(mass)}
                 for index, (food, mass) in enumerate(labels[name], start=1)]
        truth[name] = {"image_sha256": digest, "items": items}
        for food, mass in labels[name]:
            weights_by_name[food.casefold()].append((mass, participants[name]))
    if len({photo["image_sha256"] for photo in photos.values()}) != len(photos):
        raise ValueError("Unexpected byte-identical images")
    types = []
    for name, rows in sorted(weights_by_name.items()):
        amounts = {mass for mass, _ in rows}
        groups = {group for _, group in rows}
        types.append({"name": name, "weights_g": sorted(map(float, amounts)), "rows": len(rows), "participant_groups": sorted(groups)})
    return photos, truth, types


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/mensa_vlm_2025_v1")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Choose a new output directory under data/processed")
    if "CC BY 4.0" not in (RAW / "LICENSE-DATA").read_text():
        raise ValueError("Unexpected source license")
    photos, truth, types = prepare()
    args.output.mkdir(parents=True)
    write(args.output / "photos.json", photos)
    write(args.output / "answer_key.json", truth)
    write(args.output / "weight_variation_by_original_name.json", types)
    audit = {"source": SOURCE, "article_doi": "10.3390/nu18213582", "source_license": "CC BY 4.0",
             "photos": len(photos), "weighed_items": sum(len(record["items"]) for record in truth.values()),
             "photos_by_participant": Counter(row["participant_group"] for row in photos.values()),
             "source_name_count_casefolded": len(types),
             "names_with_weight_variation": sum(len(row["weights_g"]) > 1 for row in types),
             "varying_names_with_multiple_participants": sum(len(row["weights_g"]) > 1 and len(row["participant_groups"]) > 1 for row in types),
             "label_exports_checked": ["labels_flat.csv", "structured_food_labels.csv", "GroundTruth_GTMensa.json"],
             "hashes": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.json"))},
             "scope": "Italian canteen. Author-published RGB files are resized and EXIF-stripped. Each dish line provides a named scale weight without an author region. Photographer IDs can define comparison clusters; no independent reweighing was performed."}
    write(args.output / "audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
