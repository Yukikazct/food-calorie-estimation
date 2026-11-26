"""Audit the released NutritionVerse-Real v2 photos, scene weights and COCO regions."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest, sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nutritionverse_real_v2"
ZIP = RAW / "nutritionverse-real-v2.zip"
METADATA = RAW / "kaggle_metadata.json"
IMAGE_PREFIX = "nutritionverse-manual/nutritionverse-manual/images/"
SPLITS_MEMBER = "nutritionverse-manual/nutritionverse-manual/updated-manual-dataset-splits.csv"
WEIGHTS_MEMBER = "nutritionverse_dish_metadata3.csv"
COCO_MEMBER = IMAGE_PREFIX + "_annotations.coco.json"
FOOD_NAMES = {
    "costco-california-sushi-roll", "costco-cucumber-sushi-roll", "costco-salad-sushi-roll",
    "costco-shrimp-sushi-roll", "costco-tuna-rice-ball", "crispy-pork-rib", "pork-feet",
    "stack-of-tofu-4pc", "tuna-rice-ball",
}
CENTIGRAM = Decimal("0.01")


def rows(archive, member):
    return csv.DictReader(StringIO(archive.read(member).decode("utf-8-sig")))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def index_unique(records, key):
    output = {record[key]: record for record in records}
    if len(output) != len(records):
        raise ValueError(f"Repeated source key {key}")
    return output


def read_scene_weights(archive):
    output = {}
    for row in rows(archive, WEIGHTS_MEMBER):
        scene = int(row["dish_id"])
        if scene in output:
            raise ValueError(f"Repeated weight table scene {scene}")
        items = []
        for slot in range(1, 8):
            name = row[f"food_item_type_{slot}"]
            raw = row[f"food_weight_g_{slot}"]
            if not name and not raw:
                continue
            grams = Decimal(raw)
            if not name or not grams.is_finite() or grams <= 0:
                raise ValueError(f"Invalid item in scene {scene}, slot {slot}")
            items.append((slot, name, grams.quantize(CENTIGRAM)))
        total = Decimal(row["total_food_weight"])
        if not items or not total.is_finite() or abs(total - sum(item[2] for item in items)) > CENTIGRAM:
            raise ValueError(f"Item mass and total disagree in scene {scene}")
        output[scene] = items
    return output


def prepare_records(archive, scene_weights):
    coco = json.loads(archive.read(COCO_MEMBER))
    images = index_unique(coco["images"], "file_name")
    image_ids = index_unique(coco["images"], "id")
    categories = index_unique(coco["categories"], "id")
    regions = defaultdict(lambda: defaultdict(list))
    for annotation in index_unique(coco["annotations"], "id").values():
        image = image_ids[annotation["image_id"]]
        name = categories[annotation["category_id"]]["name"]
        x, y, width, height = annotation["bbox"]
        if min(x, y) < 0 or min(width, height) <= 0 or not annotation["segmentation"]:
            raise ValueError(f"Invalid region {annotation['id']}")
        if x + width > image["width"] + 1 or y + height > image["height"] + 1:
            raise ValueError(f"Region exceeds image {annotation['id']}")
        regions[image["id"]][name].append(annotation["id"])

    splits = index_unique(list(rows(archive, SPLITS_MEMBER)), "file_name")
    members = {Path(name).name: name for name in archive.namelist()
               if name.startswith(IMAGE_PREFIX) and name.endswith(".jpg")}
    if splits.keys() != members.keys() or not members.keys() <= images.keys():
        raise ValueError("Images, COCO and split tables disagree")
    photos, answers = {}, {}
    for filename, member in sorted(members.items()):
        match = re.fullmatch(r"dish_(\d+)_IMG_\d+_jpeg\.rf\.[0-9a-f]+\.jpg", filename)
        if not match:
            raise ValueError(f"Unexpected file name {filename}")
        scene = int(match[1])
        reference = scene_weights[scene]
        marked = regions[images[filename]["id"]]
        weight_counts = Counter(name for _, name, _ in reference)
        mask_counts = Counter({name: len(ids) for name, ids in marked.items()})
        raw = archive.read(member)
        photo_digest = sha256(raw).hexdigest()
        label_size = images[filename]["width"], images[filename]["height"]
        with Image.open(BytesIO(raw)) as image:
            if image.format != "JPEG" or image.mode != "RGB":
                raise ValueError(f"Unexpected image encoding for {filename}")
            width, height = image.size
            image.verify()
        photos[filename] = {
            "image_sha256": photo_digest, "archive_member": member, "image_bytes": len(raw),
            "width": width, "height": height, "source_split": splits[filename]["category"].lower(),
            "dish_group": f"dish_{scene:03d}",
        }
        groups = []
        for name, count in sorted(weight_counts.items()):
            weighed = [{"source_slot": slot, "weight_g": float(grams)}
                       for slot, item, grams in reference if item == name]
            group = {"name": name, "source_weights": weighed, "weight_g": sum(r["weight_g"] for r in weighed),
                     "region_ids": sorted(marked[name]), "source_weight_count": count}
            groups.append(group)
        answers[filename] = {
            "image_sha256": photo_digest, "named_portions": groups,
            "unmatched_region_names": sorted(mask_counts.keys() - weight_counts.keys()),
            "coco_image_size": label_size, "coco_image_size_matches": (width, height) == label_size,
            "same_names": mask_counts.keys() == weight_counts.keys(),
            "same_names_and_counts": mask_counts == weight_counts,
            "asian_compatible_source_names": sorted(weight_counts.keys() & FOOD_NAMES),
        }
    return photos, answers, sorted(images.keys() - members.keys()), coco["licenses"]


def group_audit(scene_weights, photos, answers):
    scene_photos = defaultdict(list)
    for filename, photo in photos.items():
        scene_photos[photo["dish_group"]].append(filename)
    stage_counts = Counter()
    for names in scene_photos.values():
        source_stages = {photos[name]["source_split"] for name in names}
        if len(source_stages) != 1:
            raise ValueError("A multiview source scene crosses the official split")
        stage_counts.update(source_stages)
    sha_counts = Counter(photo["image_sha256"] for photo in photos.values())
    if len(sha_counts) != len(photos):
        raise ValueError("Source has byte-identical photos. Revise frozen selection before use.")

    portion_groups = defaultdict(set)
    for scene, items in scene_weights.items():
        for _, name, grams in items:
            portion_groups[(name, str(grams))].add(f"dish_{scene:03d}")
    connected = {group: {group} for group in scene_photos}
    reuse_rows = []
    for (name, grams), scenes in sorted(portion_groups.items()):
        present = scenes.intersection(scene_photos)
        linked = set().union(*(connected[group] for group in present))
        for group in linked:
            connected[group] = linked
        reuse_rows.append({"name": name, "weight_g": float(grams), "source_scenes": sorted(scenes),
                           "available_scenes": sorted(present), "available_source_splits": sorted(
                               {photos[scene_photos[scene][0]]["source_split"] for scene in present})})
    components = Counter(tuple(sorted(group)) for group in connected.values())
    candidates = []
    for scene, names in sorted(scene_photos.items()):
        matched = [name for name in names if answers[name]["same_names_and_counts"]
                   and answers[name]["coco_image_size_matches"]
                   and len(answers[name]["named_portions"]) >= 2]
        if matched:
            filename = min(matched, key=lambda name: sha256(f"nutritionverse-v2-reference-view/{name}".encode()).digest())
            candidates.append(filename)
    return candidates, reuse_rows, {
        "source_weight_table_scenes": len(scene_weights), "available_photo_scenes": len(scene_photos),
        "views_per_scene": dict(sorted(Counter(map(len, scene_photos.values())).items())),
        "scenes_per_source_split": stage_counts,
        "distinct_weighted_types": len({name for name, _ in portion_groups}),
        "distinct_type_weight_fingerprints": len(portion_groups),
        "fingerprints_reused_across_weight_table_scenes": sum(len(group) > 1 for group in portion_groups.values()),
        "fingerprints_crossing_source_train_val": sum(len(row["available_source_splits"]) > 1 for row in reuse_rows),
        "possible_reference_reuse_component_sizes_for_available_scenes": sorted(components.values(), reverse=True),
        "two_or_more_asian_compatible_source_names": {
            "photo_count": sum(len(a["asian_compatible_source_names"]) >= 2 for a in answers.values()),
            "scene_count": sum(len(answers[names[0]]["asian_compatible_source_names"]) >= 2 for names in scene_photos.values()),
            "name_and_count_matched_photos": sum(len(a["asian_compatible_source_names"]) >= 2 and
                                                 a["same_names_and_counts"] and a["coco_image_size_matches"]
                                                 for a in answers.values()),
            "name_and_count_matched_scenes": sum(len(answers[filename]["asian_compatible_source_names"]) >= 2
                                                 for filename in candidates),
        },
    }


def compare_prior_sources(photos):
    by_size = defaultdict(set)
    for photo in photos.values():
        by_size[photo["image_bytes"]].add(photo["image_sha256"])
    sources = {
        "DFood-TJ weighed photos": ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos",
        "DFood-TJ paired segmentation photos": ROOT / "data/raw/dfood_tj_v3/seg_nutr_match_v1",
        "FPB research image cache": ROOT / "data/raw/fpb_instance_mass_v2",
        "FPB author validation cache": ROOT / "data/raw/fpb_foodmass_author_val_v1",
    }
    report = {}
    for label, folder in sources.items():
        files = [path for path in folder.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        comparable = [(path, path.stat().st_size) for path in files]
        digest_matches = [str(path.relative_to(ROOT)) for path, size in comparable
                          if size in by_size and digest(path) in by_size[size]]
        report[label] = {"files": len(files), "identical_bytes": digest_matches}
    return report


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/nutritionverse_real_v2_audit_v1")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Choose a new output directory under data/processed")
    metadata = json.loads(METADATA.read_text())
    if metadata["currentVersionNumber"] != 2 or metadata["licenseName"] != "CC BY-NC-SA 4.0":
        raise ValueError("Archive metadata changed")
    with ZipFile(ZIP) as archive:
        weights = read_scene_weights(archive)
        photos, answers, unavailable, embedded_license = prepare_records(archive, weights)
        file_hashes = {member: sha256(archive.read(member)).hexdigest()
                       for member in (WEIGHTS_MEMBER, SPLITS_MEMBER, COCO_MEMBER)}
    candidates, reuse_rows, grouping = group_audit(weights, photos, answers)
    args.output.mkdir(parents=True)
    write_json(args.output / "photos.json", photos)
    write_json(args.output / "answer_key.json", answers)
    write_json(args.output / "fixed_multifood_views.json", {name: photos[name] for name in candidates})
    write_json(args.output / "reference_reuse.json", reuse_rows)
    audit = {
        "source": "https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real/versions/2",
        "article": "https://arxiv.org/abs/2401.08598", "source_archive_sha256": digest(ZIP),
        "source_archive_license": metadata["licenseName"], "coco_embedded_license": embedded_license,
        "source_table_sha256": file_hashes, "photo_count": len(photos),
        "photo_count_by_source_split": Counter(photo["source_split"] for photo in photos.values()),
        "coco_without_source_photo": unavailable, "named_class_aligned_photos": sum(a["same_names"] for a in answers.values()),
        "named_class_and_mask_count_aligned_photos": sum(a["same_names_and_counts"] for a in answers.values()),
        "mismatched_image_and_coco_dimensions": [name for name, answer in answers.items()
                                                  if not answer["coco_image_size_matches"]],
        "fixed_multifood_views": len(candidates), "grouping": grouping,
        "cross_source_exact_byte_audit": compare_prior_sources(photos),
        "output_sha256": {path.name: digest(path) for path in sorted(args.output.glob("*.json"))},
        "limitations": [
            "Multi-angle photos of a single source dish are one unit. Select a single photo per dish by a deterministic hash of its source filename among equal-name/equal-count multifood views.",
            "Weights are keyed by dish and food type. For repeated same-name items, the scoreable target is the combined weight, not assignment of a measured slot to a specific mask.",
            "The archive does not document unique physical portion IDs. Equal food types and masses may be reused, so report a conservative possible-reuse graph and do not call its scenes physically independent.",
            "Asian-compatible names are a descriptive label screen, not a verified cuisine or Chinese mixed-plate designation.",
            "Keep the source split. The released gram targets do not test within-type size variation. No model scores are produced here.",
        ],
    }
    write_json(args.output / "audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
