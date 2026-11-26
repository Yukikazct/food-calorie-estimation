"""Freeze LeFood-Set's rice plate pairs and weighings from the official release."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps

from prepare_chinese_portions import excel_rows


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/lefood_set_v1"
WORKBOOK = "data_original.xlsx"


def file_id(record):
    return record["content_details"]["sha256_hash"]


def read_release():
    source = json.loads((RAW / "source.json").read_text())
    if source["version"] != 1 or source["data_licence"]["short_name"] != "CC BY 4.0":
        raise ValueError("Unrecognized LeFood-Set version or data license")
    files = {row["filename"]: row for row in source["files"]}
    work = (RAW / WORKBOOK).read_bytes()
    if len(files) != len(source["files"]) or sha256(work).hexdigest() != file_id(files[WORKBOOK]):
        raise ValueError("The workbook or public file index differs from the registered release")
    header, *records = excel_rows(work)
    if [header[key] for key in "ABCDEFG"] != ["ID", "Name of the food", "Image Before Eaten",
                                                 "Weight Before Eaten (g)", "Image After Eaten",
                                                 "Weight After Eaten (g)", "Visual Estimation by Observer (1-7)"]:
        raise ValueError("Unexpected source weight columns")
    joined = [row for row in records if row.get("C") in files and row.get("E") in files]
    before = {row["C"] for row in joined}
    after = {row["E"] for row in joined}
    if len(before) != len(joined) or len(after) != len(joined) or before & after or before | after != files.keys() - {WORKBOOK}:
        raise ValueError("The downloaded release does not contain exactly one file for each paired side")
    return source, files, joined, len(records)


def verify_photo(filename, registration):
    path = RAW / "images" / filename
    payload = path.read_bytes()
    sha = sha256(payload).hexdigest()
    if len(payload) != registration["size"] or sha != file_id(registration):
        raise ValueError(f"Downloaded original bytes differ: {filename}")
    with Image.open(path) as image:
        if image.format != "JPEG" or image.mode != "RGB":
            raise ValueError(f"Unexpected photo encoding: {filename}")
        normalized = ImageOps.exif_transpose(image)
        width, height = normalized.size
        rgb_sha = sha256(f"{width}x{height}/RGB/".encode() + normalized.tobytes()).hexdigest()
    return {"image_path": str(path.relative_to(ROOT)), "image_sha256": sha, "exif_oriented_rgb_sha256": rgb_sha,
            "width": width, "height": height, "source_file_id": registration["id"]}


def prepare_rice(files, records):
    pairs, answers = {}, {}
    seen_photo_hashes = set()
    for row in records:
        if row["B"] != "Nasi":
            continue
        pair_id = f"nasi_{int(row['A']):04d}"
        before = verify_photo(row["C"], files[row["C"]])
        after = verify_photo(row["E"], files[row["E"]])
        photo_hashes = {photo["exif_oriented_rgb_sha256"] for photo in (before, after)}
        if pair_id in pairs or len(photo_hashes) != 2 or photo_hashes & seen_photo_hashes:
            raise ValueError(f"A paired entity repeats a source photo: {pair_id}")
        seen_photo_hashes.update(photo_hashes)
        before_g = Decimal(row["D"])
        after_g = Decimal(row["F"])
        if not before_g.is_finite() or not after_g.is_finite() or before_g <= 0 or after_g < 0:
            raise ValueError(f"Invalid measured portion values in {pair_id}")
        pairs[pair_id] = {"physical_pair_group": pair_id, "served": before, "leftover": after}
        answers[pair_id] = {"source_name": row["B"], "served_weight_g": float(before_g), "leftover_weight_g": float(after_g),
                            "observer_leftover_level": int(row["G"]), "served_sha256": before["image_sha256"],
                            "leftover_sha256": after["image_sha256"], "nonnegative_depletion": before_g >= after_g}
    return pairs, answers


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/lefood_rice_pairs_v1")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Choose a new output directory under data/processed")
    source, files, records, workbook_count = read_release()
    pairs, answers = prepare_rice(files, records)
    args.output.mkdir(parents=True)
    write(args.output / "photos.json", pairs)
    write(args.output / "answer_key.json", answers)
    served_weights = [row["served_weight_g"] for row in answers.values()]
    stats = {"dataset_doi": source["doi"]["id"], "article_doi": "10.1371/journal.pone.0320426",
             "source_license": source["data_licence"]["short_name"], "workbook_sha256": file_id(files[WORKBOOK]),
             "workbook_records": workbook_count, "paired_records_with_both_public_images": len(records),
             "matched_class_count": len({row["B"] for row in records}), "rice_served_paired_records": len(pairs),
             "rice_photo_count": 2 * len(pairs), "served_grams_min": min(served_weights), "served_grams_max": max(served_weights),
             "distinct_served_weights": len(set(served_weights)), "zero_leftover": sum(row["leftover_weight_g"] == 0 for row in answers.values()),
             "observer_level_seven_leftover_weights": Counter(row["leftover_weight_g"] for row in answers.values() if row["observer_leftover_level"] == 7),
             "rice_pairs_with_leftover_higher_than_served": sum(not row["nonnegative_depletion"] for row in answers.values()),
             "output_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(args.output.glob("*.json"))},
             "scope": "Single-course Indonesian hospital white rice. Group each two JPEG files by one source workbook row. No stable participant ID or author masks. The paper specifies a 2 cm grid, Nikon D3200 and a controlled tripod setup. Source calls the scale labels food weights; empty images often have 0 g, but numeric container tare and per-record zeroing are not documented."}
    write(args.output / "audit.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
