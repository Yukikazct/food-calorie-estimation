"""Freeze new real tray photos for a one-shot crop-classifier audit."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from prepare_dishseg_overlap import fresh_validation
from prepare_dishseg_pilot import ANNOTATIONS_SHA, ROOT, SOURCE, digest_file, write_json
from train_dishseg_pilot import validate_data


OFFSETS = (1073741824, 3221225472, 5368709120, 7516192768)
EARLIER = ROOT / "data/processed/dishseg_overlap_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dish_crop_audit_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    pilot, prior = validate_data()
    earlier_path = EARLIER / "validation.json"
    earlier = json.loads((EARLIER / "protocol.json").read_text())
    if (earlier["base_manifest_sha256"] != pilot["manifest_sha256"]
            or digest_file(earlier_path) != earlier["validation_sha256"]):
        raise ValueError("Earlier development manifest changed")
    exclusions = prior + json.loads(earlier_path.read_text())
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source training annotations changed")
    source = json.loads(annotation_path.read_text())
    meta = {row["id"]: row for row in source["images"]}
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if {row["file_name"] for row in meta.values()} != official_train or official_train & official_test:
        raise ValueError("Official split mismatch")
    entries = defaultdict(list)
    for item in source["annotations"]:
        entries[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in source["categories"]}
    output.mkdir()
    rows, ranges = fresh_validation(output, exclusions, meta, entries, names, pilot["labels"], OFFSETS)
    if not rows or {row["group"] for row in rows} & set(pilot["train_groups"]):
        raise ValueError("No new grouped audit photos, or a train group was reused")
    manifest = output / "validation.json"
    write_json(manifest, rows)
    write_json(output / "protocol.json", {
        "labels": pilot["labels"], "base_manifest_sha256": pilot["manifest_sha256"],
        "earlier_development_sha256": earlier["validation_sha256"],
        "annotation_sha256": ANNOTATIONS_SHA, "source_ranges": ranges, "manifest_sha256": digest_file(manifest),
        "preparation_script_sha256": digest_file(Path(__file__)), "photos": len(rows),
        "groups": Counter(row["group"] for row in rows),
        "objects": Counter(item["source_label"] for row in rows for item in row["objects"]),
        "scope": "new images, same held-out filename prefixes; official test excluded; SHA-256 and dHash <=5 excluded",
    })
    print(f"Froze {len(rows)} new real photos in {output}", flush=True)


if __name__ == "__main__":
    main()
