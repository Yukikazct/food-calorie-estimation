"""Freeze untouched DishSeg train-range photos for a geometry-only comparison."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from prepare_dish_tofu_audit import freeze_numeric
from prepare_dishseg_overlap import fresh_validation
from prepare_dishseg_pilot import ANNOTATIONS_SHA, ROOT, SOURCE, digest_file, write_json
from train_dishseg_pilot import DATA, validate_data


OFFSETS = (268435456, 1342177280, 1879048192, 2415919104, 3489660928, 4026531840, 4563402752, 5905580032)
TOFU_AUDIT = ROOT / "data/processed/dish_tofu_audit_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/dish_localizer_audit_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new directory under data/processed")
    pilot, history = validate_data()
    previous = json.loads((TOFU_AUDIT / "protocol.json").read_text())
    if previous["base_manifest_sha256"] != pilot["manifest_sha256"]:
        raise ValueError("Base pilot and tofu audit disagree")
    earlier = {**previous["prior_manifests"], **{f"{TOFU_AUDIT.name}/{name}.json": info["sha256"]
                                                for name, info in previous["strata"].items()}}
    for name, expected in earlier.items():
        path = DATA.parent / name
        if digest_file(path) != expected:
            raise ValueError(f"Prior evaluation manifest changed: {name}")
        history.extend(json.loads(path.read_text()))
    annotation_path = SOURCE / "instances_train.json"
    if digest_file(annotation_path) != ANNOTATIONS_SHA:
        raise ValueError("Source train annotations changed")
    source = json.loads(annotation_path.read_text())
    meta = {item["id"]: item for item in source["images"]}
    official_train = set((SOURCE / "split_train.txt").read_text().splitlines())
    official_test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if {item["file_name"] for item in meta.values()} != official_train or official_train & official_test:
        raise ValueError("Official splits changed")
    entries = defaultdict(list)
    for item in source["annotations"]:
        entries[item["image_id"]].append(item)
    names = {item["id"]: item["name"] for item in source["categories"]}
    labels = pilot["labels"]
    output.mkdir()
    prefix, ranges = fresh_validation(output, history, meta, entries, names, labels, OFFSETS)
    numeric, numeric_ranges = freeze_numeric(output, history + prefix, meta, entries, names, labels, OFFSETS)
    if not prefix or not numeric or ranges != numeric_ranges:
        raise ValueError("Empty or inconsistent audit strata")
    strata = {"prefixed": prefix, "numeric": numeric}
    for name, rows in strata.items():
        write_json(output / f"{name}.json", rows)
    write_json(output / "protocol.json", {
        "base_manifest_sha256": pilot["manifest_sha256"], "prior_manifests": earlier, "labels": labels,
        "annotation_sha256": ANNOTATIONS_SHA, "ranges": ranges, "preparation_script_sha256": digest_file(Path(__file__)),
        "strata": {name: {"photos": len(rows), "sha256": digest_file(output / f"{name}.json"),
                          "classes": Counter(item["source_label"] for row in rows for item in row["objects"])}
                   for name, rows in strata.items()},
        "scope": "Previously unused official train photos; prefix is only a source proxy; no official test scores",
    })
    print(f"Audit frozen: {len(prefix)} prefixed and {len(numeric)} numeric photos", flush=True)


if __name__ == "__main__":
    main()
