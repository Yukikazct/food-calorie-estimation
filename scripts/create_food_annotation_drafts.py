"""Create reviewable drafts from fixed Food-101 validation images, not ground truth.

The source split, exact image hashes and research-use terms are retained.
No records are automatically marked reviewed; no detector is trained.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.annotations import image_identity, validate_annotation
from foodcal.data import file_hash, load_config
from foodcal.web import FoodApp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/food_region_drafts_v1")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    output = ROOT / args.output
    if output.exists() or not output.resolve().is_relative_to((ROOT / "data/processed").resolve()):
        parser.error("Choose a new output directory under data/processed")
    if not 1 <= args.per_class <= 10:
        parser.error("--per-class must be between 1 and 10")
    config = load_config(ROOT / args.config)
    manifest = ROOT / config["data"]["manifest"]
    with manifest.open(newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["split"] == "val" and row["source_split"] == "train"]
    selected = []
    for name in config["classes"]:
        choices = sorted((row for row in rows if row["class_name"] == name), key=lambda row: row["sample_id"])[:args.per_class]
        if len(choices) != args.per_class:
            raise ValueError("Not enough validation sources per class")
        selected.extend(choices)
    app = FoodApp(ROOT / args.config, ROOT / "models/food10/best.pt", args.device)
    output.mkdir(parents=True)
    (output / "annotations").mkdir()
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": "Automatic drafts only; not human ground truth or independent test data",
                "selection": "First lexicographic validation IDs per class; official train only; fixed before inference",
                "sources": selected, "manifest_sha256": file_hash(manifest),
                "classifier_sha256": file_hash(app.checkpoint), "detector": app.detector.metadata}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    index = []
    for number, row in enumerate(selected, 1):
        path = (manifest.parent / row["image_path"]).resolve()
        raw = path.read_bytes()
        identity = image_identity(raw, path.name)
        if identity["sha256"] != row["sha256"]:
            raise ValueError("Source image changed")
        result = app.detect({"image": base64.b64encode(raw).decode()})
        regions, portions = [], []
        for region in result["regions"]:
            identifier = region["id"]
            regions.append({"id": identifier, "polygon": region["polygon"], "class_name": region["detected_class"],
                            "portion_id": identifier, "occlusion": "unknown", "reviewed": False,
                            "ignore": False, "ignore_reason": "", "original": region})
            portions.append({"id": identifier, "class_name": region["detected_class"], "region_ids": [identifier],
                             "grams": None, "nutrition_confirmed": False, "status": "included", "reason": ""})
        document = {"schema_version": 1, "image": identity,
                    "source": {"dataset": "Food-101", "reference": row["sample_id"], "group_id": "food101_" + row["sha256"],
                               "split": "val", "domain": "public",
                               "permission": "Food-101 scientific research use; original image owners retain rights; not a canteen collection"},
                    "review": {"complete": False, "reviewer": "", "reviewed_at": None},
                    "regions": regions, "portions": portions, "model_metadata": result["detector"],
                    "notes": "Automatic draft. Check missed objects, duplicate regions, class, visible boundary, portion grouping and source scene before review. Food-101 class is not a complete multi-object label."}
        document = validate_annotation(document, config["classes"], raw)
        filename = row["sample_id"].replace("/", "_") + ".json"
        (output / "annotations" / filename).write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
        index.append({"sample_id": row["sample_id"], "image_path": str(path), "annotation": "annotations/" + filename,
                      "sha256": row["sha256"], "region_count": len(regions), "status": "draft"})
        print(f"Draft {number}/{len(selected)}: {row['sample_id']} ({len(regions)} regions)", flush=True)
    (output / "index.json").write_text(json.dumps({"completed": True, "draft_count": len(index), "reviewed_count": 0,
                                                 "training_performed": False, "items": index}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
