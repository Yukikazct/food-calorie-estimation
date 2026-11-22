"""Validate explicitly reviewed local records and create a frozen source manifest."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.annotations import validate_annotation, validate_dataset
from foodcal.data import file_hash, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="Directory containing exported JSON review records")
    parser.add_argument("--images", required=True, help="Root containing the original images")
    parser.add_argument("--output", required=True, help="New directory under data/processed")
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output already exists; preserve it and choose a new version")
    if not output.is_relative_to((ROOT / "data/processed").resolve()):
        parser.error("Processed manifests must be stored under data/processed")
    config = load_config(args.config)
    official = Path(config["data"]["manifest"])
    if not official.is_file():
        raise ValueError("Original Food-101 manifest is required to enforce source-split protection")
    official_hash = file_hash(official)
    with official.open(newline="") as source:
        source_splits = {row["sha256"]: row["split"] for row in csv.DictReader(source)}
    image_paths = {}
    for path in sorted(Path(args.images).resolve().rglob("*")):
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            image_paths.setdefault(file_hash(path), path)
    documents, rows = [], []
    for path in sorted(Path(args.annotations).resolve().glob("*.json")):
        document = validate_annotation(json.loads(path.read_text()), config["classes"], require_complete=True)
        sha = document["image"]["sha256"]
        image = image_paths.get(sha)
        if image is None:
            raise ValueError(f"No original image with the recorded SHA-256: {path.name}")
        document = validate_annotation(document, config["classes"], image.read_bytes(), require_complete=True)
        documents.append(document)
        rows.append({"annotation_path": str(path), "annotation_sha256": file_hash(path),
                     "image_path": str(image), "image_sha256": sha, "source": document["source"],
                     "official_food101_split": source_splits.get(sha)})
    validate_dataset(documents, config["classes"], food101_splits=source_splits)
    if file_hash(official) != official_hash:
        raise RuntimeError("Original split manifest changed during preparation")
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "classes": config["classes"], "records": rows,
                "policy": "All records explicitly reviewed; immutable original split; image and scene-group disjoint",
                "food101_manifest_sha256": official_hash}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output), "reviewed_images": len(rows), "training_performed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
