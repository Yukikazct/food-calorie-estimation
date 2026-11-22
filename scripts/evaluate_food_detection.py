"""Run a frozen local detector on reviewed val/test annotations, then compute box metrics.

Output is new and protocol is saved before inference. Original Food-101 test
images are excluded from this extension's development workflow. No weights or
thresholds are changed. A completed human review is required, never a draft.
"""
import argparse
import base64
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.annotations import validate_annotation, validate_dataset
from foodcal.data import file_hash, load_config
from foodcal.detection_metrics import evaluate_detections
from foodcal.web import FoodApp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--checkpoint", default="models/food10/best.pt")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    output, manifest_path = Path(args.output).resolve(), Path(args.manifest).resolve()
    if output.exists():
        parser.error("Output exists; choose a new output to preserve evidence")
    if not output.is_relative_to((ROOT / "runs").resolve()):
        parser.error("Evaluation artifacts must be stored under runs")
    manifest = json.loads(manifest_path.read_text())
    config = load_config(args.config)
    classes = config["classes"]
    official_path = Path(config["data"]["manifest"])
    if not official_path.is_file() or file_hash(official_path) != manifest.get("food101_manifest_sha256"):
        raise ValueError("Original Food-101 split manifest is missing or changed since annotation preparation")
    with official_path.open(newline="") as source:
        official_splits = {row["sha256"]: row["split"] for row in csv.DictReader(source)}
    if manifest.get("classes") != classes:
        raise ValueError("Manifest classes differ from deployed task")
    all_documents, selected = [], []
    for row in manifest["records"]:
        annotation, image = Path(row["annotation_path"]), Path(row["image_path"])
        if file_hash(annotation) != row["annotation_sha256"] or file_hash(image) != row["image_sha256"]:
            raise ValueError("Annotation or source image changed after manifest preparation")
        doc = validate_annotation(json.loads(annotation.read_text()), classes, image.read_bytes(), require_complete=True)
        if doc["source"] != row["source"]:
            raise ValueError("Manifest source disagrees with annotation")
        if row.get("official_food101_split") != official_splits.get(doc["image"]["sha256"]):
            raise ValueError("Recorded original Food-101 split disagrees with the protected manifest")
        all_documents.append(doc)
        if doc["source"]["split"] == args.split:
            if official_splits.get(doc["image"]["sha256"]) == "test":
                raise ValueError("Keep official Food-101 test outside the detection development extension")
            selected.append((row, doc))
    validate_dataset(all_documents, classes, food101_splits=official_splits)
    if not selected:
        raise ValueError("No reviewed images for the requested split; no score will be generated")
    app = FoodApp(args.config, args.checkpoint, args.device)
    tracked = {"manifest": manifest_path, "original_food101_manifest": official_path,
               "config": Path(args.config), "classifier": Path(args.checkpoint),
               "detector": app.detector.model_dir / "model.safetensors",
               **{name: ROOT / "foodcal" / name for name in
                  ("detection.py", "detection_metrics.py", "annotations.py", "web.py", "regions.py", "model.py")}}
    for index, row in enumerate(manifest["records"]):
        tracked[f"image_{index}"] = Path(row["image_path"])
        tracked[f"annotation_{index}"] = Path(row["annotation_path"])
    hashes = {name: file_hash(path) for name, path in tracked.items()}
    output.mkdir(parents=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": args.split,
                "assets": hashes, "detector": app.detector.metadata,
                "annotation_manifest": str(manifest_path), "image_count": len(selected),
                "selection_policy": "All reviewed records of the fixed split; no result-based selection or tuning",
                "scope": "Visible-region bounding-box evaluation; no mass or calorie ground truth"}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    predictions, calls = {}, []
    for index, (row, doc) in enumerate(selected, 1):
        start = time.perf_counter()
        raw = Path(row["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise RuntimeError("Source image changed before inference")
        result = app.detect({"image": base64.b64encode(raw).decode()})
        calls.append({"sha256": doc["image"]["sha256"], "seconds": time.perf_counter() - start, "result": result})
        predictions[doc["image"]["sha256"]] = [{"class_name": region["detected_class"],
                                                "bbox": region["bbox"], "score": region["detection_score"]}
                                               for region in result["regions"]]
        print(f"Evaluated {index}/{len(selected)}", flush=True)
    if any(file_hash(path) != hashes[name] for name, path in tracked.items()):
        raise RuntimeError("Frozen evaluation assets changed during inference")
    metrics = evaluate_detections([doc for _, doc in selected], predictions, classes)
    report = {"completed": True, "protocol": protocol, "metrics": metrics, "calls": calls,
              "note": "AP uses the saved deployment score threshold and box cap; not official COCO evaluation."}
    (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
