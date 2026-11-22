"""Audit local automatic food detection on fixed validation-only examples.

Reuse the ten existing synthetic scenes without supplying their manual regions.
Source-class presence is a diagnostic, not box ground truth, mAP or independent
accuracy. The real waffle/ice-cream example was already used during development,
including selection of the 0.30 detector threshold.
"""

import argparse
import base64
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageOps

from foodcal.data import file_hash, load_config
from foodcal.detection import FoodDetector
from foodcal.web import FoodApp


REAL_SAMPLE = "waffles/1043451"
REAL_REFERENCE_CLASSES = ["waffles", "ice_cream"]
COLORS = ["#20e37b", "#00d5ff", "#ffcf33", "#ff6da5", "#ae91ff"]


def relative(path):
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def payload_for(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    # No polygons, labels, source positions or boxes are passed to the model.
    return {"image": base64.b64encode(buffer.getvalue()).decode("ascii")}


def presence(result, reference_classes):
    detected = [region["detected_class"] for region in result["regions"]]
    return {
        "reference_classes": reference_classes,
        "detected_classes_with_instances": detected,
        "source_class_presence": {name: name in detected for name in reference_classes},
        "missing_source_classes": [name for name in reference_classes if name not in detected],
        "additional_classes": sorted(set(detected) - set(reference_classes)),
        "interpretation": "Additional classes are unverified predictions, not proven false positives; source labels are not exhaustive scene annotations.",
    }


def annotate(image, result):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for index, region in enumerate(result["regions"]):
        left, top, right, bottom = region["bbox"]
        box = (round(left * (image.width - 1)), round(top * (image.height - 1)),
               round(right * (image.width - 1)), round(bottom * (image.height - 1)))
        color = COLORS[index % len(COLORS)]
        draw.rectangle(box, outline=color, width=3)
        label = f"{region['id']} {region['detected_class']} {region['detection_score']:.3f}"
        x, y = box[0], max(0, box[1] - 14)
        label_box = draw.textbbox((x, y), label)
        draw.rectangle(label_box, fill="black")
        draw.text((x, y), label, fill=color)
    if not result["regions"]:
        draw.rectangle((0, 0, 115, 18), fill="black")
        draw.text((4, 2), "No food detected", fill="white")
    return annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--checkpoint", default="models/food10/best.pt")
    parser.add_argument("--detector-model", default="models/grounding-dino-tiny")
    parser.add_argument("--source", default="runs/overlap_validation")
    parser.add_argument("--output", default="runs/automatic_food_validation")
    parser.add_argument("--device", default="mps", help="Original classifier device; detector stays on CPU")
    args = parser.parse_args()
    output, source = ROOT / args.output, ROOT / args.source
    if output.exists():
        parser.error("Output already exists; choose a new --output to preserve evidence")
    config_path, checkpoint = ROOT / args.config, ROOT / args.checkpoint
    detector_dir = ROOT / args.detector_model
    config = load_config(config_path)
    manifest = ROOT / config["data"]["manifest"]
    source_protocol_path, source_report_path = source / "protocol.json", source / "verification.json"
    source_protocol = json.loads(source_protocol_path.read_text())
    source_report = json.loads(source_report_path.read_text())
    if not source_report.get("completed") or len(source_report.get("scenes", [])) != 10:
        raise ValueError("Expected ten completed, fixed source scenes")
    if source_report["protocol"] != source_protocol:
        raise ValueError("Source protocol and report differ")
    with manifest.open(newline="", encoding="utf-8") as handle:
        # Metadata for all splits is read only to look up the selected sources;
        # every image access below must pass the validation/train check.
        manifest_rows = {row["sample_id"]: row for row in csv.DictReader(handle)}

    def verify_source(record):
        current = manifest_rows[record["sample_id"]]
        if current != record or current["split"] != "val" or current["source_split"] != "train":
            raise ValueError(f"Source is not the recorded validation image: {record['sample_id']}")
        path = (manifest.parent / current["image_path"]).resolve()
        if file_hash(path) != current["sha256"]:
            raise ValueError(f"Source image hash mismatch: {current['sample_id']}")
        return path

    scenes = []
    for index, scene in enumerate(source_report["scenes"], 1):
        image_path = (source / scene["image"]).resolve()
        if not image_path.is_relative_to(source.resolve()) or file_hash(image_path) != scene["image_sha256"]:
            raise ValueError("Synthetic scene path or hash mismatch")
        sources = [region["source"] for region in scene["regions"]]
        if len(sources) != 2:
            raise ValueError("Each fixed synthetic scene must have two recorded sources")
        for record in sources:
            verify_source(record)
        scenes.append({"scene_id": f"scene_{index:02d}", "image": relative(image_path),
                       "image_sha256": scene["image_sha256"], "sources": sources,
                       "reference_classes": [record["class_name"] for record in sources]})
    real_source = source_report["real_example"]["source"]
    if real_source["sample_id"] != REAL_SAMPLE:
        raise ValueError("The fixed real development example changed")
    real_path = verify_source(real_source)
    detector = FoodDetector(detector_dir, device="cpu")
    if not detector.available:
        raise RuntimeError("Download and verify the local detector assets first")
    tracked = {"config": config_path, "manifest": manifest, "classifier": checkpoint,
               "source_protocol": source_protocol_path, "source_verification": source_report_path,
               "script": Path(__file__), "detection_code": ROOT / "foodcal/detection.py",
               "web_code": ROOT / "foodcal/web.py", "region_code": ROOT / "foodcal/regions.py",
               "classifier_code": ROOT / "foodcal/model.py"}
    for path in sorted(detector_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            tracked[f"detector/{path.name}"] = path
    hashes = {name: file_hash(path) for name, path in tracked.items()}
    for name, old_key in (("classifier", "checkpoint_sha256"), ("manifest", "manifest_sha256"), ("config", "config_sha256")):
        if hashes[name] != source_protocol[old_key]:
            raise ValueError(f"Fixed {name} differs from the original overlap scene protocol")
    provenance = json.loads((detector_dir / "provenance.json").read_text())
    expected_weights = next(row["upstream_digest"] for row in provenance["files"] if row["file"] == "model.safetensors")
    if hashes["detector/model.safetensors"] != expected_weights:
        raise ValueError("Detector weights do not match their pinned upstream digest")
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Fixed validation-source engineering audit, not independent object-detection accuracy",
        "input_contract": {"keys": ["image"], "manual_polygons_supplied": False, "source_labels_supplied": False},
        "scene_selection": "All ten scenes in the existing overlap validation report, in original order; no result-based filtering",
        "source_protocol": relative(source_protocol_path), "source_geometry": source_protocol["geometry"],
        "source_selection": source_protocol["source_selection"], "scenes": scenes,
        "real_example": {"source": real_source, "image": relative(real_path),
                         "reference_classes": REAL_REFERENCE_CLASSES,
                         "development_use": "This image was already inspected during development and used to choose the 0.30 threshold; it is not an independent evaluation image.",
                         "annotation_scope": "waffles and ice_cream are manual visual reference labels only; Food-101 provides only waffles, without instance boxes. Fruit and cream are outside this two-class illustration."},
        "detector": detector.metadata, "detector_provenance": provenance,
        "classifier_checkpoint": relative(checkpoint), "classifier_device_requested": args.device,
        "assets_and_code": {name: {"path": relative(tracked[name]), "sha256": digest} for name, digest in hashes.items()},
        "timing_scope": "FoodApp.detect includes image decoding, automatic CPU detection, crop classification and result conversion. First call includes lazy detector loading. No warm-up inference or manual-region input.",
        "interpretation": "Source-class presence is diagnostic only. Synthetic source labels do not locate objects or exhaustively annotate foods. No mAP, localization accuracy, classifier accuracy improvement or generalization claim is computed. Fully hidden food cannot be recovered; no mass is inferred.",
        "selection_policy": "Save this protocol before any inference; keep the model, threshold and code fixed through this run.",
    }
    output.mkdir(parents=True)
    (output / "annotated").mkdir()
    write_json(output / "protocol.json", protocol)
    load_started = time.perf_counter()
    app = FoodApp(config_path, checkpoint, args.device, detector=detector)
    classifier_load_seconds = time.perf_counter() - load_started
    results = []
    sheet = Image.new("RGB", (5 * 256, 2 * 292), "white")
    sheet_draw = ImageDraw.Draw(sheet)
    for index, scene in enumerate(scenes):
        image = read_rgb(ROOT / scene["image"])
        payload = payload_for(image)
        started = time.perf_counter()
        result = app.detect(payload)
        elapsed = time.perf_counter() - started
        annotation_path = output / "annotated" / f"{scene['scene_id']}.png"
        annotated = annotate(image, result)
        annotated.save(annotation_path)
        row = {**scene, "elapsed_seconds": elapsed, "includes_detector_load": index == 0,
               "result": result, "presence": presence(result, scene["reference_classes"]),
               "annotated_image": relative(annotation_path), "annotated_sha256": file_hash(annotation_path)}
        results.append(row)
        x, y = index % 5 * 256, index // 5 * 292
        sheet.paste(ImageOps.contain(annotated, (256, 256)), (x, y))
        sheet_draw.text((x + 3, y + 258), scene["scene_id"], fill="black")
        sheet_draw.text((x + 3, y + 274), f"{len(result['regions'])} boxes / {elapsed:.2f}s", fill="black")
        write_json(output / f"{scene['scene_id']}.json", row)
        print(json.dumps({"scene": scene["scene_id"], "seconds": round(elapsed, 3),
                          "detected": row["presence"]["detected_classes_with_instances"],
                          "missing": row["presence"]["missing_source_classes"],
                          "additional": row["presence"]["additional_classes"]}, ensure_ascii=False), flush=True)
    sheet.save(output / "synthetic_scenes.png")
    image = read_rgb(real_path)
    payload = payload_for(image)
    started = time.perf_counter()
    real_result = app.detect(payload)
    real_elapsed = time.perf_counter() - started
    real_annotated = output / "annotated" / "real_waffles_1043451.png"
    annotate(image, real_result).save(real_annotated)
    real_example = {**protocol["real_example"], "elapsed_seconds": real_elapsed,
                    "includes_detector_load": False, "result": real_result,
                    "presence": presence(real_result, REAL_REFERENCE_CLASSES),
                    "annotated_image": relative(real_annotated), "annotated_sha256": file_hash(real_annotated)}
    for name, path in tracked.items():
        if file_hash(path) != hashes[name]:
            raise RuntimeError(f"Frozen asset or code changed during verification: {name}")
    for scene in scenes:
        if file_hash(ROOT / scene["image"]) != scene["image_sha256"]:
            raise RuntimeError("A synthetic input image changed during verification")
        for record in scene["sources"]:
            verify_source(record)
    verify_source(real_source)
    summary = {
        "synthetic_scene_count": len(results), "source_class_checks": sum(len(scene["reference_classes"]) for scene in results),
        "source_class_presence_hits": sum(sum(scene["presence"]["source_class_presence"].values()) for scene in results),
        "all_source_classes_present_scenes": sum(not scene["presence"]["missing_source_classes"] for scene in results),
        "scenes_with_missing_source_classes": sum(bool(scene["presence"]["missing_source_classes"]) for scene in results),
        "scenes_with_additional_classes": sum(bool(scene["presence"]["additional_classes"]) for scene in results),
        "detected_box_count": sum(len(scene["result"]["regions"]) for scene in results),
        "classifier_load_seconds": classifier_load_seconds,
        "first_call_seconds_including_detector_load": results[0]["elapsed_seconds"],
        "subsequent_synthetic_call_mean_seconds": statistics.mean(scene["elapsed_seconds"] for scene in results[1:]),
        "real_development_example_presence": real_example["presence"],
    }
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(), "completed": True,
              "protocol": protocol, "protocol_sha256": file_hash(output / "protocol.json"),
              "classifier_device": str(app.device), "detector_device": str(detector.device),
              "summary": summary, "scenes": results, "real_example": real_example,
              "interpretation": protocol["interpretation"]}
    write_json(output / "verification.json", report)
    print(json.dumps({"output": relative(output), "summary": summary, "completed": True}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
