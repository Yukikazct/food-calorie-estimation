"""Fixed synthetic occlusion check using validation images and the frozen model.

This is a supplementary engineering check, not real multi-food accuracy. It
does not train, select a checkpoint, or read official test images.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageOps

from foodcal.data import file_hash, load_config
from foodcal.web import FoodApp


REAR = [[0, 0], [1, 0], [1, .25], [.5, .25], [.5, .75], [1, .75], [1, 1], [0, 1]]
FRONT = [[.5, .25], [1, .25], [1, .75], [.5, .75]]
REAL_SAMPLE = "waffles/1043451"
REAL_REGIONS = [
    {"id": "waffle", "polygon": [[.72, .48], [.98, .42], [.995, .85], [.81, .89], [.71, .72], [.68, .55]]},
    {"id": "icecream", "polygon": [[.28, .23], [.52, .20], [.62, .28], [.65, .42], [.58, .55], [.44, .60], [.28, .53], [.23, .39]]},
]


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--checkpoint", default="models/food10/best.pt")
    parser.add_argument("--output", default="runs/overlap_validation")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = load_config(config_path)
    manifest = ROOT / config["data"]["manifest"]
    checkpoint = ROOT / args.checkpoint
    output = ROOT / args.output
    if output.exists():
        parser.error("Output already exists; choose a new --output to preserve evidence")
    checkpoint_hash, manifest_hash = file_hash(checkpoint), file_hash(manifest)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "val"]
    selected = {}
    for name in config["classes"]:
        selected[name] = sorted((r for r in rows if r["class_name"] == name), key=lambda r: r["sample_id"])[:2]
        if len(selected[name]) != 2:
            raise ValueError("Need two validation sources per class")
        for row in selected[name]:
            if row["source_split"] != "train" or file_hash(manifest.parent / row["image_path"]) != row["sha256"]:
                raise ValueError("Source split or image hash mismatch")
    output.mkdir(parents=True)
    (output / "scenes").mkdir()
    protocol = {
        "source_selection": "First two validation IDs per class, sorted lexicographically; official train only",
        "pairing": "Each class first source is rear; next class second source is front, cyclic config order",
        "geometry": "512x512 rear, 256x256 front at (256,128), exactly 25% rear canvas occluded",
        "regions": [{"id": "rear", "polygon": REAR}, {"id": "front", "polygon": FRONT}],
        "selection_policy": "Fixed before inference; no scene, crop or checkpoint selection using predictions",
        "checkpoint_sha256": checkpoint_hash, "manifest_sha256": manifest_hash,
        "config_sha256": file_hash(config_path), "script_sha256": file_hash(Path(__file__)),
        "region_code_sha256": file_hash(ROOT / "foodcal/regions.py"),
        "web_code_sha256": file_hash(ROOT / "foodcal/web.py"),
        "scope": "Synthetic validation-image composites; source labels are not pixel annotations. No real overlap accuracy claim.",
        "real_example": {"sample_id": REAL_SAMPLE, "regions": REAL_REGIONS,
                         "selection": "Visual review of first eight validation waffles IDs; first clear waffle plus ice cream scene, selected before ROI inference",
                         "labels": ["waffles", "ice_cream"],
                         "annotation_scope": "Illustrative manual visual labels only. Food-101 labels this image waffles; it provides no ice cream or polygon annotation. Fruit and cream are excluded from the two-item calorie example."},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    app = FoodApp(config_path, checkpoint, args.device)
    scenes = []
    counts = {"whole_top1_source_hits": 0, "region_top1_source_hits": 0, "region_top3_source_hits": 0,
              "both_regions_top1_correct_scenes": 0}
    sheet = Image.new("RGB", (5 * 256, 2 * 304), "white")
    draw = ImageDraw.Draw(sheet)
    for index, name in enumerate(config["classes"]):
        next_name = config["classes"][(index + 1) % len(config["classes"])]
        sources = [selected[name][0], selected[next_name][1]]
        images = []
        for row, size in zip(sources, (512, 256)):
            with Image.open(manifest.parent / row["image_path"]) as original:
                images.append(ImageOps.fit(ImageOps.exif_transpose(original).convert("RGB"), (size, size), Image.Resampling.BILINEAR))
        scene = images[0].copy()
        scene.paste(images[1], (256, 128))
        scene_path = output / "scenes" / f"scene_{index + 1:02d}.png"
        scene.save(scene_path)
        payload = {"image": encoded(scene)}
        whole = app.predict(payload)
        regions = app.predict({**payload, "regions": protocol["regions"]})
        hits = []
        evidence_regions = []
        for region, row in zip(regions["regions"], sources):
            top1 = region["predictions"][0]["class_name"] == row["class_name"]
            top3 = row["class_name"] in [p["class_name"] for p in region["predictions"]]
            counts["whole_top1_source_hits"] += whole["predictions"][0]["class_name"] == row["class_name"]
            counts["region_top1_source_hits"] += top1
            counts["region_top3_source_hits"] += top3
            hits.append(top1)
            evidence_regions.append({**region, "source": row, "source_top1_hit": top1, "source_top3_hit": top3})
        counts["both_regions_top1_correct_scenes"] += all(hits)
        scenes.append({"image": str(scene_path.relative_to(output)), "image_sha256": file_hash(scene_path),
                       "whole": whole, "regions": evidence_regions, "warnings": regions.get("warnings", [])})
        x, y = (index % 5) * 256, (index // 5) * 304
        sheet.paste(scene.resize((256, 256)), (x, y))
        draw.text((x + 4, y + 259), f"{index + 1}: {name}", fill="black")
        draw.text((x + 4, y + 279), f"+ {next_name}", fill="black")
    sheet.save(output / "scenes.png")
    row = next(row for row in rows if row["sample_id"] == REAL_SAMPLE)
    source = manifest.parent / row["image_path"]
    if row["source_split"] != "train" or file_hash(source) != row["sha256"]:
        raise ValueError("Real example source mismatch")
    with Image.open(source) as original:
        real_image = ImageOps.exif_transpose(original).convert("RGB")
    real_payload = {"image": encoded(real_image)}
    real_example = {"source": row, "protocol": protocol["real_example"],
                    "whole": app.predict(real_payload),
                    "regional": app.predict({**real_payload, "regions": REAL_REGIONS})}
    annotated = real_image.copy()
    annotation = ImageDraw.Draw(annotated)
    for region, color in zip(REAL_REGIONS, ("lime", "cyan")):
        points = [(round(x * (annotated.width - 1)), round(y * (annotated.height - 1))) for x, y in region["polygon"]]
        annotation.line(points + points[:1], fill=color, width=3)
        annotation.text(points[0], region["id"], fill=color, stroke_fill="black", stroke_width=1)
    annotated.save(output / "real_example_regions.png")
    if file_hash(checkpoint) != checkpoint_hash or file_hash(manifest) != manifest_hash:
        raise RuntimeError("Frozen model or manifest changed during verification")
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
              "device": str(app.device), "scene_count": len(scenes), "source_region_count": 2 * len(scenes),
              "counts": counts, "scenes": scenes, "real_example": real_example, "completed": True,
              "interpretation": "Source-label hits on fixed synthetic composites only. Whole top1 can cover at most one source per scene; region predictions get two user-supplied polygons. These are different tasks, not a fair classifier accuracy comparison. Manual confirmation remains required; fully hidden food cannot be recovered."}
    (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
                      "counts": counts, "scene_count": len(scenes), "source_region_count": 2 * len(scenes),
                      "scope": protocol["scope"], "completed": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
