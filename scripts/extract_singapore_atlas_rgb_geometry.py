"""Extract automatic, weight-blind plate and food geometry from non-reserved atlas JPGs."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/singapore_food_atlas_series_v1/photos.json"
IMAGE_DIR = ROOT / "data/raw/singapore_food_atlas_v1/series_images"
OUT = ROOT / "runs/singapore_atlas_rgb_geometry_v1"
MODEL = ROOT / "models/fastsam/FastSAM-s.pt"
MODEL_SHA256 = "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"
HOLDOUT_PREFIX = "sg-atlas-rgb-scale-v1/"
HOLDOUT_GROUPS = 14
PREDICT_OPTIONS = {"imgsz": 640, "conf": .4, "iou": .9, "retina_masks": True, "verbose": False, "save": False}


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def plan(source):
    manifest = json.loads(source)
    groups = sorted({row["series_group"] for row in manifest.values()}, key=lambda g: digest((HOLDOUT_PREFIX + g).encode()))
    held = set(groups[:HOLDOUT_GROUPS])
    selected = {key: {field: row[field] for field in ("image_path", "image_sha256", "width", "height")}
                for key, row in manifest.items() if row["series_group"] not in held}
    if len(groups) != 67 or len(manifest) != 210 or len(selected) != 166:
        raise ValueError("Unexpected atlas manifest or reserve size")
    if len({row["image_sha256"] for row in selected.values()}) != len(selected):
        raise ValueError("Unexpected repeated selected image")
    return sorted(selected.items(), key=lambda pair: pair[1]["image_sha256"]), len(groups), len(manifest)


def open_photo(key, row):
    path = ROOT / row["image_path"]
    if path.resolve().parent != IMAGE_DIR.resolve() or path.name != key + ".jpg" or not re.fullmatch(r"FA\d+-P\d+", key):
        raise ValueError(f"Unexpected JPEG path for {key}")
    raw = path.read_bytes()
    if digest(raw) != row["image_sha256"]:
        raise ValueError(f"Image digest differs for {key}")
    with Image.open(BytesIO(raw)) as img:
        if img.format != "JPEG" or img.size != (row["width"], row["height"]):
            raise ValueError(f"Unexpected source image for {key}")
        return img.convert("RGB")


def bbox(mask):
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    return [x, y, x + w, y + h]


def choose_plate(masks, boxes, width, height):
    candidates = []
    for index, (mask, (x1, y1, x2, y2)) in enumerate(zip(masks, boxes, strict=True)):
        span_x, span_y = (x2 - x1) / width, (y2 - y1) / height
        center_x, center_y = (x2 + x1) / (2 * width), (y2 + y1) / (2 * height)
        area = mask.mean()
        if not (.72 <= span_x <= 1 and .47 <= span_y <= .96 and .41 <= center_x <= .59
                and .44 <= center_y <= .67 and .21 <= area <= .79 and y1 > 1 and y2 < height - 1):
            continue
        contours, _ = cv2.findContours(mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            continue
        ellipse = cv2.fitEllipse(contour)
        fitted = np.zeros(mask.shape, dtype=np.uint8)
        cv2.ellipse(fitted, ellipse, 1, thickness=-1)
        silhouette = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(silhouette, [contour], -1, 1, thickness=-1)
        ellipse_overlap = np.count_nonzero(fitted & silhouette) / np.count_nonzero(fitted | silhouette)
        if ellipse_overlap >= .83:
            rank = .55 * span_x + .45 * ellipse_overlap
            candidates.append((rank, -index, silhouette.astype(bool), ellipse))
    return max(candidates, key=lambda candidate: candidate[:2])[2:] if candidates else (None, None)


def food_support(rgb, plate, ellipse):
    height, width = rgb.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    if ellipse is None:
        cx, cy, rx, ry = .50 * width, .53 * height, .45 * width, .38 * height
    else:
        x1, y1, x2, y2 = bbox(plate)
        cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
    radius_sq = np.square((xx - cx) / rx) + np.square((yy - cy) / ry)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    rim = lab[(radius_sq >= .69 ** 2) & (radius_sq <= .87 ** 2)]
    lightness, a, b = np.median(rim, axis=0)
    chroma = np.hypot(lab[:, :, 1] - a, lab[:, :, 2] - b)
    dark = lightness - lab[:, :, 0]
    support = np.maximum(np.clip((chroma - 8) / 18, 0, 1), .85 * np.clip((dark - 40) / 55, 0, 1))
    support *= (np.square((xx - .50 * width) / (.42 * width)) + np.square((yy - .44 * height) / (.34 * height))) < 1
    return support


def choose_food(masks, boxes, support, plate):
    height, width = support.shape
    candidates = []
    for index, (mask, (x1, y1, x2, y2)) in enumerate(zip(masks, boxes, strict=True)):
        area = int(np.count_nonzero(mask))
        span_x, span_y = (x2 - x1) / width, (y2 - y1) / height
        cx, cy = (x2 + x1) / (2 * width), (y2 + y1) / (2 * height)
        if not (.001 <= area / (width * height) <= .30 and span_x <= .87 and span_y <= .72
                and .22 <= cx <= .78 and .18 <= cy <= .73
                and min(x1, y1, width - x2, height - y2) > 2):
            continue
        if plate is not None and np.count_nonzero(plate & mask) < .75 * area:
            continue
        evidence = float(support[mask].sum())
        purity = evidence / area
        center_prior = np.exp(-((cx - .50) / .25) ** 2 - ((cy - .43) / .27) ** 2)
        score = (evidence + .035 * area * center_prior) / area ** .35 * center_prior * (.20 + purity) ** .55
        candidates.append((score, -index, mask, evidence, purity))
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda candidate: candidate[:2])
    _, _, primary, primary_evidence, _ = candidates[0]
    combined = primary.copy()
    for _, _, mask, evidence, purity in candidates[1:]:
        if purity < .24 or evidence < max(40, .06 * primary_evidence):
            continue
        if np.count_nonzero(combined & mask) > .10 * np.count_nonzero(mask):
            continue
        if np.count_nonzero(combined | mask) <= .30 * width * height:
            combined |= mask
    return combined


def measure(image, result):
    width, height = image.size
    if result.masks is None:
        return None, None, None, 0
    masks = result.masks.data.cpu().numpy().astype(bool)
    boxes = result.boxes.xyxy.cpu().numpy()
    if masks.shape[1:] != (height, width):
        raise ValueError("FastSAM returned a different pixel grid")
    plate, ellipse = choose_plate(masks, boxes, width, height)
    support = food_support(np.asarray(image), plate, ellipse)
    return choose_food(masks, boxes, support, plate), plate, ellipse, len(masks)


def feature(row, food, plate, ellipse, candidates):
    area = int(np.count_nonzero(food)) if food is not None else None
    plate_area = int(np.count_nonzero(plate)) if plate is not None else None
    return {"image_sha256": row["image_sha256"], "width": row["width"], "height": row["height"],
            "food_area_px": area, "food_bbox_xyxy": bbox(food) if area else None,
            "plate_area_px": plate_area, "plate_span_px": float(max(ellipse[1])) if ellipse is not None else None,
            "plate_frac": area / plate_area if area and plate_area else None,
            "food_area_frac": area / (row["width"] * row["height"]) if area else None,
            "plate_grounded": plate is not None, "candidate_masks": candidates,
            "status": "food_not_localized" if food is None else "plate_not_localized" if plate is None else "ok"}


def preview(image, food, plate, tag):
    rgb = np.asarray(image).copy()
    for mask, color in ((plate, (0, 183, 230)), (food, (230, 60, 150))):
        if mask is not None:
            contours, _ = cv2.findContours(mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, color, 3)
    panel = Image.new("RGB", (240, 203), "white")
    panel.paste(ImageOps.contain(Image.fromarray(rgb), (232, 176)), (4, 4))
    ImageDraw.Draw(panel).text((6, 184), tag, fill="#16212a")
    return panel


def write_sheet(output, number, panels):
    sheet = Image.new("RGB", (1200, 203 * ((len(panels) + 4) // 5)), "white")
    for index, panel in enumerate(panels):
        sheet.paste(panel, (240 * (index % 5), 203 * (index // 5)))
    sheet.save(output / f"blind_{number:02d}.jpg", quality=90)


def main():
    import torch
    import ultralytics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 16:
        parser.error("--batch-size must be between 1 and 16")
    source = SOURCE.read_bytes()
    planned, groups, total = plan(source)
    if digest(MODEL.read_bytes()) != MODEL_SHA256:
        raise ValueError("Unexpected FastSAM weight digest")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "input_manifest": str(SOURCE.relative_to(ROOT)), "input_manifest_sha256": digest(source),
        "extractor_sha256": digest(Path(__file__).read_bytes()), "checkpoint": str(MODEL.relative_to(ROOT)),
        "checkpoint_sha256": MODEL_SHA256, "checkpoint_source": "https://github.com/ultralytics/assets/releases/tag/v8.4.0",
        "ultralytics": ultralytics.__version__, "torch": torch.__version__, "opencv": cv2.__version__,
        "device": args.device, "batch_size": args.batch_size, "model_parameters": PREDICT_OPTIONS,
        "reserve_rule": f"Sort series_group by SHA-256({HOLDOUT_PREFIX!r} + group), exclude first {HOLDOUT_GROUPS} groups",
        "planned_photos": len(planned), "excluded_photos": total - len(planned), "eligible_groups": groups - HOLDOUT_GROUPS,
        "inputs": "JPG RGB and native image dimensions. Group identifiers used only to exclude the reserved fold. No mass, number of pieces, photo rank, title, or PDF read for feature extraction.",
        "method": "Pretrained FastSAM-s candidates. Select the broad elliptical central plate by span and outer-silhouette ellipse IoU. Rank food-size candidates by a fixed center prior and relative LAB color and darkness against the plate rim, joining disjoint candidates with strong food-color evidence. All outputs are projected RGB pixel geometry. Plate normalization only where the outer candidate qualifies.",
        "coordinates": "Zero-based native pixel grid; boxes are [left, top, right-exclusive, bottom-exclusive]; plate span is major-axis diameter of a fitted silhouette ellipse.",
        "review": "Image-digest ordered sheets. Cyan plate outline; magenta food outline; anonymous digest prefix and automatic status. This does not certify mask accuracy or physical scale.",
    })
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = ultralytics.FastSAM(str(MODEL))
    results, panels, sheet_number = {}, [], 1
    for start in range(0, len(planned), args.batch_size):
        rows = planned[start:start + args.batch_size]
        images = [open_photo(key, row) for key, row in rows]
        inferred = model(images, device=args.device, **PREDICT_OPTIONS)
        for (key, row), photo, result in zip(rows, images, inferred, strict=True):
            food, plate, ellipse, candidates = measure(photo, result)
            item = feature(row, food, plate, ellipse, candidates)
            results[key] = item
            panels.append(preview(photo, food, plate, f"{row['image_sha256'][:8]}  {item['status']}"))
            if len(panels) == 20:
                write_sheet(args.output, sheet_number, panels)
                sheet_number += 1
                panels = []
        write_json(args.output / "progress.json", {"done": len(results), "total": len(planned),
                                                   "statuses": dict(Counter(item["status"] for item in results.values()))})
        print(f"{len(results)}/{len(planned)}", flush=True)
    if panels:
        write_sheet(args.output, sheet_number, panels)
    write_json(args.output / "feature.json", results)
    write_json(args.output / "summary.json", {"photos": len(results), "features_sha256": digest((args.output / "feature.json").read_bytes()),
                                              "statuses": dict(Counter(item["status"] for item in results.values())),
                                              "food_geometry": sum(row["food_area_px"] is not None for row in results.values()),
                                              "plate_geometry": sum(row["plate_area_px"] is not None for row in results.values())})


if __name__ == "__main__":
    main()
