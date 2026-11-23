"""Measure pretrained rice-mound segmentation after a same-image box prompt."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_reference_mask_mass import MODEL, MODEL_SHA, iou
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from study_dfood_masked_rice_visual import MANIFEST, checked_manifest, reviewed_paths


OUT = ROOT / "runs/dfood_rice_prompt_masks_v1"
PADDING = (0., .15, .30)


def choose_mask(result, box, shape):
    if result.masks is None:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    idx, overlap = max(enumerate(iou(box, other) for other in boxes), key=lambda row: row[1])
    if overlap < .5:
        return None
    mask = result.masks.data[idx].cpu().numpy().astype(bool)
    if mask.shape != shape:
        raise ValueError("Unexpected pretrained output shape")
    left, top, right, bottom = box
    enclosed = mask[top:bottom, left:right]
    if enclosed.sum() < 64 or enclosed.sum() / max(1, mask.sum()) < .80:
        return None
    result = np.zeros(shape, dtype=bool)
    result[top:bottom, left:right] = enclosed
    return result


def score(mask, truth):
    return {"iou": float((mask & truth).sum() / (mask | truth).sum()),
            "area_ape": float(abs(int(mask.sum()) - int(truth.sum())) / truth.sum())}


def infer(row, model, device):
    if not row["plate_bbox"]:
        return None
    photo_path, mask_path = reviewed_paths(row)
    with Image.open(photo_path) as photo, Image.open(mask_path) as segmentation:
        truth = np.asarray(segmentation) == row["mask_index"]
        a, b, c, d = row["plate_bbox"]
        left, top = int(a * photo.width), int(b * photo.height)
        right, bottom = int(np.ceil(c * photo.width)), int(np.ceil(d * photo.height))
        crop = photo.crop((left, top, right, bottom)).convert("RGB")
    inside = truth[top:bottom, left:right]
    if int(inside.sum()) < 64 or inside.sum() < .90 * truth.sum():
        return None
    yy, xx = inside.nonzero()
    x1, y1, x2, y2 = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
    result = model(crop, device=device, imgsz=640, conf=.4, iou=.9, retina_masks=True, verbose=False, save=False)[0]
    measures = []
    for padding in PADDING:
        dx = int(round(padding * (x2 - x1)))
        dy = int(round(padding * (y2 - y1)))
        box = (max(0, x1 - dx), max(0, y1 - dy), min(crop.width, x2 + dx), min(crop.height, y2 + dy))
        mask = choose_mask(result, box, inside.shape)
        left, top, right, bottom = box
        rectangular = np.zeros(inside.shape, dtype=bool)
        rectangular[top:bottom, left:right] = True
        measures.append({"padding": padding, "rectangle": score(rectangular, inside),
                         "pretrained": score(mask, inside) if mask is not None else None})
    return {"id": row["id"], "group": row["group"], "food_id": row["food_id"], "measures": measures}


def summarize(rows, original_count):
    def median(data, key):
        return float(np.median([x[key] for x in data])) if data else None

    cells = []
    for i, padding in enumerate(PADDING):
        reported = [row["measures"][i] for row in rows]
        paired = [row for row in reported if row["pretrained"] is not None]
        metrics = {method: {"median_iou": median([r[method] for r in paired], "iou"),
                            "median_area_ape": median([r[method] for r in paired], "area_ape")}
                   for method in ("rectangle", "pretrained")}
        cells.append({"padding": padding, "covered": len(paired), "total_reviewed": original_count,
                      "geometry_valid": len(reported), **metrics})
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--role", choices=("train", "development"), default="train")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if digest_file(MODEL) != MODEL_SHA:
        raise ValueError("Local pretrained asset differs from the previously verified weights")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"weights_sha256": MODEL_SHA, "manifest_sha256": digest_file(args.manifest), "role": args.role,
                "input": "Plate crop and source mask bounding box as a proxy for a tight user prompt. "
                         "Published mask pixels are used only for the scoring reference, crop guard and proxy rectangle.",
                "padding_each_side": PADDING, "weight_labels_used": False}
    write_json(args.output / "protocol.json", protocol)
    import torch
    from ultralytics import FastSAM

    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = FastSAM(str(MODEL))
    planned = [row for row in checked_manifest(args.manifest) if row["role"] == args.role]
    results = [result for row in planned if (result := infer(row, model, device)) is not None]
    metrics = summarize(results, len(planned))
    write_json(args.output / "predictions.json", results)
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
