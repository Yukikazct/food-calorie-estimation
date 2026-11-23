"""Prepare food-interior masks aligned to both cached DFood-TJ texture-audit grids."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from fetch_dfood_portion_images import RAW, ROOT, save


AUDIT = ROOT / "runs/dfood_plate_fragment_audit_v1"
DEST = AUDIT / "foreground_only"
RECEIPTS = ROOT / "runs/dfood_weighed_masks_v1/verified"
LOCATORS = ROOT / "runs/chinese_portion_study_v1/features"
GRIDS = {480: AUDIT / "features", 700: AUDIT / "higher_resolution/features"}
TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def erode(mask, radius):
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.erode(mask.astype("uint8"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def color_interior(rgb, grid):
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    center = ((xx-(w-1)/2)/(.41*w))**2 + ((yy-(h-1)/2)/(.41*h))**2 <= 1
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # uint16 multiplication safely handles the integer form of R >= 1.07 B.
    red = rgb[:, :, 0].astype(np.uint16)
    blue = rgb[:, :, 2].astype(np.uint16)
    tentative = center & (hue <= 86) & (saturation >= 65) & (value >= 45) & (red * 100 >= blue * 107)
    return erode(tentative, 1 if grid == 480 else 2)


def example_page(examples):
    width, height = 220, 174
    page = Image.new("RGB", (3*width, len(examples)*height), "white")
    draw = ImageDraw.Draw(page)
    for row, (name, rgb, heuristic, mask, verified) in enumerate(examples):
        for col, (label, pixels) in enumerate((
            ("Plate crop", rgb),
            ("Color interior", np.where(heuristic[:, :, None], rgb, 192).astype("uint8")),
            ("Verified interior" if verified else "Output (color)",
             np.where(mask[:, :, None], rgb, 192).astype("uint8")),
        )):
            image = Image.fromarray(pixels)
            image.thumbnail((width-4, height-22), Image.Resampling.LANCZOS)
            x, y = col*width, row*height
            page.paste(image, (x+(width-image.width)//2, y+21))
            draw.text((x+5, y+3), name + "  " + label, fill="black")
    buffer = BytesIO()
    page.save(buffer, format="JPEG", quality=88)
    save(DEST / "mask_examples.jpg", buffer.getvalue())


def checked_source(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Source bytes changed: {path}")
    return BytesIO(data)


def prepare(name, records, examples):
    with np.load(LOCATORS / (name + ".npz")) as locator:
        box, image_digest = locator["plate"], str(locator["source_sha"])
    photo = RAW / "photos" / (name + ".png")
    with Image.open(checked_source(photo, image_digest)) as original:
        size = original.size
        orientation = original.getexif().get(274, 1)
        rgb_source = ImageOps.exif_transpose(original).convert("RGB")
    l, t, r, b = box * [rgb_source.width, rgb_source.height, rgb_source.width, rgb_source.height]
    bounds = (int(np.floor(l)), int(np.floor(t)), int(np.ceil(r)), int(np.ceil(b)))
    crop = rgb_source.crop(bounds)
    reference = records.get(name)
    label_crop = None
    if reference is not None:
        if reference["image_sha256"] != image_digest:
            raise ValueError(f"Two-archive receipt disagrees with the locator for {name}")
        mask_path = ROOT / reference["mask_path"]
        with Image.open(checked_source(mask_path, reference["mask_sha256"])) as labels:
            if labels.mode != "L" or labels.size != size or list(size) != reference["size_xy"]:
                raise ValueError(f"Changed instance label dimensions or mode for {name}")
            label_image = labels.transpose(TRANSPOSE[orientation]) if orientation in TRANSPOSE else labels
            label_crop = label_image.crop(bounds)

    masks, counts = {}, {}
    example = None
    for grid, feature_dir in GRIDS.items():
        sized = crop.copy()
        sized.thumbnail((grid, grid), Image.Resampling.LANCZOS)
        rgb = np.asarray(sized)
        with np.load(feature_dir / (name + ".npz")) as feature:
            if not np.array_equal(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), feature["gray"]):
                raise ValueError(f"Feature pixels differ for {name} at {grid}")
        candidate = color_interior(rgb, grid)
        if label_crop is None:
            mask = candidate
            true_positives, annotated = 0, 0
        else:
            truth = np.asarray(label_crop.resize(sized.size, Image.Resampling.NEAREST)) != 0
            mask = erode(truth, 3 if grid == 480 else 4)
            true_positives, annotated = int(np.count_nonzero(candidate & truth)), int(truth.sum())
        masks["m" + str(grid)] = mask
        counts[str(grid)] = {
            "output_pixels": int(mask.sum()), "grid_pixels": mask.size,
            "color_pixels": int(candidate.sum()), "color_inside_annotation": true_positives,
            "annotation_pixels": annotated,
        }
        if grid == 480 and name in examples:
            example = (name, rgb, candidate, mask, label_crop is not None)
    data = BytesIO()
    np.savez_compressed(data, **masks)
    save(DEST / "food_masks" / (name + ".npz"), data.getvalue())
    return {"id": name, "verified": reference is not None, "grids": counts}, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    cv2.setNumThreads(1)
    (DEST / "food_masks").mkdir(parents=True, exist_ok=True)
    source_index = AUDIT / "source.json"
    ids = sorted(json.loads(source_index.read_text())["valid"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate audit source id")
    records = {}
    by_count = {1: [], 3: []}
    for receipt in sorted(RECEIPTS.glob("*.json")):
        value = json.loads(receipt.read_text())
        name = value["nutr"]
        records[name] = {key:value[key] for key in ("image_sha256", "mask_sha256", "mask_path", "size_xy")}
        instance_count = len(value["areas"])
        if instance_count == 1 or instance_count >= 3:
            by_count[min(3, instance_count)].append(name)
    # Visually inspected scale examples include a blue LCD and a reflective metal weighing pan.
    scale_examples = {"002263", "002402"}
    examples = set(by_count[1][:2] + by_count[3][:2] + sorted(set(ids)-set(records))[:2]) | (scale_examples & set(ids))
    examples_by_id, audit = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (record, example) in enumerate(pool.map(lambda n: prepare(n, records, examples), ids)):
            audit.append(record)
            if example is not None:
                examples_by_id[record["id"]] = example
            if (i+1) % 400 == 0:
                print(f"Prepared {i+1}/{len(ids)}", flush=True)
    if {p.stem for p in (DEST / "food_masks").glob("*.npz")} != set(ids):
        raise ValueError("Output mask ids differ from source coverage")
    example_page([examples_by_id[name] for name in sorted(examples)])
    verified = [r for r in audit if r["verified"]]
    summary = {}
    for grid in GRIDS:
        g = str(grid)
        reference = [r["grids"][g] for r in verified]
        all_rows = [r["grids"][g] for r in audit]
        positives = sum(r["color_pixels"] for r in reference)
        tp = sum(r["color_inside_annotation"] for r in reference)
        annotated = sum(r["annotation_pixels"] for r in reference)
        summary[g] = {
            "empty_outputs": sum(r["output_pixels"] == 0 for r in all_rows),
            "positive_fraction_percentiles_p0_p10_p50_p90_p100": np.percentile(
                [r["output_pixels"]/r["grid_pixels"] for r in all_rows], [0,10,50,90,100]).tolist(),
            "color_pixels_on_verified": positives, "color_pixels_inside_annotation": tp,
            "annotation_pixels_on_verified": annotated, "color_micro_precision": tp/positives,
            "color_micro_recall": tp/annotated,
        }
    audit_path = DEST / "food_mask_audit.jsonl"
    save(audit_path, "".join(json.dumps(row)+"\n" for row in audit).encode())
    report = {
        "photos":len(audit), "verified_instance_masks":len(verified),
        "color_only_masks":len(audit)-len(verified), "exact_gray_checks":len(audit)*len(GRIDS),
        "output_encoding":"uint8 0 or 1, named m480 and m700. Image coordinates and shape equal the same source's gray feature grid.",
        "method":"Original EXIF, locator floor/ceil crop, Pillow LANCZOS thumbnail. All output grid gray arrays checked pixelwise against cached descriptors. For official masks, verify photo/mask SHA-256, transpose original label grid with source EXIF, same crop, nearest-neighbor resize, union of nonzero classes then erode 3/4 px at 480/700. Otherwise H<=86, S>=65, V>=45 in OpenCV HSV, R>=1.07 B, center ellipse semiaxes .41 of width and height, erode 1/2 px at 480/700.",
        "metric":"Diagnostic on available two-archive masks. Precision is the share of color-selected pixels inside the un-eroded nonzero official mask. Recall is the share of those official pixels selected. This is not an independently sampled evaluation of the other images.",
        "source_index_sha256":sha256(source_index.read_bytes()).hexdigest(),
        "script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
        "samples_sha256":sha256(audit_path.read_bytes()).hexdigest(), "examples":sorted(examples), "grids":summary,
    }
    save(DEST / "food_mask_audit.json", (json.dumps(report,indent=2)+"\n").encode())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
