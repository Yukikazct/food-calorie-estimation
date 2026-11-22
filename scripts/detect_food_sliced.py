"""Research probe: whole-image plus overlapping views with no serving changes."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps
import torch

from foodcal.detection import CHINESE_PROMPTS, NMS_IOU, PROMPTS, FoodDetector, intersection_over_union, select_regions
from foodcal.regions import MAX_REGIONS

TILE_FRACTION = .625
TILE_SCORE = .36
SINGLE_VIEW_SCORE = .46
EDGE_MARGIN = .03
CONSENSUS_IOU = .5
METHODS = ("whole_image", "sliced_union", "sliced_consensus")


def image_tiles(size):
    width, height = size
    if min(size) < 64:
        return ()
    tile_width, tile_height = math.ceil(TILE_FRACTION * width), math.ceil(TILE_FRACTION * height)
    return tuple((left, top, left + tile_width, top + tile_height)
                 for top in (0, height - tile_height) for left in (0, width - tile_width))


def project_box(box, tile, size):
    left, top, right, bottom = tile
    width, height = size
    x0, y0, x1, y1 = box
    if ((left and x0 < EDGE_MARGIN) or (top and y0 < EDGE_MARGIN)
            or (right < width and x1 > 1 - EDGE_MARGIN) or (bottom < height and y1 > 1 - EDGE_MARGIN)):
        return None
    return [(left + x0 * (right - left)) / width, (top + y0 * (bottom - top)) / height,
            (left + x1 * (right - left)) / width, (top + y1 * (bottom - top)) / height]


def duplicate(first, second):
    threshold = NMS_IOU if first["detected_class"] == second["detected_class"] else .9
    return intersection_over_union(first["bbox"], second["bbox"]) > threshold


def merge_views(whole, local, *, consensus):
    selected = [dict(region) for region in whole]
    for candidate in sorted(local, key=lambda region: -region["detection_score"]):
        if len(selected) >= MAX_REGIONS:
            break
        if any(duplicate(candidate, existing) for existing in selected):
            continue
        if consensus and candidate["detection_score"] < SINGLE_VIEW_SCORE and not any(
                other["view"] != candidate["view"] and other["detected_class"] == candidate["detected_class"]
                and intersection_over_union(candidate["bbox"], other["bbox"]) >= CONSENSUS_IOU for other in local):
            continue
        left, top, right, bottom = candidate["bbox"]
        selected.append({**candidate, "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]]})
    selected.sort(key=lambda region: (region["bbox"][1], region["bbox"][0]))
    return [{**region, "id": f"auto{index}"} for index, region in enumerate(selected, 1)]


def compare_views(infer, image, prompts, *, sync=lambda: None):
    sync()
    start = perf_counter()
    whole = select_regions(infer(image, prompts=prompts), image.size, prompts=prompts)
    whole = [{**region, "view": "whole"} for region in whole]
    sync()
    baseline_seconds = perf_counter() - start
    tiles = image_tiles(image.size)
    local = []
    for index, tile in enumerate(tiles, 1):
        crop = image.crop(tile)
        raw = infer(crop, prompts=prompts)
        eligible = [region for region in raw if region["detection_score"] >= TILE_SCORE]
        regions = select_regions(eligible, crop.size, prompts=prompts)
        for region in regions:
            projected = project_box(region["bbox"], tile, image.size)
            if projected is not None:
                local.append({"view": f"tile_{index}", "bbox": projected, "detected_class": region["detected_class"],
                              "detection_score": region["detection_score"]})
    sync()
    views_seconds = perf_counter() - start
    results = {}
    for method in METHODS[1:]:
        start_merge = perf_counter()
        regions = merge_views(whole, local, consensus=method == "sliced_consensus")
        results[method] = {"regions": regions, "seconds": views_seconds + perf_counter() - start_merge}
    return {"predictions": {"whole_image": {"regions": whole, "seconds": baseline_seconds}, **results},
            "tiles": list(tiles), "forward_passes_extended": 1 + len(tiles), "eligible_projected_candidates": len(local)}


def detect(detector, image, prompts):
    sync = torch.mps.synchronize if detector.device == "mps" else lambda: None
    with detector.lock, torch.inference_mode():
        detector._load()
        return compare_views(detector._infer_candidates, image, prompts, sync=sync)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt-set", choices=("food101", "chinese"), default="food101")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output file under runs")
    torch.set_num_threads(5)
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    prompts = PROMPTS if args.prompt_set == "food101" else CHINESE_PROMPTS
    result = detect(FoodDetector(ROOT / "models/grounding-dino-tiny", args.device), image, prompts)
    result.update(image_size=image.size, prompt_set=args.prompt_set,
                  scope="Research detection boxes only; scores are not confidence of correctness or grams")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
