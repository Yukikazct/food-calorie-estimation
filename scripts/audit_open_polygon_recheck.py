"""Replay raw web-model outputs on real visible contours accepted by the manual editor."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from foodcal.open_food import OpenFoodRecognizer
from foodcal.regions import MAX_VERTICES, isolate_region, region_name_candidates, validate_regions
from prepare_dishseg_pilot import ROOT, digest_file, stable_key, write_json
from run_dfood_review_distillation import read, verify
from run_dish_mask_localizer import source_contours


def editor_region(points, size):
    """Require a simple UI-compatible approximation covering the same visible area."""
    line = np.asarray(points, dtype=np.float32) * np.asarray(size, dtype=np.float32)
    candidates = [points]
    if len(points) > MAX_VERTICES:
        candidates = []
        for epsilon in (.5, 1., 2., 3., 4.):
            simplified = cv2.approxPolyDP(line, epsilon, True).reshape(-1, 2)
            candidates.append((simplified / size).tolist())
    original = Image.new("1", size)
    ImageDraw.Draw(original).polygon([tuple(p) for p in line.tolist()], fill=1)
    ref = np.asarray(original)
    for vertices in candidates:
        try:
            region, = validate_regions([{"id": "review", "polygon": vertices}], size)
        except ValueError:
            continue
        approx = Image.new("1", size)
        ImageDraw.Draw(approx).polygon([(x*size[0], y*size[1]) for x,y in region["polygon"]], fill=1)
        other = np.asarray(approx)
        iou = (ref & other).sum() / (ref | other).sum()
        if iou >= .95:
            return region, float(iou)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed/tray_proposal_agreement_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output, dataset = args.output.resolve(), args.dataset.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Choose a new output under runs")
    parts = {}
    for group, expected in read(dataset / "protocol.json")["manifests"].items():
        path = dataset / f"{group}.json"
        verify(path, expected)
        parts[group] = read(path)
    contours = source_contours(parts)
    cases = []
    for group, rows in parts.items():
        count = 0
        for row in sorted(rows, key=lambda r: stable_key("polygon-review/" + r["source_name"])):
            path = dataset / row["path"]
            verify(path, row["sha256"])
            with Image.open(path) as image:
                order = sorted(range(len(row["objects"])), key=lambda i: stable_key(f"{row['id']}/{i}"))
                for i in order:
                    view = editor_region(contours[row["id"]][i], image.size)
                    if view is not None:
                        region, fidelity = view
                        cases.append({"id": row["id"], "stratum": group, "path": row["path"], "sha256": row["sha256"],
                                      "target": row["objects"][i]["source_label"], "region": region, "mask_iou": fidelity})
                        count += 1
                        break
            if count == 32:
                break
        if count != 32:
            raise ValueError(f"Insufficient valid distinct trays in {group}")
    model = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    output.mkdir()
    write_json(output / "protocol.json", {"cases": cases, "dataset_sha256": digest_file(dataset / "protocol.json"),
               "model": model.metadata, "script_sha256": digest_file(Path(__file__)),
               "region_sha256": digest_file(ROOT / "foodcal/regions.py"),
               "scope": "One real visible instance per tray. Same generation for both rules; compare display changes, not unrestricted semantic accuracy."})
    stats = Counter()
    with (output / "candidates.jsonl").open("x") as stream:
        for case in cases:
            with Image.open(dataset / case["path"]) as image:
                crop, mask = isolate_region(image.convert("RGB"), case["region"], 512, with_mask=True)
            error = None
            try:
                raw = model.predict(crop)
                old = [row["name"] for row in raw["catalog"]]
                candidates, uncertain = region_name_candidates(raw["foods"], mask)
                new = [p["name_zh"] for p in candidates]
                boxes = [{"name": f["name_zh"], "bbox": f["bbox"]} for f in raw["foods"]]
            except RuntimeError:
                if model.model is None:
                    raise
                error, old, new, boxes, uncertain = "failed_generation", [], [], [], []
            stats.update(photos=1, errors=int(error is not None), old_candidates=len(old), new_candidates=len(new),
                         photos_with_removals=int(bool(set(old)-set(new))), changed_first=int(old[:1] != new[:1]),
                         old_empty=int(not old), new_empty=int(not new), needs_position_review=len(uncertain))
            stream.write(json.dumps({"id": case["id"], "old": old, "new": new, "uncertain_names": uncertain, "boxes": boxes, "error": error}, ensure_ascii=False)+"\n")
            stream.flush()
    write_json(output / "metrics.json", dict(stats))


if __name__ == "__main__":
    main()
