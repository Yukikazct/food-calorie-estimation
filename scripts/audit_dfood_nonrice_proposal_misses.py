"""Diagnose proposal misses on the already inspected, double-reviewed DFood ROIs."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
import torch

import extract_dfood_nonrice_auto_rois as v1


OUT = v1.OUT.parent / "dfood_nonrice_proposal_miss_diagnostic_v1"
LOOSE = v1.SAM_OPTIONS | {"conf": .15, "max_det": 300}
MASK_IOU = .50


def overlap(mask, truth, true_area):
    area = int(np.count_nonzero(mask))
    inter = int(np.count_nonzero(truth & mask))
    return {"iou": inter / (area + true_area - inter), "precision": inter / area if area else 0.,
            "recall": inter / true_area, "area_px": area}


def candidates(result, plate, truth, true_area):
    masks = [] if result.masks is None else result.masks.data.cpu().numpy().astype(bool)
    confidences = [] if result.masks is None else result.boxes.conf.cpu().numpy()
    plate_area = int(plate.sum())
    records = []
    for index, (mask, conf) in enumerate(zip(masks, confidences, strict=True)):
        clipped = mask & plate
        original_area = int(mask.sum())
        stats = overlap(clipped, truth, true_area)
        count = stats["area_px"]
        _, _, w, h = cv2.boundingRect(clipped.view(np.uint8))
        checks = {"minimum_area": count >= .004*plate_area, "maximum_area": count <= .35*plate_area,
                  "inside_ellipse": count >= .85*original_area, "bbox_fill": count >= .20*w*h}
        records.append({"index": index, "conf": float(conf), "unclipped_iou": overlap(mask, truth, true_area)["iou"],
                        "failed_project_filters": [k for k, keep in checks.items() if not keep], "mask": clipped} | stats)
    return records


def strip_mask(record):
    return {key: value for key, value in record.items() if key != "mask"} if record else None


def best(records):
    return strip_mask(max(records, key=lambda row: (row["iou"], row["recall"], row["conf"]), default=None))


def fragment_bound(proposals, truth, true_area):
    # A generous error diagnostic uses the already viewed reference to enforce purity and score all possible groups.
    pieces = [r for r in proposals if r["precision"] >= .60 and r["recall"] >= .10 and r["iou"] < MASK_IOU]
    small = [cv2.resize(r["mask"].view(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST) for r in pieces]
    padded = [cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) for mask in small]
    connected = {(i, j) for i, j in combinations(range(len(pieces)), 2) if np.any(padded[i] & small[j])}
    found = []
    for count in (2, 3):
        for indices in combinations(range(len(pieces)), count):
            if sum(pair in connected for pair in combinations(indices, 2)) < count-1:
                continue
            masks = [pieces[i]["mask"] for i in indices]
            occupancy = np.sum(masks, axis=0)
            only_one = (occupancy == 1) & truth
            if any(np.count_nonzero(mask & only_one) < .06*true_area for mask in masks):
                continue
            found.append(overlap(occupancy > 0, truth, true_area) | {"members": [strip_mask(pieces[i]) for i in indices]})
    return max(found, key=lambda r: (r["iou"], -len(r["members"])), default=None)


def study(output, device):
    from ultralytics import FastSAM

    v1_dir = v1.OUT
    plan = v1.read(v1_dir / "target_plan.json")
    reference = v1.read(v1_dir / "target_localization.json")
    protocol = v1.read(v1_dir / "protocol.json")
    if (v1.digest(v1.SAM) != v1.SAM_SHA or v1.digest(v1_dir / "target_plan.json") != protocol["plans"]["target"]
            or v1.digest(v1_dir / "target_candidates.jsonl") != reference["target_predictions_sha256"]):
        raise ValueError("Original 16-photo data or checkpoint changed")
    old = {row["photo"]: row for row in reference["rows"]}
    source = {row["nutr"]: row for row in v1.target_rows()}
    if set(old) != set(source) or any(row["role"] not in v1.ROLES for row in plan):
        raise ValueError("Unexpected localization-source roles")
    output.mkdir(parents=True, exist_ok=False)
    v1.write_new(output / "protocol.json", {
        "source_localization_sha256": v1.digest(v1_dir / "target_localization.json"),
        "source_candidate_sha256": reference["target_predictions_sha256"], "model_sha256": v1.SAM_SHA,
        "extractor_sha256": v1.digest(Path(__file__)), "device": device, "fixed": v1.SAM_OPTIONS, "loose": LOOSE,
        "scope": "Error diagnosis on the exact 16 already scored photos. Same checkpoint and plate RGB; source mass fields never decoded. "
                 "No unseen or final roles. This is an oracle candidate upper bound, not a deployable selector or an independent result.",
        "logic": "Compare before project geometry filters at detector confidence .40, then at .15 with max_det increased to 300. "
                 "If all individual loose proposals fail, search up to three near-adjacent pieces with at least .60 true precision "
                 "and .10 true recall each; each piece must add at least .06 unique true recall. Adjacency uses radius four on a 96x96 grid. "
                 "Reference masks score all bounds and choose the most flattering union retroactively.",
    })
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = FastSAM(str(v1.SAM))
    rows = []
    for start in range(0, len(plan), 4):
        items = plan[start:start+4]
        crops = [v1.plate_source(item) for item in items]
        images = [crop[0] for crop in crops]
        normal = model(images, device=device, **v1.SAM_OPTIONS)
        loose = model(images, device=device, **LOOSE)
        for item, (_, plate, box, _), fixed, flex in zip(items, crops, normal, loose, strict=True):
            p = item["photo"]
            label = source[p]
            path = v1.ROOT / label["mask_path"]
            if v1.digest(path) != label["verified_mask_hash"]:
                raise ValueError("Double-reviewed reference mask changed")
            with Image.open(path) as annotation:
                target = np.asarray(annotation) == label["candidate_mask_index"]
            area = int(target.sum())
            x0, y0, x1, y1 = box
            truth = target[y0:y1, x0:x1]
            raw = candidates(fixed, plate, truth, area)
            less_selective = candidates(flex, plate, truth, area)
            fixed_top, flex_top = best(raw), best(less_selective)
            fixed_ious = [overlap(m, truth, area)["iou"] for m in v1.regions(fixed, plate, box)[1]]
            if not np.isclose(max(fixed_ious, default=0.), old[p]["best_iou"], atol=1e-6):
                raise ValueError(f"Replayed original FastSAM proposals differ: {p}")
            fixed_union = fragment_bound(raw, truth, area) if old[p]["outcome"] == "proposal_miss" else None
            loose_union = fragment_bound(less_selective, truth, area) if old[p]["outcome"] == "proposal_miss" else None
            if old[p]["outcome"] != "proposal_miss":
                diagnosis = "not_a_proposal_miss"
            elif fixed_top and fixed_top["iou"] >= MASK_IOU:
                diagnosis = "fixed_project_filter_removes_match"
            elif flex_top and flex_top["iou"] >= MASK_IOU:
                diagnosis = "looser_detector_pool_has_singleton_match"
            elif loose_union and loose_union["iou"] >= MASK_IOU:
                diagnosis = "nearby_fragments_make_oracle_match"
            else:
                diagnosis = "unresolved_after_generous_candidate_bounds"
            rows.append({"photo": p, "food_id": label["food_id"], "food_name": label["food_name"], "role": item["role"],
                         "v1_best_iou": old[p]["best_iou"], "plate_ellipse_true_coverage": int(np.count_nonzero(plate & truth))/area,
                         "fixed_raw_count": len(raw), "loose_raw_count": len(less_selective),
                         "fixed_top_before_filters": fixed_top, "loose_top_before_filters": flex_top,
                         "fixed_fragment_oracle": fixed_union, "loose_fragment_oracle": loose_union,
                         "diagnosis": diagnosis})
    payload = {"n_seen": len(rows), "diagnoses": dict(Counter(r["diagnosis"] for r in rows)),
               "rows": rows, "heldout_opened": False}
    v1.write_new(output / "diagnosis.json", payload)
    print(json.dumps(payload["diagnoses"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    study(args.output, args.device)
