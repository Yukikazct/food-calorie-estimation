"""Adapt the DishSeg region model to train-only DFood native instance masks."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from extract_dfood_nonrice_auto_rois import (
    FEATURES, ROOT, SAM, SAM_OPTIONS, SAM_SHA, digest, plate_source, read, regions, write_new,
)

SOURCE = ROOT / "runs/dfood_mask_pseudolabel_audit_v3"
DISHSEG = ROOT / "runs/dish_localizer_masks_v1"
BASE = DISHSEG / "segmentation/weights/last.pt"
RUN = ROOT / "runs/dfood_native_region_transfer_v1"
DATA = ROOT / "data/processed/dfood_native_region_transfer_v1"
MIN_IOU = .50
OPTIONS = {
    "epochs": 12, "imgsz": 384, "batch": 6, "seed": 27128, "deterministic": True,
    "optimizer": "AdamW", "lr0": .0005, "freeze": 8, "patience": 12, "workers": 0,
    "amp": False, "plots": False, "val": False, "overlap_mask": False, "mask_ratio": 2,
    "mosaic": 0., "mixup": 0., "cutmix": 0., "copy_paste": 0., "translate": 0., "scale": 0.,
    "fliplr": 0., "flipud": 0., "hsv_h": .01, "hsv_s": .2, "hsv_v": .15,
}


def source_rows():
    manifest = SOURCE / "native_mask_instances_no_weights.json"
    receipt = read(SOURCE / "native_masks_receipt.json")
    if digest(manifest) != receipt["manifest_sha256"]:
        raise ValueError("Native-mask manifest changed")
    phases = read(manifest)
    for field in ("participant_group", "meal_group", "foreground_component", "image_sha256"):
        if {r[field] for r in phases["train"]} & {r[field] for r in phases["development"]}:
            raise ValueError(f"Shared native-mask source: {field}")
    people = sorted({r["participant_group"] for r in phases["train"]},
                    key=lambda person: sha256(f"27128/{person}".encode()).digest())
    internal_validation = set(people[::5])
    for role, rows in phases.items():
        for row in rows:
            for asset in ("image", "mask"):
                if digest(ROOT / row[f"{asset}_path"]) != row[f"{asset}_sha256"]:
                    raise ValueError(f"Changed source {asset} {row['id']}")
            with np.load(FEATURES / f"{row['id']}.npz", allow_pickle=False) as info:
                box = info["plate"]
                if str(info["source_sha"]) != row["image_sha256"] or box.shape != (4,):
                    raise ValueError(f"Missing frozen source plate box: {row['id']}")
                row["plate_bbox"] = box.tolist()
            row["photo"] = row["id"]
            row["split"] = role if role == "development" else (
                "val" if row["participant_group"] in internal_validation else "train")
    return phases


def masks(row, size):
    with Image.open(ROOT / row["mask_path"]) as opened:
        if opened.mode != "L" or opened.size != size:
            raise ValueError(f"Bad source mask grid: {row['id']}")
        labels = np.array(opened)
    instances = [labels == label for label in np.unique(labels) if label > 0]
    if len(instances) != row["instances"]:
        raise ValueError(f"Source instance count changed: {row['id']}")
    return instances


def make_training(rows):
    for split in ("train", "val"):
        for subfolder in ("images", "labels"):
            (DATA / subfolder / split).mkdir(parents=True, exist_ok=True)
    counts = Counter()
    polygon_pixels, source_pixels = 0, 0
    for row in rows:
        image, ellipse, (left, top, right, bottom), size = plate_source(row)
        h, w = ellipse.shape
        polygons = []
        for native in masks(row, size):
            local = np.uint8(native[top:bottom, left:right] & ellipse)
            components, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(components, key=cv2.contourArea, default=None)
            counts["source_instances"] += 1
            source_pixels += int(native.sum())
            if contour is None or cv2.contourArea(contour) < 16:
                counts["not_representable"] += 1
                continue
            covered = cv2.drawContours(np.zeros_like(local), [contour], -1, 1, cv2.FILLED)
            polygon_pixels += int((covered & local).sum())
            points = cv2.approxPolyDP(contour, 1., True)[:, 0].astype(np.float64)
            if len(points) < 3:
                counts["not_representable"] += 1
                continue
            points /= [w, h]
            polygons.append("0 " + " ".join(f"{v:.8f}" for v in points.flat))
            counts["kept_instances"] += 1
        if not polygons:
            counts["unusable_images"] += 1
            continue
        split = row["split"]
        image.save(DATA / "images" / split / f"{row['id']}.png")
        (DATA / "labels" / split / f"{row['id']}.txt").write_text("\n".join(polygons) + "\n")
        counts[f"{split}_photos"] += 1
    if not counts["train_photos"] or not counts["val_photos"]:
        raise ValueError("No usable train or validation photos")
    config = {"path": str(DATA), "train": "images/train", "val": "images/val", "names": ["food"]}
    write_new(DATA / "data.yaml", config)
    write_new(DATA / "label_receipt.json", {"counts": dict(counts), "native_pixels": source_pixels,
                                           "inside_largest_contour": polygon_pixels})


def compare(model, rows, device, *, fastsam=False):
    outputs = []
    classifier = model if fastsam else model.predict
    options = SAM_OPTIONS if fastsam else SAM_OPTIONS | {"imgsz": 384, "iou": .7, "max_det": 24}
    for row in rows:
        image, ellipse, (left, top, right, bottom), size = plate_source(row)
        result, = classifier([image], device=device, **options)
        _, predicted = regions(result, ellipse, (left, top, right, bottom))
        truth = masks(row, size)
        iou = np.zeros((len(truth), len(predicted)))
        for i, target in enumerate(truth):
            local = target[top:bottom, left:right]
            original_size = np.count_nonzero(target)
            for j, guess in enumerate(predicted):
                overlap = np.count_nonzero(local & guess)
                iou[i, j] = overlap / (original_size + np.count_nonzero(guess) - overlap)
        assignment = (iou >= MIN_IOU).astype(float) * (min(iou.shape) + 1) + iou
        target_ids, proposal_ids = linear_sum_assignment(assignment, maximize=True)
        hits = sum(iou[i, j] >= MIN_IOU for i, j in zip(target_ids, proposal_ids, strict=True))
        outputs.append({"photo": row["id"], "targets": len(truth), "proposals": len(predicted),
                        "hits": int(hits), "oracle_ious": iou.max(axis=1, initial=0.).tolist()})
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    if RUN.exists() or DATA.exists():
        parser.error("Use a fresh run and processed dataset")
    if digest(BASE) != read(DISHSEG / "locked.json")["checkpoint_sha256"] or digest(SAM) != SAM_SHA:
        raise ValueError("Changed public model")
    manifest = source_rows()
    RUN.mkdir()
    write_new(RUN / "protocol.json", {"files": {str(path.relative_to(ROOT)): digest(path) for path in (
        SOURCE / "native_masks_receipt.json", SOURCE / "native_mask_instances_no_weights.json", BASE, SAM,
        ROOT / "scripts/extract_dfood_nonrice_auto_rois.py")}, "script_sha256": digest(Path(__file__)),
        "scope": "Class-free food instance localization. Adapt only on original DFood training participants, "
                 "fixed epoch; separated within-training sanity validation. Reused development native masks read for "
                 "scoring only after all predictions. No named masks, grams, or held-out roles used.",
        "training": OPTIONS, "device": args.device, "iou": MIN_IOU, "threshold": .40})
    write_new(RUN / "assignment.json", manifest)
    make_training(manifest["train"])
    os.environ["YOLO_CONFIG_DIR"] = str(RUN / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import FastSAM, YOLO

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    adapted = YOLO(str(BASE))
    adapted.train(data=str(DATA / "data.yaml"), project=str(RUN), name="adapted", device=args.device, **OPTIONS)
    del adapted
    if args.device == "mps":
        torch.mps.empty_cache()
    weights = RUN / "adapted/weights/last.pt"
    dev = manifest["development"]
    reports = {}
    for name, model, fast in (("fastsam", FastSAM(str(SAM)), True), ("dishseg", YOLO(str(BASE)), False),
                              ("adapted", YOLO(str(weights)), False)):
        detail = compare(model, dev, args.device, fastsam=fast)
        totals = {key: sum(r[key] for r in detail) for key in ("targets", "proposals", "hits")}
        reports[name] = totals | {"rows": detail}
        print(name, totals, flush=True)
    write_new(RUN / "result.json", {"weight_sha256": digest(weights), "reports": reports})


if __name__ == "__main__":
    main()
