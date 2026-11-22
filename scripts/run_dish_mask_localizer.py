"""Train an instance-mask localizer from DishSeg's real visible contours."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from compare_dish_localizers import GATE, THRESHOLDS, calibrate, compare, geometry
from evaluate_dishseg_pilot import MATCH_IOU, counts, yolo_predictions
from prepare_dish_localizer_expansion import OUTPUT as EXPANSION
from prepare_dishseg_pilot import ANNOTATIONS_SHA, ROOT, SOURCE, annotations_for_image, digest_file, write_json
from run_dish_localizer_expansion import AUDIT_NAMES, COMPACT, COMPACT_EVAL, load_frozen
from run_dishseg_overlap import START, START_SHA


SEG_WEIGHTS = SOURCE / "yolo11n-seg.pt"
SEG_SHA = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
MASK_SIZE = 256


def normalize_polygon(segmentation, width, height):
    if not isinstance(segmentation, list) or len(segmentation) != 1:
        raise ValueError("Expected one polygon per source annotation")
    coordinates = segmentation[0]
    if len(coordinates) < 6 or len(coordinates) % 2 or not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Invalid source polygon")
    points = [(min(1., max(0., left / width)), min(1., max(0., top / height)))
              for left, top in zip(coordinates[::2], coordinates[1::2], strict=True)]
    if len(set(points)) < 3:
        raise ValueError("Empty source polygon")
    return points


def source_contours(parts):
    path = SOURCE / "instances_train.json"
    if digest_file(path) != ANNOTATIONS_SHA:
        raise ValueError("Train annotation archive changed")
    source = json.loads(path.read_text())
    images = {item["file_name"]: item for item in source["images"]}
    categories = {item["id"]: item["name"] for item in source["categories"]}
    annotations = defaultdict(list)
    for annotation in source["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    contours = {}
    for rows in parts.values():
        for row in rows:
            image = images[row["source_name"]]
            size = image["width"], image["height"]
            records = annotations[image["id"]]
            expected = [{key: obj[key] for key in ("bbox", "source_label")} for obj in row["objects"]]
            if annotations_for_image(records, categories, size) != expected or row["id"] in contours:
                raise ValueError(f"Contour-to-box correspondence changed: {row['id']}")
            contours[row["id"]] = [normalize_polygon(annotation["segmentation"], *size) for annotation in records]
    return contours


def prepare_labels(expansion, dataset, rows, contours):
    dataset.mkdir()
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (dataset / kind / split).mkdir(parents=True)
    signatures = {}
    for row in rows:
        (dataset / row["path"]).hardlink_to(expansion / row["path"])
        label = dataset / row["label"]
        polygons = contours[row["id"]]
        label.write_text("".join("0 " + " ".join(f"{value:.8f}" for point in polygon for value in point) + "\n"
                                 for polygon in polygons))
        signatures[row["label"]] = digest_file(label)
    write_json(dataset / "data.yaml", {"path": str(dataset), "train": "images/train", "val": "images/val", "names": ["food"]})
    write_json(dataset / "label_hashes.json", signatures)


def draw_masks(polygons):
    masks = []
    for polygon in polygons:
        canvas = Image.new("1", (MASK_SIZE, MASK_SIZE))
        ImageDraw.Draw(canvas).polygon([(round(left * (MASK_SIZE - 1)), round(top * (MASK_SIZE - 1)))
                                        for left, top in polygon], fill=1)
        masks.append(np.asarray(canvas, dtype=bool))
    return np.asarray(masks, dtype=bool)


def match_masks(proposals, truth):
    remaining = set(range(len(truth)))
    matches = set()
    for proposal in proposals:
        best = (0., -1)
        for target in remaining:
            intersection = np.count_nonzero(proposal & truth[target])
            if intersection:
                best = max(best, (intersection / np.count_nonzero(proposal | truth[target]), target))
        if best[0] >= MATCH_IOU:
            remaining.remove(best[1])
            matches.add(best[1])
    return matches


def infer_regions(rows, dataset, model, device, extract_masks):
    import cv2

    for start in range(0, len(rows), 12):
        paths = [str(dataset / row["path"]) for row in rows[start:start + 12]]
        output = model.predict(paths, device=device, imgsz=384, conf=min(THRESHOLDS) - .01, iou=.7,
                               max_det=12, retina_masks=True, verbose=False)
        for path, result in zip(paths, output, strict=True):
            if path != result.path:
                raise ValueError("Unexpected segmentation output order")
            boxes = result.boxes.cpu()
            regions = [{"bbox": box, "score": score} for box, score in zip(boxes.xyxyn.tolist(), boxes.conf.tolist(), strict=True)]
            masks = np.empty((0, MASK_SIZE, MASK_SIZE), dtype=bool)
            if extract_masks and regions:
                if result.masks is None or len(result.masks) != len(regions):
                    raise ValueError("Mask outputs do not match box count")
                masks = np.asarray([cv2.resize(mask, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST) != 0
                                    for mask in result.masks.data.byte().cpu().numpy()])
            yield regions, masks


def evaluate_masks(rows, predicted, contours, threshold):
    totals = {name: {"matched": 0, "overlap_matched": 0} for name in ("mask", "same_detection_rectangle")}
    predictions, truth, overlap_targets = 0, 0, 0
    for row, (proposals, masks) in zip(rows, predicted, strict=True):
        chosen = sorted((index for index, item in enumerate(proposals) if item["score"] >= threshold),
                        key=lambda index: -proposals[index]["score"])
        rectangles = []
        for index in chosen:
            left, top, right, bottom = proposals[index]["bbox"]
            rectangles.append([(left, top), (right, top), (right, bottom), (left, bottom)])
        targets = draw_masks(contours[row["id"]])
        strong = {index for pair in row["hard_pairs"] for index in pair}
        for name, candidates in (("mask", masks[chosen]), ("same_detection_rectangle", draw_masks(rectangles))):
            matches = match_masks(candidates, targets)
            totals[name]["matched"] += len(matches)
            totals[name]["overlap_matched"] += len(matches & strong)
        predictions += len(chosen)
        truth += len(targets)
        overlap_targets += len(strong)
    return {name: {**counts(value["matched"], predictions, truth), "strong_overlap": {
                   "matched": value["overlap_matched"], "targets": overlap_targets,
                   "recall": value["overlap_matched"] / overlap_targets if overlap_targets else None}}
            for name, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", type=Path, default=EXPANSION)
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()
    expansion, dataset, output = args.expansion.resolve(), args.data_output.resolve(), args.output.resolve()
    if (output.exists() or not output.is_relative_to(ROOT / "runs")
            or not dataset.is_relative_to(ROOT / "data/processed")):
        parser.error("Use a fresh run directory and a dataset under data/processed")
    if digest_file(SEG_WEIGHTS) != SEG_SHA or digest_file(START) != START_SHA:
        raise ValueError("A pretrained checkpoint changed")
    parts = load_frozen(expansion)
    contours = source_contours(parts)
    if args.trained is None:
        prepare_labels(expansion, dataset, parts["train_and_dev"], contours)
    source_manifest_sha = digest_file(expansion / "protocol.json")
    label_manifest_sha = digest_file(dataset / "label_hashes.json")
    checkpoint = output / "segmentation/weights/last.pt"
    replay_metadata = {}
    if args.trained is not None:
        previous = args.trained.resolve()
        previous_protocol = json.loads((previous / "protocol.json").read_text())
        previous_locked = json.loads((previous / "locked.json").read_text())
        checkpoint = previous / "segmentation/weights/last.pt"
        if (previous_protocol["input_dataset_sha256"] != source_manifest_sha
                or previous_protocol["label_manifest_sha256"] != label_manifest_sha
                or previous_protocol["seg_initialization_sha256"] != SEG_SHA
                or digest_file(checkpoint) != previous_locked["checkpoint_sha256"]):
            raise ValueError("Prior segmentation checkpoint or training data do not match")
        replay_metadata = {"training_protocol_sha256": digest_file(previous / "protocol.json"),
                           "replayed_checkpoint_sha256": digest_file(checkpoint)}
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    torch.set_num_threads(5)
    settings.update({key: False for key in ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "hub") if key in settings})
    compact = json.loads((COMPACT / "protocol.json").read_text())
    common = {**compact["common"], "device": args.device, "overlap_mask": False}
    dev_reference = json.loads((COMPACT_EVAL / "development.json").read_text())["original"]
    write_json(output / "protocol.json", {"input_dataset_sha256": source_manifest_sha,
               "script_sha256": digest_file(Path(__file__)), "source_annotations_sha256": ANNOTATIONS_SHA,
               "label_manifest_sha256": label_manifest_sha, "seg_initialization_sha256": SEG_SHA,
               "original_sha256": START_SHA, "training": common, "checkpoint": "last.pt", "thresholds": THRESHOLDS,
               "gate": GATE, "mask_match_iou": MATCH_IOU, "mask_grid": MASK_SIZE, "retina_masks": True,
               "scope": "research only; not deployed", **replay_metadata})
    if args.trained is None:
        model = YOLO(str(SEG_WEIGHTS))
        model.train(data=str(dataset / "data.yaml"), project=str(output), name="segmentation", **common)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    model = YOLO(str(checkpoint))
    dev = [row for row in parts["train_and_dev"] if row["split"] == "val"]
    dev_proposals = [boxes for boxes, _ in infer_regions(dev, expansion, model, args.device, False)]
    selected, grid = calibrate(dev, dev_proposals, dev_reference)
    threshold = selected["threshold"]
    write_json(output / "locked.json", {"checkpoint_sha256": digest_file(checkpoint), "selected": selected, "grid": grid})
    reports = {}
    for name in AUDIT_NAMES:
        rows = parts[name]
        start = perf_counter()
        predicted = list(infer_regions(rows, expansion, model, args.device, True))
        seconds = perf_counter() - start
        proposals = [boxes for boxes, _ in predicted]
        reference = list(yolo_predictions(rows, expansion, args.device, START))
        reports[name] = {"box_reference": geometry(rows, reference), "box_segmentation": geometry(rows, proposals, threshold),
                         "mask_metrics": evaluate_masks(rows, predicted, contours, threshold), "seconds": seconds}
        write_json(output / f"{name}_boxes.json", {"ids": [row["id"] for row in rows], "predictions": proposals})
        np.savez_compressed(output / f"{name}_masks.npz", **{row["id"]: np.packbits(masks, axis=2)
                            for row, (_, masks) in zip(rows, predicted, strict=True)})
        print(f"{name}: {reports[name]}", flush=True)
    gate = compare({name: item["box_reference"] for name, item in reports.items()},
                   {name: item["box_segmentation"] for name, item in reports.items()})
    write_json(output / "metrics.json", {"strata": reports, "threshold": threshold, "box_gate": gate})


if __name__ == "__main__":
    main()
