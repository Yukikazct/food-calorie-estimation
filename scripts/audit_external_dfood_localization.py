"""Score frozen dish localizers on independently released DFood-TJ instance masks."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from audit_dfood_tj_seg import inventory
from audit_final_dish_localization import SEG_RUN, SEG_WEIGHTS
from audit_open_dish_localization import generate_open
from compare_dish_localizers import geometry
from evaluate_dishseg_pilot import MATCH_IOU, grounding_predictions, yolo_predictions
from foodcal.open_food import OpenFoodRecognizer
from prepare_dish_localizer_expansion import OUTPUT, UniquePhotos, collect_history
from prepare_dishseg_overlap import hard_pairs
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, stable_key, write_json
from probe_dfood_tj_seg_ranges import ARCHIVE_BYTES, FILE_ID, TAIL_BYTES, CachedRanges
from run_dish_localizer_expansion import load_frozen
from run_dish_mask_localizer import MASK_SIZE, infer_regions, match_masks
from run_dishseg_overlap import START, START_SHA
from train_dish_localizers import validate_data


def instance_targets(mask):
    if mask.mode != "L":
        raise ValueError("Expected a grayscale ordinal instance mask")
    values = np.asarray(mask)
    width, height = mask.size
    resized = np.asarray(mask.resize((MASK_SIZE, MASK_SIZE), resample=Image.Resampling.NEAREST))
    objects, masks = [], []
    for instance in np.unique(values):
        if instance == 0:
            continue
        rows, cols = np.where(values == instance)
        objects.append({"bbox": [int(cols.min()) / width, int(rows.min()) / height,
                                 (int(cols.max()) + 1) / width, (int(rows.max()) + 1) / height],
                        "source_label": f"instance_{int(instance)}"})
        masks.append(resized == instance)
    if not objects:
        raise ValueError("No visible instance pixels in source mask")
    return objects, np.asarray(masks, dtype=bool)


def mask_matches(regions, predicted, truth, threshold):
    chosen = sorted((index for index, item in enumerate(regions) if item["score"] >= threshold),
                    key=lambda index: -regions[index]["score"])
    return len(match_masks(predicted[chosen], truth))


def verified_pairs(raw, source, *, allow_probe=False):
    manifest = json.loads(source.read_text())
    tail = raw / "tail.bin"
    skip = manifest.get("skip", 0 if allow_probe else -1)
    if (manifest["file_id"] != FILE_ID or manifest["tail_sha256"] != digest_file(tail)
            or manifest["sampled_pairs"] != len(manifest["sample_ids"]) or not manifest["sample_ids"]
            or skip < (0 if allow_probe else 1)):
        raise ValueError("External sample does not match the frozen post-probe slice")
    cached = {ARCHIVE_BYTES - TAIL_BYTES: tail.read_bytes()}
    for item in manifest["ranges"]:
        path = raw / f"entry_{item['offset']}.bin"
        if digest_file(path) != item["sha256"] or path.stat().st_size != item["size"]:
            raise ValueError(f"Raw archive bytes changed: {path}")
        cached[item["offset"]] = path.read_bytes()
    with ZipFile(CachedRanges(cached)) as archive:
        images, masks = inventory(archive)
        ordered = sorted(images.keys() & masks.keys(), key=stable_key)
        if ordered[skip:skip + manifest["sampled_pairs"]] != manifest["sample_ids"]:
            raise ValueError("External sample differs from the declared archive slice")
        for expected, entry in zip(manifest["sample_ids"], manifest["sample"], strict=True):
            if (expected != entry["id"] or entry["image_member"] != images[expected].filename
                    or entry["mask_member"] != masks[expected].filename):
                raise ValueError("External image-mask pairing differs from the official archive")
            image_bytes = archive.read(images[expected])
            mask_bytes = archive.read(masks[expected])
            if sha256(image_bytes).hexdigest() != entry["image_sha256"] or sha256(mask_bytes).hexdigest() != entry["mask_sha256"]:
                raise ValueError("External photo or mask bytes differ from the audit")
            yield entry, image_bytes, mask_bytes


def dishseg_history():
    pilot, base = validate_data()
    history, _ = collect_history(pilot, base)
    for rows in load_frozen(OUTPUT).values():
        history.extend(rows)
    final_audit = ROOT / "data/processed/dish_localizer_final_audit_v1"
    last_index = json.loads((final_audit / "protocol.json").read_text())
    for name, report in last_index["strata"].items():
        path = final_audit / f"{name}.json"
        if digest_file(path) != report["sha256"]:
            raise ValueError("Earlier audit data changed")
        history.extend(json.loads(path.read_text()))
    return history


def import_pairs(raw, source, dataset):
    known = UniquePhotos(dishseg_history())
    dataset.mkdir()
    parts, mask_arrays, rejected = {"single": [], "multiple": []}, {}, []
    (dataset / "images").mkdir()
    for entry, image_bytes, mask_bytes in verified_pairs(raw, source):
        expected = entry["id"]
        with Image.open(BytesIO(image_bytes)) as source_image, Image.open(BytesIO(mask_bytes)) as mask:
            image = source_image.convert("RGB")
            if image.size != mask.size:
                raise ValueError(f"External image-mask shape mismatch: {expected}")
            pixel_hash = difference_hash(image)
            if not known.add(entry["image_member"], entry["image_sha256"], pixel_hash):
                rejected.append(expected)
                continue
            if not mask.getbbox():
                rejected.append(expected)
                continue
            objects, masks = instance_targets(mask)
            key = "single" if len(objects) == 1 else "multiple"
            path = f"images/{expected}.jpg"
            image.thumbnail((640, 640))
            image.save(dataset / path, quality=95)
            parts[key].append({"id": expected, "path": path, "sha256": digest_file(dataset / path),
                               "source_sha256": entry["image_sha256"], "dhash": f"{pixel_hash:016x}",
                               "objects": objects, "hard_pairs": hard_pairs(objects)})
            mask_arrays[expected] = masks
    parts = {name: rows for name, rows in parts.items() if rows}
    write_json(dataset / "manifest.json", parts)
    write_json(dataset / "protocol.json", {"source_sample_sha256": digest_file(source), "manifest_sha256": digest_file(dataset / "manifest.json"),
               "rejected_duplicate_or_empty": rejected, "scope": "Distinct release, not confirmed independent capture sites; no dish names"})
    return parts, mask_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, output = args.data_output.resolve(), args.output.resolve()
    if dataset.exists() or output.exists() or not dataset.is_relative_to(ROOT / "data/processed") or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use fresh processed data and run directories")
    parts, masks = import_pairs(args.raw.resolve(), args.sample.resolve(), dataset)
    locked_path = SEG_RUN / "locked.json"
    locked = json.loads(locked_path.read_text())
    if digest_file(SEG_WEIGHTS) != locked["checkpoint_sha256"] or digest_file(START) != START_SHA:
        raise ValueError("Frozen detector checkpoint changed")
    threshold = locked["selected"]["threshold"]
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(5)
    recognizer = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    grounding = ROOT / "models/grounding-dino-tiny"
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "script_sha256": digest_file(Path(__file__)), "mask_locked_sha256": digest_file(locked_path),
               "web": recognizer.metadata, "grounding_weights_sha256": digest_file(grounding / "model.safetensors"),
               "mask_threshold": threshold, "bbox_and_mask_match_iou": MATCH_IOU, "mask_grid": MASK_SIZE,
               "scope": "Exploratory comparison with thresholds fixed upstream; no external label was used for training or calibration"})
    records = generate_open(output, dataset, parts, recognizer)
    del recognizer
    model, reports = YOLO(str(SEG_WEIGHTS)), {}
    for part, rows in parts.items():
        segment = list(infer_regions(rows, dataset, model, "mps", True))
        open_rows = [item for item in records if item["stratum"] == part]
        if [item["id"] for item in open_rows] != [row["id"] for row in rows]:
            raise ValueError("Open detector order changed")
        predictions = {"web_open": [item["predictions"] for item in open_rows],
                       "mask_model": [regions for regions, _ in segment],
                       "original": list(yolo_predictions(rows, dataset, "mps", START)),
                       "grounding": list(grounding_predictions(rows, dataset, "mps"))}
        contour_hits = sum(mask_matches(regions, output_masks, masks[row["id"]], threshold)
                           for row, (regions, output_masks) in zip(rows, segment, strict=True))
        reports[part] = {"box": {name: geometry(rows, proposals, threshold if name == "mask_model" else 0.)
                                 for name, proposals in predictions.items()}, "mask_matches": contour_hits,
                         "open_failed": [item["id"] for item in open_rows if item["error"]]}
        write_json(output / f"{part}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": predictions})
    write_json(output / "metrics.json", {"parts": reports, "threshold": threshold})


if __name__ == "__main__":
    main()
