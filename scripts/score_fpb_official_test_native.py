"""Score a complete, sealed FPB official-test prediction directory against original labels."""

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from audit_direct_vlm_fpb_test import label_blobs, signature, tree
from audit_public_portion_targets import summarize
from prepare_fpb_official_test_replay import OUT, ROOT, read, seal, sha256
from study_fpb_detected_mass import match


def original_center_match():
    # Only the author's matching function is needed. Top-level code in their script loads a CUDA model.
    archive = OUT / "upstream.zip"
    if sha256(archive.read_bytes()) != "cd7e564f1d96302cf20b9a3a5ca92a126dae87af6297abf129857ba66e5f07fa":
        raise ValueError("Original FPB source archive digest differs")
    with ZipFile(archive) as package:
        source = next(name for name in package.namelist() if name.count("/") == 1 and
                      name.endswith("/calculate_weight_MAE.py"))
        function = next(node for node in ast.parse(package.read(source)).body
                        if isinstance(node, ast.FunctionDef) and node.name == "match")
    scope = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), source, "exec"), scope)
    return scope["match"]


def annotations(raw, width, height):
    truth = []
    for line in raw.decode("utf-8").splitlines():
        cls, cx, cy, w, h, grams = map(float, line.split())
        truth.append({"source_class_id": int(cls), "raw_g": grams,
                      "center": [cx*width, cy*height],
                      "bbox": [cx-w/2, cy-h/2, cx+w/2, cy+h/2]})
    return truth


def bootstrap_groups(images, targets, blobs):
    # Collapse views sharing a food/portion name, identical RGB or complete positive label vector.
    # Untiered beverages have no physical IDs: use their common whole-food name conservatively.
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    result = {}
    for photo in images:
        name = photo["photo"]
        target = targets[name]
        food = target["group"] or name.lower().split("_rgb")[0] + "::untiered"
        first = root(("group", food))
        keys = [("rgb", photo["lfs_sha256"])]
        vector = signature(blobs[target["label_blob"]])
        if vector:
            keys.append(("weights", vector))
        for k in keys:
            parent[root(k)] = first
        result[name] = first
    return {k: root(value) for k, value in result.items()}


def score(predictions, digests):
    images = read(OUT / "images.json")
    targets = {row["photo"]: row for row in read(OUT / "targets.json")}
    release = tree("test")
    official_names = {name[7:] for name in release if name.startswith("images/")}
    if set(targets) != official_names or set(targets) != {row["photo"] for row in images} or len(targets) != len(images):
        raise ValueError("Image and source-target membership differ")
    blobs = label_blobs(t["label_blob"] for t in targets.values())
    groups = bootstrap_groups(images, targets, blobs)
    receipts = read(digests)
    if set(receipts) != {row["lfs_sha256"] for row in images}:
        raise ValueError("Sealed outputs must cover every official test RGB")

    counts = Counter()
    author_match = original_center_match()
    author, strict, complete, author_grams = [], [], [], []
    by_class = defaultdict(list)
    for image in images:
        name, digest = image["photo"], image["lfs_sha256"]
        target = targets[name]
        if (image["blob_id"] != release["images/" + name]
                or target["label_blob"] != release["labels/" + Path(name).with_suffix(".txt").name]):
            raise ValueError(f"RGB or label mapping differs from the author's test tree: {name}")
        raw = blobs[target["label_blob"]]
        source = (predictions / (digest + ".json")).read_bytes()
        if sha256(raw) != target["label_sha256"] or sha256(source) != receipts[digest]:
            raise ValueError(f"Changed predictions or annotation: {name}")
        result = json.loads(source)
        if result["rgb_sha256"] != digest:
            raise ValueError(f"Wrong RGB at {name}")
        with Image.open(ROOT / image["local_path"]) as original:
            size = original.size[::-1] if original.getexif().get(274) in (5, 6, 7, 8) else original.size
        if size != (result["width"], result["height"]):
            raise ValueError(f"Source pixel dimensions differ for {name}")
        guesses = result["regions"]
        truth = annotations(raw, result["width"], result["height"])
        group = groups[name]
        costs = np.array([[r["raw_g"], r["fused_g"]] for r in guesses], dtype=float).reshape(-1, 2)
        if not np.isfinite(costs).all():
            raise ValueError(f"Missing or non-finite predicted mass for {name}")
        centers = np.array([r["bbox_xyxy"] for r in guesses], dtype=float).reshape(-1, 2, 2).mean(axis=1)
        selected = set()
        counts.update(photos=1, detections=len(guesses), empty_predictions=not guesses,
                      truth=len(truth), positive_grams=sum(t["raw_g"] > 0 for t in truth))
        matched_centers = []
        for item_index, item in enumerate(truth):
            grams = item["raw_g"]
            if not guesses or grams == -1:
                continue
            distances = np.linalg.norm(centers - item["center"], axis=1)
            nearest = int(distances.argmin())
            if distances[nearest] < 50:
                errors = abs(costs[nearest] - grams)
                author.append((group, 1, *errors))
                author_grams.append(grams)
                counts["center_wrong_classes"] += guesses[nearest]["source_class_id"] != item["source_class_id"]
                counts["center_reused_predictions"] += nearest in selected
                selected.add(nearest)
                matched_centers.append((item_index, nearest))
        _, _, truth_indices, prediction_indices = author_match([[r["center"]] for r in truth],
                                                                [[center] for center in centers])
        source_pairs = [(int(i), int(j)) for i, j in zip(truth_indices, prediction_indices, strict=True)
                        if truth[i]["raw_g"] != -1]
        if source_pairs != matched_centers:
            raise ValueError(f"Center pairs differ from original evaluation code: {name}")

        pairs = match(truth, guesses)
        photo_cost = np.zeros(2)
        for pair in pairs:
            item = truth[pair["truth"]]
            if item["raw_g"] > 0:
                errors = abs(costs[pair["guess"]] - item["raw_g"])
                strict.append((group, 1, *errors))
                by_class[item["source_class_id"]].append(errors)
                photo_cost += errors
        if all(t["raw_g"] > 0 for t in truth):
            matched_labels = {p["truth"] for p in pairs}
            matched_guesses = {p["guess"] for p in pairs}
            for i, item in enumerate(truth):
                if i not in matched_labels:
                    photo_cost += item["raw_g"]
            for i in range(len(guesses)):
                if i not in matched_guesses:
                    photo_cost += abs(costs[i])
            complete.append((group, len(truth), *photo_cost))
            counts.update(complete_photos=1, complete_tp=len(pairs),
                          complete_fn=len(truth)-len(pairs), complete_fp=len(guesses)-len(pairs))
    center = summarize(author)
    span = max(author_grams) - min(author_grams)
    center.update(min_g=min(author_grams), max_g=max(author_grams),
                  raw_normalized=center["original_g"]/span, fused_normalized=center["fusion_g"]/span)
    return {"source_revision": "53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f",
            "digests_sha256": sha256(digests.read_bytes()), "counts": dict(counts),
            "conservative_source_groups": len(set(groups.values())),
            "all_center_pairs_reproduced_from_upstream_script": True,
            "author_center": center, "same_class_iou": summarize(strict),
            "complete_including_misses_and_extras": summarize(complete),
            "common_classes_with_strict_matches": len(by_class)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=OUT / "predictions_by_sha256")
    parser.add_argument("--digests", type=Path, default=OUT / "prediction_digests.json")
    parser.add_argument("--output", type=Path, default=OUT / "score.json")
    args = parser.parse_args()
    result = score(args.predictions, args.digests)
    seal(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
