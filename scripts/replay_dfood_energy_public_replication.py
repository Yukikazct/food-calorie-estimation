"""Replicate the frozen public DFood energy comparison on additional measured meals."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch

from fetch_dfood_portion_images import fetch_batch
from prepare_dfood_energy_public import (
    DOI, RAW, ROOT, difference_hash, representatives, round_robin, source_inputs, verified_photo,
)
from run_dfood_energy_public import (
    ARMS, ENCODER, ENCODER_HASHES, OUTPUT as ORIGINAL_RUN, RegionBags, SetDishHead, encode, infer, protocol_files,
)
from score_dfood_energy_loss import (
    digest, load_sealed, read, require_development_gate, score_predictions, seal_predictions, utc, write_new,
)


ORIGINAL_DATA = ROOT / "data/processed/dfood_energy_public_130"
COHORT = ROOT / "data/processed/dfood_energy_public_replication_v1"
OUTPUT = ROOT / "runs/dfood_energy_public_replication_v1"
OUTPUT_TRUTH = "heldout_truth.json"
DHASH_CUTOFF = 5


def frozen_model():
    model_path = ORIGINAL_RUN / "model.json"
    spec = read(model_path)
    expected_inputs = {str(path): digest(path) for path in protocol_files(ORIGINAL_DATA)}
    if (spec["inputs_sha256"] != expected_inputs
            or any(digest(ORIGINAL_RUN / name) != sha for name, sha in spec["assets_sha256"].items())
            or spec["encoder_sha256"] != ENCODER_HASHES
            or any(digest(ENCODER / name) != sha for name, sha in ENCODER_HASHES.items())):
        raise ValueError("Original trained model, encoder or inputs no longer match the frozen experiment")

    development = ORIGINAL_RUN / "evaluation"
    provenance = {"scope": spec["scope"], "model_sha256": digest(model_path)}
    require_development_gate(development, provenance)
    heldout = ORIGINAL_RUN / "heldout"
    _, historical, _ = load_sealed(heldout, "heldout", development)
    score_lock = read(heldout / "score_lock.json")
    if (score_lock["metrics_sha256"] != digest(heldout / "metrics.json")
            or score_lock["prediction_lock_sha256"] != digest(heldout / "prediction_lock.json")):
        raise ValueError("Original heldout score lock no longer matches")
    return spec, provenance, historical


def study_hashes():
    paths = (
        Path(__file__).resolve(), ORIGINAL_DATA / "manifest.json", ORIGINAL_DATA / "menu.json",
        ORIGINAL_RUN / "model.json", ORIGINAL_RUN / "evaluation/score_lock.json",
        ORIGINAL_RUN / "heldout/score_lock.json", ROOT / "scripts/prepare_dfood_energy_public.py",
        ROOT / "scripts/fetch_dfood_portion_images.py",
        ROOT / "scripts/score_dfood_energy_loss.py", RAW / "truth_raw_v3.xlsx", RAW / "truth_v3.xls",
        RAW / "directory.bin", RAW.parent / "DFoodTJ-Nutr.zip",
    )
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def source_fingerprints(path, entry, stop, directory, offline):
    if not offline:
        fetch_batch([entry], stop, directory, path.parent)
    payload = path.read_bytes()
    if len(payload) != entry.file_size or crc32(payload) != entry.CRC:
        raise ValueError(f"Source ZIP CRC does not match {path.name}")
    with Image.open(BytesIO(payload)) as source:
        # The official archive labels some valid JPEG images with a .png extension.
        if source.format not in ("PNG", "JPEG") or source.width * source.height > 20_000_000:
            raise ValueError(f"Unsupported official photo format or dimensions: {path.name}")
        image = ImageOps.exif_transpose(source).convert("RGB")
        visual = difference_hash(image)
        pixels = sha256(f"{image.width}x{image.height}/".encode() + image.tobytes()).hexdigest()
    return sha256(payload).hexdigest(), pixels, visual


def freeze(cohort, offline, workers):
    if cohort.exists():
        raise FileExistsError(f"Frozen cohort already exists: {cohort}")
    _, _, heldout = frozen_model()
    originals = read(ORIGINAL_DATA / "manifest.json")["rows"]
    previous = [row for row in originals if row["role"] == "heldout"]
    people = {row["group"] for row in previous}
    if {row["photo"] for row in previous} != {row["photo"] for row in heldout}:
        raise ValueError("Original heldout manifest does not match the scored photos")

    workbook, _, entries, truth, _, directory, stops = source_inputs(offline)
    groups, _ = representatives(workbook, truth)
    image_dir = RAW / "photos"
    image_dir.mkdir(parents=True, exist_ok=True)
    excluded_photos = {row["photo"] for row in originals}
    excluded_meals = {row["meal"] for row in originals}
    seen_sha, seen_pixels, seen_dhash = set(), set(), set()
    for row in originals:
        entry = entries[row["photo"]]
        sha, pixel, visual = verified_photo(ROOT / row["path"], entry, directory, stops[entry.filename], True)
        if sha != row["image_sha256"] or visual != int(row["dhash"], 16):
            raise ValueError(f"Source identity changed in original cohort: {row['photo']}")
        seen_sha.add(sha)
        seen_pixels.add(pixel)
        seen_dhash.add(visual)

    candidates = [
        (meal, row) for meal, row in round_robin(groups, "heldout")
        if row["patient_group"] in people and meal not in excluded_meals and row["id"] not in excluded_photos
    ]
    print(f"Found {len(candidates)} candidate meals among the original heldout participants", flush=True)

    def verify(item):
        meal, row = item
        photo = row["id"]
        path = image_dir / f"{photo}.png"
        entry = entries[photo]
        fingerprints = source_fingerprints(path, entry, stops[entry.filename], directory, offline)
        return meal, row, path, fingerprints

    rows, exclusions = [], Counter()
    measured_portions = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (meal, row, path, (sha, pixels, visual)) in enumerate(pool.map(verify, candidates), start=1):
            if sha in seen_sha or pixels in seen_pixels:
                exclusions["same_image"] += 1
            elif any((visual ^ before).bit_count() <= DHASH_CUTOFF for before in seen_dhash):
                exclusions["near_duplicate"] += 1
            else:
                seen_sha.add(sha)
                seen_pixels.add(pixels)
                seen_dhash.add(visual)
                rows.append({"role": "heldout", "meal": meal, "photo": row["id"], "group": row["patient_group"],
                             "path": path.relative_to(ROOT).as_posix(), "image_sha256": sha, "dhash": f"{visual:016x}"})
                measured_portions += len(row["portions"])
            if index % 20 == 0 or index == len(candidates):
                print(f"Checked {index}/{len(candidates)} source photos, kept {len(rows)}", flush=True)

    counts = {"heldout": [len(rows), len({row["group"] for row in rows}), measured_portions]}
    if counts["heldout"][1] < 2:
        raise ValueError("Expected meals from at least two heldout participants")
    cohort.mkdir(parents=True, exist_ok=False)
    write_new(cohort / "manifest.json", {"source": DOI, "rows": rows, "expected": counts})
    write_new(cohort / "protocol.json", {
        "utc": utc(), "manifest_sha256": digest(cohort / "manifest.json"), "inputs_sha256": study_hashes(),
        "candidate_meals": len(candidates), "duplicate_exclusions": exclusions,
        "selection": "All remaining official one-photo meal representatives from the first public experiment's "
                     "heldout participants, in the original deterministic round-robin order; same source cohort "
                     "with new captures, and the original A/B models and mass retrieval unchanged.",
        "duplicate_check": "Exclude all original meal IDs and photo IDs; reject identical bytes and decoded "
                           "pixels and dHash distance <= 5 against all original and accepted photos.",
    })
    print(f"Frozen {counts['heldout'][0]} meals / {counts['heldout'][1]} people / {measured_portions} portions")


def locked_manifest(cohort):
    protocol = read(cohort / "protocol.json")
    if (digest(cohort / "manifest.json") != protocol["manifest_sha256"]
            or study_hashes() != protocol["inputs_sha256"]):
        raise ValueError("Frozen replication manifest or inputs changed")
    return read(cohort / "manifest.json")


def predict(cohort, output):
    if output.exists():
        raise FileExistsError(f"Replication forecasts already exist: {output}")
    spec, provenance, _ = frozen_model()
    manifest = locked_manifest(cohort)
    heads = {"region": RegionBags(len(spec["codes"])),
             **{arm: SetDishHead(len(spec["codes"]), 4) for arm in ARMS}}
    for name, head in heads.items():
        head.load_state_dict(load_file(str(ORIGINAL_RUN / f"{name}.safetensors")))
        head.eval()
    rows = manifest["rows"]
    with np.load(ORIGINAL_RUN / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["group"] for row in rows}:
            raise ValueError("Replication cannot use reference participants as test participants")
        scores, masses = infer(heads, encode(rows, spec["device"]), gallery["vectors"], gallery["grams"],
                               gallery["people"])
    forecasts = []
    for i, row in enumerate(rows):
        proposals = {}
        for arm in ARMS:
            ordered = np.argsort(-scores[arm][i], kind="stable")
            proposals[arm] = [
                {"food_id": spec["codes"][j], "estimated_g": float(masses[i, j]), "score": float(scores[arm][i, j])}
                for j in ordered if scores[arm][i, j] >= spec["threshold"] and masses[i, j] > 0
            ]
        forecasts.append({"role": row["role"], "photo": row["photo"], "person": row["group"],
                          "meal": row["meal"], "image_path": row["path"], "image_sha256": row["image_sha256"],
                          "proposals": proposals})
    seal_predictions(output, forecasts, provenance, phase="heldout", development=ORIGINAL_RUN / "evaluation",
                     expected=manifest["expected"], truth=cohort / OUTPUT_TRUTH, menu=ORIGINAL_DATA / "menu.json")
    write_new(output / "replication_lock.json", {"cohort_sha256": digest(cohort / "protocol.json"),
              "predictions_sha256": digest(output / "prediction_lock.json")})


def score(cohort, output):
    frozen_model()
    manifest = locked_manifest(cohort)
    lock = read(output / "replication_lock.json")
    if (lock["cohort_sha256"] != digest(cohort / "protocol.json")
            or lock["predictions_sha256"] != digest(output / "prediction_lock.json")):
        raise ValueError("Frozen replication forecasts have changed")
    protocol, forecasts, _ = load_sealed(output, "heldout", ORIGINAL_RUN / "evaluation")
    if (protocol["truth"] != str(cohort / OUTPUT_TRUTH)
            or [(r["photo"], r["person"], r["meal"], r["image_sha256"]) for r in forecasts]
            != [(r["photo"], r["group"], r["meal"], r["image_sha256"]) for r in manifest["rows"]]):
        raise ValueError("Forecasts do not match frozen replication cases")
    _, _, _, official, _, _, _ = source_inputs(offline=True)
    labels = {row["id"]: row for row in official}
    truth = [{key: labels[row["photo"]][key] for key in ("id", "patient_group", "portions")} for row in forecasts]
    truth_path = cohort / OUTPUT_TRUTH
    if truth_path.exists():
        if read(truth_path) != truth:
            raise ValueError("Stored references do not match the official workbook")
    else:
        write_new(truth_path, truth)
    report = score_predictions(output, phase="heldout", development=ORIGINAL_RUN / "evaluation")
    metrics = report["cohorts"]["heldout"]["metrics"]
    print("Whole-meal MAE", {arm: metrics[arm]["meal_mae_kcal"] for arm in ARMS}, "kcal")
    print(f"Replication passed the two point-estimate gates: {report['eligible']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "predict", "score"))
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Freeze using only cached official photos")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    cohort, output = args.cohort.resolve(), args.output.resolve()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.step == "freeze":
        freeze(cohort, args.offline, args.workers)
    elif args.step == "predict":
        predict(cohort, output)
    else:
        score(cohort, output)


if __name__ == "__main__":
    main()
