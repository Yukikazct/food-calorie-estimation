"""Audit frozen DFood ellipse and full-image pipelines under fixed input perturbations."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

import run_dfood_energy_public as study
from confirm_dfood_public_plate_crop import (
    ARMS, BASE, DATA, DETECTOR, OPTIONS, OUTPUT as CONFIRMED, load_heads, protocol_for,
)
from extract_dfood_public_plate_features import (
    ENCODER_BATCH, PlateLocator, detector_identity, encode_single_rgb_batch,
)
from foodcal.chinese_portions import plate_box
from foodcal.dfood_visual import possible_lcd
from infer_dfood_region_bags import prep_plate
from prepare_chinese_portions import food_table
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, TRUTH_SHA256, evaluate_photo, official_scale


ROOT = study.ROOT
OUTPUT = ROOT / "runs/dfood_public_plate_robustness_v1"
CONDITIONS = {
    "original": "Unmodified, with EXIF orientation applied. Verify exact ordered suggestions and grams.",
    "jpeg_q60": "EXIF-oriented RGB encoded as JPEG quality 60, explicit 4:2:0 subsampling, then decoded.",
    "edge_trim": "Lossless crop of floor(8% × height) from the top and floor(10% × width) from the left.",
    "neutral_border": "Lossless constant RGB (124,116,104) border of floor(10% × dimension) on each side.",
}


def source_state():
    frozen = protocol_for(CONFIRMED)
    paths = {name: CONFIRMED / name for name in (
        "protocol.json", "predictions.json", "prediction_lock.json", "metrics.json", "score_lock.json",
    )}
    fingerprints = {name: digest(path) for name, path in paths.items()}
    predicted = read(paths["prediction_lock.json"])
    scored = read(paths["score_lock.json"])
    metrics = read(paths["metrics.json"])
    if (frozen["geometry"] != "ellipse" or not metrics["eligible"] or
            predicted["protocol_sha256"] != fingerprints["protocol.json"] or
            predicted["predictions_sha256"] != fingerprints["predictions.json"] or
            scored["prediction_lock_sha256"] != fingerprints["prediction_lock.json"] or
            scored["metrics_sha256"] != fingerprints["metrics.json"]):
        raise ValueError("The passed, sealed ellipse comparison is required")
    return frozen, fingerprints


def freeze(output):
    frozen, fingerprints = source_state()
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "source_sha256": fingerprints, "auditor_sha256": digest(Path(__file__)),
        "conditions": CONDITIONS, "arms": list(ARMS), "counts": frozen["holdout_counts"],
        "scope": "All 100 confirmed public DFood-TJ holdout photos. Each perturbation is independent. "
                 "No examples, retraining, thresholds, inference settings or methods are selected on the results.",
        "matched_processing": "Original CPU Grounding DINO plate localization on the transformed image. "
                               "The ellipse-trained heads use that crop, or the transformed full-RGB features "
                               "if localization does not yield one usable plate. Same full-RGB query features "
                               "for the baseline heads and both arms' shared nine-person gallery; same recipes.",
        "scoring": "Seal all four predictions before reading weighed answers. Recompute errors against the "
                   "official same-photo recipes and weighed grams. Trim can hide a dish but the reference is "
                   "always the original complete meal. Contrast ellipse minus full-RGB within each condition "
                   "and transformed minus original separately per model. Participant paired bootstrap, 4000 "
                   "draws, NumPy seed 20261126. Intervals are descriptive on this reused cohort.",
    })
    print(f"Registered all {len(frozen['photos'])} photos and three fixed perturbations", flush=True)


def checked_protocol(output):
    protocol = read(output / "protocol.json")
    frozen, fingerprints = source_state()
    if (protocol["source_sha256"] != fingerprints or protocol["auditor_sha256"] != digest(Path(__file__))
            or protocol["conditions"] != CONDITIONS or protocol["arms"] != list(ARMS)
            or protocol["counts"] != frozen["holdout_counts"]):
        raise ValueError("The registered audit or its confirmed source changed")
    return protocol, frozen


def transform(image, condition):
    width, height = image.size
    if condition == "original":
        return image
    if condition == "jpeg_q60":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=60, subsampling=2)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    if condition == "edge_trim":
        return image.crop((width // 10, height * 8 // 100, width, height))
    if condition == "neutral_border":
        return ImageOps.expand(image, border=(width // 10, height // 10), fill=(124, 116, 104))
    raise ValueError(f"Unknown registered condition: {condition}")


def masked_view(image):
    pixels = np.array(image)
    pixels[possible_lcd(pixels)] = (122, 117, 106)
    return Image.fromarray(pixels)


def features(images, encoder):
    tokens = torch.from_numpy(encode_single_rgb_batch(images, encoder, "cpu").astype(np.float32))
    grid = tokens[:, 1:]
    return grid, torch.ones(grid.shape[:2], dtype=torch.bool), tokens[:, 0]


def image_id(row):
    return row["photo"], row["person"], row["meal"], row["image_sha256"]


def checked_rows(rows, frozen):
    expected = [(r["photo"], r["group"], r["meal"], r["image_sha256"]) for r in frozen["photos"]]
    if [image_id(r) for r in rows] != expected or len(expected) != 100:
        raise ValueError("The audit must preserve all 100 paired photograph identities and their order")


@torch.inference_mode()
def predict_condition(condition, rows, detector, encoder, heads, gallery, codes, threshold):
    records = []
    for start in range(0, len(rows), ENCODER_BATCH):
        metadata = []
        full, cropped = [], []
        for row in rows[start:start + ENCODER_BATCH]:
            path = ROOT / row["path"]
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
                raise ValueError(f"Changed original photo: {path}")
            with Image.open(io.BytesIO(payload)) as raw:
                image = transform(ImageOps.exif_transpose(raw).convert("RGB"), condition)
            full_view = masked_view(image)
            box = plate_box(image, detector)
            local_view = masked_view(prep_plate(image, box)[0]) if box is not None else full_view
            full.append(full_view)
            cropped.append(local_view)
            metadata.append({
                "photo": row["photo"], "person": row["group"], "meal": row["meal"],
                "image_sha256": row["image_sha256"], "plate_box": box,
                "transformed_size": list(image.size),
                "transformed_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            })
        scores, masses = study.infer(heads["baseline"], features(full, encoder),
                                    gallery["vectors"], gallery["grams"], gallery["people"])
        patches = features(cropped, encoder)
        local_head = heads["plate_crop"]
        ellipse_scores = ((local_head["region"](*patches).sigmoid()
                           + local_head["baseline"].probabilities(*patches)) * .5).numpy()
        for i, row in enumerate(metadata):
            row["proposals"] = {
                arm: [{"food_id": codes[j], "estimated_g": float(masses[i, j])}
                      for j in np.argsort(-probabilities, kind="stable")
                      if probabilities[j] >= threshold and masses[i, j] > 0]
                for arm, probabilities in (("baseline", scores["baseline"][i]), ("plate_crop", ellipse_scores[i]))
            }
        records.extend(metadata)
        if len(records) % 32 == 0 or len(records) == len(rows):
            print(f"{condition}: {len(records)}/{len(rows)} paired forecasts", flush=True)
    return records


def untouched_parity(rows):
    original = read(CONFIRMED / "predictions.json")
    mismatches = []
    for actual, archived in zip(rows, original, strict=True):
        if (image_id(actual) != image_id(archived) or actual["proposals"] != archived["proposals"]
                or actual["plate_box"] != archived["plate"]["plate_box"]):
            mismatches.append(actual["photo"])
    if mismatches:
        raise ValueError(f"The original control differs from archived ordered forecasts or boxes: {mismatches}")


def predict(output):
    _, frozen = checked_protocol(output)
    receipt = output / "prediction_lock.json"
    if receipt.exists():
        raise ValueError("All audit forecasts are already sealed")
    if detector_identity(DETECTOR) != frozen["detector"]:
        raise ValueError("The frozen plate detector changed")
    spec = read(BASE / "model.json")
    codes, threshold = spec["codes"], spec["threshold"]
    if threshold != study.THRESHOLD or codes != read(OPTIONS["ellipse"] / "candidate/model.json")["codes"]:
        raise ValueError("The validated models disagree on threshold or labels")
    heads = {arm: load_heads(path, len(codes)) for arm, path in (
        ("baseline", BASE), ("plate_crop", OPTIONS["ellipse"] / "candidate"),
    )}
    heads["baseline"]["energy_weighted"] = heads["baseline"]["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as archive:
        gallery = {name: archive[name] for name in ("vectors", "grams", "people")}
    if set(gallery["people"]) & {r["group"] for r in frozen["photos"]}:
        raise ValueError("A heldout participant occurs in the shared gallery")
    detector = PlateLocator(model_dir=DETECTOR, device="cpu")
    encoder = study.verified_encoder("cpu")
    fingerprints = {}
    for condition in CONDITIONS:
        path = output / f"{condition}.json"
        cached = output / f"{condition}_forecast_lock.json"
        if not path.exists():
            rows = predict_condition(condition, frozen["photos"], detector, encoder, heads, gallery, codes, threshold)
            checked_rows(rows, frozen)
            if condition == "original":
                untouched_parity(rows)
            write_new(path, rows)
            write_new(cached, {"sha256": digest(path), "protocol_sha256": digest(output / "protocol.json")})
        else:
            lock = read(cached)
            if lock["sha256"] != digest(path) or lock["protocol_sha256"] != digest(output / "protocol.json"):
                raise ValueError(f"The partial forecast changed for {condition}")
            checked_rows(read(path), frozen)
        fingerprints[condition] = digest(path)
    write_new(receipt, {"protocol_sha256": digest(output / "protocol.json"), "forecasts_sha256": fingerprints})


def paired(first, second):
    rows = []
    for before, after in zip(first, second, strict=True):
        if before[0] != after[0]:
            raise ValueError("Cannot pair error rows with mismatched participants")
        rows.append({"person": before[0], "errors": {"baseline": before[1], "energy_weighted": after[1]}})
    result = summarize_cohort(rows)
    return (
        (result["metrics"]["baseline"], result["metrics"]["energy_weighted"]),
        result["paired_weighted_minus_baseline_95"],
    )


def score(output):
    _, frozen = checked_protocol(output)
    lock = read(output / "prediction_lock.json")
    if lock["protocol_sha256"] != digest(output / "protocol.json") or set(lock["forecasts_sha256"]) != set(CONDITIONS):
        raise ValueError("All input conditions must be sealed before scoring")
    predictions = {}
    for condition, expected in lock["forecasts_sha256"].items():
        path = output / f"{condition}.json"
        if digest(path) != expected:
            raise ValueError(f"Sealed forecasts changed for {condition}")
        predictions[condition] = read(path)
        checked_rows(predictions[condition], frozen)
    untouched_parity(predictions["original"])
    source = DATA / "heldout_truth.json"
    menu = read(DATA / "menu.json")
    truth, density, source_hash = weighed_references({"truth": str(source)}, predictions["original"], menu)
    scale = official_scale(set(truth))
    source_densities = food_table()
    if (source_hash != frozen["weight_reference_sha256"]
            or any(truth[photo] != {code: float(grams) for code, grams in items.items()}
                   for photo, items in scale.items())
            or any(abs(density[code] * 100 - source_densities[code]["kcal_per_100g"]) > 1e-10 for code in density)
            or sum(map(len, truth.values())) != frozen["holdout_counts"]["measured_portions"]):
        raise ValueError("The measured portions or energy densities differ from the official source")
    errors = {condition: {arm: [] for arm in ARMS} for condition in CONDITIONS}
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=["condition", "photo", "person", "meal", "plate_found", "arm", *COLUMNS])
        table.writeheader()
        for condition, rows in predictions.items():
            for row in rows:
                for arm in ARMS:
                    values = evaluate_photo(truth[row["photo"]], row["proposals"][arm], density)
                    errors[condition][arm].append((row["person"], values))
                    table.writerow({k: row[k] for k in ("photo", "person", "meal")} |
                                   {"condition": condition, "arm": arm, "plate_found": row["plate_box"] is not None} |
                                   values)
    report = {"counts": frozen["holdout_counts"], "original_exact_parity": len(truth),
              "official_workbook_sha256": TRUTH_SHA256, "conditions": {}}
    for condition, current in errors.items():
        totals, contrast = paired(current["baseline"], current["plate_crop"])
        report["conditions"][condition] = {
            "plate_found": sum(r["plate_box"] is not None for r in predictions[condition]),
            "metrics": dict(zip(ARMS, totals, strict=True)),
            "ellipse_minus_full_rgb_paired_95": contrast,
            "transformed_minus_original_paired_95": {
                arm: paired(errors["original"][arm], current[arm])[1] for arm in ARMS
            },
        }
        print(
            f"{condition}: {report['conditions'][condition]['plate_found']}/100 plates, "
            + " / ".join(f"{stats['meal_mae_kcal']:.2f} kcal, {stats['inclusive_g']:.2f} g/portion" for stats in totals),
            flush=True,
        )
    write_new(output / "metrics.json", report)
    write_new(output / "score_lock.json", {
        "prediction_lock_sha256": digest(output / "prediction_lock.json"), "truth_sha256": source_hash,
        "metrics_sha256": digest(output / "metrics.json"), "per_meal_sha256": digest(output / "per_meal.csv"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "predict": predict, "score": score}[args.step](args.output.resolve())
