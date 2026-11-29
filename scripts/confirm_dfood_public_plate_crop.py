"""Select a passing plate view using development/calibration, then score 100 locked photos."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from extract_dfood_public_plate_features import (
    ENCODER_BATCH, PlateLocator, detector_identity, encode_single_rgb_batch, photo_view,
)
from extract_dfood_public_plate_rect_features import rectangle_view
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
from study_dfood_public_plate_crop import ARMS, BASE, DATA, ROLES, load_heads, locked as locked_candidate


ROOT = study.ROOT
OPTIONS = {"ellipse": ROOT / "runs/dfood_public_plate_crop_v1",
           "rectangle": ROOT / "runs/dfood_public_plate_crop_rect_v1"}
DETECTOR = ROOT / "models/grounding-dino-tiny"
OUTPUT = ROOT / "runs/dfood_public_plate_holdout_v1"


def candidate_statistics(path):
    cache = locked_candidate(path)
    scoring = path / "score_lock.json"
    paths = [scoring, path / "metrics.json", path / "prediction_lock.json",
             path / "candidate/model.json", cache / "receipt.json"]
    lock = read(scoring)
    if (lock["metrics_sha256"] != digest(paths[1]) or lock["prediction_lock_sha256"] != digest(paths[2])
            or digest(paths[3]) != read(paths[2])["candidate_sha256"]):
        raise ValueError(f"Scored candidate changed: {path}")
    result = read(paths[1])
    cohorts = [result["cohorts"][role] for role in ROLES]
    eligible = result["eligible"] and all(row["eligible"] and all(row["gate"].values()) for row in cohorts)
    totals = [row["metrics"]["plate_crop"] for row in cohorts]
    return {"eligible": eligible,
            "pooled_mae_kcal": sum(r["meal_abs_kcal"] for r in totals) / sum(r["meals"] for r in totals),
            "files_sha256": {str(path): digest(path) for path in paths}}


def freeze(out):
    candidates = {geometry: candidate_statistics(path) for geometry, path in OPTIONS.items()}
    eligible = [name for name, record in candidates.items() if record["eligible"]]
    if not eligible:
        raise ValueError("Neither geometry passed the development and calibration criteria")
    selected = min(eligible, key=lambda name: (candidates[name]["pooled_mae_kcal"], name))
    cohorts = study.load_dataset(DATA)
    photos = cohorts["heldout"]
    prior = [row for role in ("train", *ROLES) for row in cohorts[role]]
    for key in ("group", "photo", "meal", "image_sha256"):
        if {r[key] for r in photos} & {r[key] for r in prior}:
            raise ValueError(f"Heldout and earlier photos share {key}")
    known_dhash = [int(r["dhash"], 16) for r in prior]
    if any((int(row["dhash"], 16) ^ prior).bit_count() <= 5 for row in photos for prior in known_dhash):
        raise ValueError("Heldout image is near a training or screening image")
    counts = read(DATA / "audit.json")["cohorts"]["heldout"]
    if len(photos) != 100 or len({r["group"] for r in photos}) != counts["participants"]:
        raise ValueError("Unexpected denominator in the frozen 100-meal role")
    candidate_dir = OPTIONS[selected] / "candidate"
    paths = (
        Path(__file__), ROOT / "scripts/extract_dfood_public_plate_features.py",
        ROOT / "scripts/extract_dfood_public_plate_rect_features.py", ROOT / "foodcal/chinese_portions.py",
        ROOT / "foodcal/detection.py", ROOT / "foodcal/dfood_visual.py", ROOT / "foodcal/dino_patch_features.py",
        ROOT / "scripts/study_dfood_public_plate_crop.py", ROOT / "scripts/score_dfood_energy_loss.py",
        *study.protocol_files(DATA), BASE / "model.json", BASE / "baseline.safetensors",
        BASE / "region.safetensors", BASE / "gallery.npz", candidate_dir / "model.json",
        candidate_dir / "baseline.safetensors", candidate_dir / "region.safetensors",
    )
    spec = read(candidate_dir / "model.json")
    if any(digest(candidate_dir / file) != sha for file, sha in spec["heads_sha256"].items()):
        raise ValueError("The candidate changed since screening")
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "protocol.json", {
        "selection": "Choose one geometry with lower meal kcal, no higher inclusive grams and no more missed "
                     "dishes in both screening cohorts. Choose the lowest pooled screening meal kcal MAE.",
        "scope": "The pre-existing 100 public-DFood holdout identities are isolated from this comparison's fitting "
                 "and screening. Some photos were reused in other research; the geometry is chosen before its "
                 "own paired holdout prediction. Use one shared full-RGB weighed mass gallery.",
        "geometry": selected, "screening": candidates, "holdout_counts": counts, "photos": photos,
        "input_sha256": {str(path): digest(path) for path in paths}, "detector": detector_identity(DETECTOR),
        "weight_reference_sha256": digest(DATA / "heldout_truth.json"),
    })
    print(f"Selected {selected}; froze {len(photos)} photos before inference", flush=True)


def protocol_for(out):
    protocol = read(out / "protocol.json")
    if (any(digest(Path(path)) != expected for path, expected in protocol["input_sha256"].items())
            or {name: candidate_statistics(path) for name, path in OPTIONS.items()} != protocol["screening"]):
        raise ValueError("A frozen candidate, source file, or screening score changed")
    return protocol


@torch.inference_mode()
def predict(out):
    protocol = protocol_for(out)
    if (out / "predictions.json").exists():
        raise ValueError("The paired holdout prediction already exists")
    if detector_identity(DETECTOR) != protocol["detector"]:
        raise ValueError("The plate detector assets changed")
    geometry = protocol["geometry"]
    rows = protocol["photos"]
    base_spec = read(BASE / "model.json")
    head = load_heads(BASE, len(base_spec["codes"]))
    head["energy_weighted"] = head["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["group"] for row in rows}:
            raise ValueError("A heldout participant occurs in the weighed gallery")
        base_scores, masses = study.infer(head, study.encode(rows, "cpu"), gallery["vectors"],
                                          gallery["grams"], gallery["people"])
    detector = PlateLocator(model_dir=DETECTOR, device="cpu")
    encoder = study.verified_encoder("cpu")
    encoded, observations = [], []
    started = perf_counter()
    for offset in range(0, len(rows), ENCODER_BATCH):
        views = []
        for row in rows[offset:offset + ENCODER_BATCH]:
            image, rec = photo_view(row, detector)
            if geometry == "rectangle":
                image, rec = rectangle_view(row, rec)
            views.append(image)
            observations.append(rec)
        encoded.append(encode_single_rgb_batch(views, encoder, "cpu").astype(np.float32))
        print(f"Holdout {geometry}: {min(offset + ENCODER_BATCH, len(rows))}/{len(rows)}", flush=True)
    tokens = torch.from_numpy(np.concatenate(encoded))
    regions = tokens[:, 1:]
    features = (regions, torch.ones(regions.shape[:2], dtype=torch.bool), tokens[:, 0])
    heads = load_heads(OPTIONS[geometry] / "candidate", len(base_spec["codes"]))
    selection = (heads["region"](*features).sigmoid().numpy()
                 + heads["baseline"].probabilities(*features).numpy()) * .5
    records = []
    for i, row in enumerate(rows):
        proposals = {}
        for arm, scores in (("baseline", base_scores["baseline"][i]), ("plate_crop", selection[i])):
            proposals[arm] = [{"food_id": base_spec["codes"][j], "estimated_g": float(masses[i, j])}
                              for j in np.argsort(-scores, kind="stable")
                              if scores[j] >= base_spec["threshold"] and masses[i, j] > 0]
        records.append({"role": "heldout", "photo": row["photo"], "person": row["group"], "meal": row["meal"],
                        "image_path": row["path"], "image_sha256": row["image_sha256"], "proposals": proposals,
                        "plate": observations[i]})
    write_new(out / "predictions.json", records)
    write_new(out / "prediction_lock.json", {"predictions_sha256": digest(out / "predictions.json"),
                                             "protocol_sha256": digest(out / "protocol.json"),
                                             "localization_and_encoding_seconds": perf_counter() - started})


def score(out):
    protocol = protocol_for(out)
    lock = read(out / "prediction_lock.json")
    if (digest(out / "predictions.json") != lock["predictions_sha256"]
            or digest(out / "protocol.json") != lock["protocol_sha256"]):
        raise ValueError("Paired holdout predictions changed")
    rows = read(out / "predictions.json")
    for plan, row in zip(protocol["photos"], rows, strict=True):
        if ((plan["photo"], plan["group"], plan["meal"], plan["image_sha256"])
                != (row["photo"], row["person"], row["meal"], row["image_sha256"])
                or digest(ROOT / row["image_path"]) != row["image_sha256"]):
            raise ValueError("Sealed holdout photo identity changed")
    source = DATA / "heldout_truth.json"
    reference, density, reference_sha = weighed_references({"truth": str(source)}, rows, read(DATA / "menu.json"))
    if (reference_sha != protocol["weight_reference_sha256"] or
            sum(map(len, reference.values())) != protocol["holdout_counts"]["measured_portions"]):
        raise ValueError("Frozen official weighed reference differs")
    ready = []
    for row in rows:
        actual = reference[row["photo"]]
        errors = {arm: evaluate_photo(actual, row["proposals"][arm], density) for arm in ARMS}
        ready.append(row | {"errors": {"baseline": errors["baseline"], "energy_weighted": errors["plate_crop"]}})
    result = summarize_cohort(ready)
    result["metrics"]["plate_crop"] = result["metrics"].pop("energy_weighted")
    result["paired_crop_minus_baseline_95"] = result.pop("paired_weighted_minus_baseline_95")
    result["gate"]["no_extra_misses"] = result["metrics"]["plate_crop"]["missed"] <= result["metrics"]["baseline"]["missed"]
    result["eligible"] = all(result["gate"].values())
    with (out / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=["photo", "meal", "person", "arm", *COLUMNS])
        table.writeheader()
        for row in ready:
            for arm, key in (("baseline", "baseline"), ("plate_crop", "energy_weighted")):
                table.writerow({k: row[k] for k in ("photo", "meal", "person")}
                               | {"arm": arm} | row["errors"][key])
    latency = [row["plate"]["detect_seconds"] for row in rows]
    write_new(out / "metrics.json", {
        "geometry": protocol["geometry"], "cohorts": {"heldout": result}, "eligible": result["eligible"],
        "plate_found": sum(row["plate"]["plate_box"] is not None for row in rows),
        "p50_detection_s": float(np.median(latency)), "p95_detection_s": float(np.percentile(latency, 95)),
        "truth_sha256": reference_sha,
    })
    write_new(out / "score_lock.json", {
        "prediction_lock_sha256": digest(out / "prediction_lock.json"), "metrics_sha256": digest(out / "metrics.json"),
        "per_meal_sha256": digest(out / "per_meal.csv"),
    })
    print(f"Selected plate crop passed all holdout point-estimate guards: {result['eligible']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "predict", "score"))
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "predict": predict, "score": score}[args.step](args.output.resolve())
