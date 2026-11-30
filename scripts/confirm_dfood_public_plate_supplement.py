"""Score the frozen 418-meal ellipse view on additional distinct DFood meals."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from confirm_dfood_public_plate_crop import DETECTOR, OPTIONS, OUTPUT as MAIN, protocol_for
from extract_dfood_public_plate_features import ENCODER_BATCH, PlateLocator, detector_identity, encode_single_rgb_batch, photo_view
from replay_dfood_energy_public_replication import locked_manifest
from replay_dfood_training_scale import OUTPUT as SCALE, REPLICATION_COHORT, REPLICATION_RUN
from score_dfood_energy_loss import candidate_map, digest, read, summarize_cohort, utc, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
from study_dfood_public_plate_crop import BASE, DATA, load_heads


ROOT = study.ROOT
OUTPUT = ROOT / "runs/dfood_public_plate_supplement_v1"
MINIMUM_MEALS = 10
IDENTITY_KEYS = ("photo", "meal", "person", "image_sha256", "image_path")


def checked_predictions(run):
    lock = read(run / "prediction_lock.json")
    if digest(run / "predictions.json") != lock["predictions_sha256"] or digest(run / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError(f"Original protocol or predictions changed for {run.name}")
    return read(run / "predictions.json")


def overlap(photo, others, *, people):
    fields = ("meal", "photo", "image_sha256", "group") if people else ("meal", "photo", "image_sha256")
    reasons = [field for field in fields if any(photo[field] == row[field] for row in others)]
    fingerprint = int(photo["dhash"], 16)
    if any((fingerprint ^ int(row["dhash"], 16)).bit_count() <= 5 for row in others):
        reasons.append("dhash")
    return reasons


def freeze(output):
    prior = protocol_for(MAIN)
    original = checked_predictions(MAIN)
    wide = checked_predictions(SCALE)
    if prior["geometry"] != "ellipse" or len(original) != 100 or len(wide) != 107:
        raise ValueError("Expected the two previously sealed 100- and 107-meal studies")
    if [row["photo"] for row in wide] != read(SCALE / "protocol.json")["eligible"]:
        raise ValueError("Earlier 418-meal predictions have a different cohort")
    if [row["photo"] for row in original] != [row["photo"] for row in prior["photos"]]:
        raise ValueError("Earlier 100-meal predictions have a different cohort")
    source = {row["photo"]: row for row in locked_manifest(REPLICATION_COHORT)["rows"]}
    cohorts = study.load_dataset(DATA)
    fitting = [row for role in ("train", "development", "calibration") for row in cohorts[role]]
    admitted, excluded = [], []
    for saved in wide:
        row = source[saved["photo"]]
        if ((saved["person"], saved["meal"], saved["image_sha256"], saved["image_path"])
                != (row["group"], row["meal"], row["image_sha256"], row["path"])):
            raise ValueError("Earlier prediction and replication photo manifest identities differ")
        fitting_reasons = overlap(row, fitting, people=True)
        holdout_reasons = overlap(row, prior["photos"], people=False)
        if fitting_reasons or holdout_reasons:
            excluded.append({"photo": row["photo"], "fitting_or_screening": fitting_reasons, "initial_100": holdout_reasons})
        else:
            admitted.append(row)
    groups = {row["group"] for row in admitted}
    if len(admitted) < MINIMUM_MEALS or len(groups) < 2:
        raise ValueError(f"Only {len(admitted)} eligible meals from {len(groups)} participants. Stop without scoring.")
    for key in ("photo", "meal", "image_sha256"):
        if len({row[key] for row in admitted}) != len(admitted):
            raise ValueError(f"Supplement contains repeated {key}")
    candidate = OPTIONS["ellipse"] / "candidate"
    truth_receipt = REPLICATION_RUN / "score_lock.json"
    paths = (Path(__file__), DATA / "manifest.json", DATA / "menu.json", REPLICATION_COHORT / "manifest.json",
             *(run / name for run in (MAIN, SCALE) for name in ("protocol.json", "prediction_lock.json", "predictions.json")),
             *(candidate / name for name in ("model.json", "baseline.safetensors", "region.safetensors")),
             *(BASE / name for name in ("model.json", "baseline.safetensors", "region.safetensors", "gallery.npz")),
             *(ROOT / "scripts" / name for name in ("confirm_dfood_public_plate_crop.py",
               "extract_dfood_public_plate_features.py", "run_dfood_energy_public.py",
               "score_dfood_energy_loss.py", "score_dfood_set_prediction_heldout.py")),
             truth_receipt)
    output.mkdir(exist_ok=False, parents=True)
    write_new(output / "protocol.json", {
        "frozen_utc": utc(),
        "scope": "Supplemental evaluation of the already selected public 418-meal ellipse model. "
                 "These meals were previously scored for another comparison, and participants may recur in the original 100. "
                 "No model fit, selection, or threshold change is permitted.",
        "identity_exclusions": "Exact meal, photo or SHA-256, or dHash distance <=5, against the original 100 and all "
                               "train/development/calibration photos, plus participant overlap with fitting and screening only.",
        "photos": admitted, "excluded": excluded, "source_meals": len(wide),
        "participants_shared_with_original_100": sorted(groups & {row["group"] for row in prior["photos"]}),
        "detector": prior["detector"], "reference_sha256": read(truth_receipt)["per_meal_sha256"],
        "files_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
    })
    write_new(output / "cohort_lock.json", {"protocol_sha256": digest(output / "protocol.json")})
    print(f"Froze {len(admitted)}/{len(wide)} supplemental meals from {len(groups)} participants before inference")


def locked(output):
    path = output / "protocol.json"
    protocol = read(path)
    if (digest(path) != read(output / "cohort_lock.json")["protocol_sha256"]
            or any(digest(ROOT / name) != sha for name, sha in protocol["files_sha256"].items())):
        raise ValueError("The frozen cohort, forecasts, or model assets changed")
    return protocol


def proposals(codes, probabilities, masses, threshold):
    return [{"food_id": codes[j], "estimated_g": float(masses[j])}
            for j in np.argsort(-probabilities, kind="stable") if probabilities[j] >= threshold and masses[j] > 0]


@torch.inference_mode()
def predict(output):
    protocol = locked(output)
    if (output / "predictions.json").exists() or detector_identity(DETECTOR) != protocol["detector"]:
        raise ValueError("Forecast already exists or the fixed plate locator changed")
    originals = {row["photo"]: row for row in checked_predictions(SCALE)}
    images = protocol["photos"]
    model = read(BASE / "model.json")
    codes = model["codes"]
    full_heads = load_heads(BASE, len(codes))
    full_heads["energy_weighted"] = full_heads["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["group"] for row in images}:
            raise ValueError("A supplemental participant occurs in the gallery")
        scores, grams = study.infer(full_heads, study.encode(images, "cpu"),
                                   gallery["vectors"], gallery["grams"], gallery["people"])
    encoder = study.verified_encoder("cpu")
    locator = PlateLocator(model_dir=DETECTOR, device="cpu")
    heads = load_heads(OPTIONS["ellipse"] / "candidate", len(codes))
    rows = []
    for start in range(0, len(images), ENCODER_BATCH):
        batch = images[start:start + ENCODER_BATCH]
        views, observations = zip(*(photo_view(row, locator) for row in batch), strict=True)
        tokens = torch.from_numpy(encode_single_rgb_batch(views, encoder, "cpu").astype(np.float32))
        regions = tokens[:, 1:]
        features = (regions, torch.ones(regions.shape[:2], dtype=torch.bool), tokens[:, 0])
        prob = (heads["region"](*features).sigmoid() + heads["baseline"].probabilities(*features)).numpy() * .5
        for i, (image, note) in enumerate(zip(batch, observations, strict=True)):
            saved = originals[image["photo"]]
            comparison = saved["proposals"]["418_meals"]
            old_scores = scores["baseline"][start + i]
            mass = grams[start + i]
            expected = proposals(codes, old_scores, mass, model["threshold"])
            if expected != comparison:
                raise ValueError(f"Recomputed full 418-meal view differs from the sealed forecasts for {image['photo']}")
            new = proposals(codes, prob[i], mass, model["threshold"])
            rows.append({key: saved[key] for key in IDENTITY_KEYS}
                        | {"proposals": {"full": comparison, "ellipse": new}, "plate": note})
        print(f"Supplemental ellipse {len(rows)}/{len(images)}", flush=True)
    write_new(output / "predictions.json", rows)
    write_new(output / "prediction_lock.json", {"protocol_sha256": digest(output / "protocol.json"),
                                               "predictions_sha256": digest(output / "predictions.json")})


def score(output):
    protocol = locked(output)
    rows = checked_predictions(output)
    if [row["photo"] for row in rows] != [row["photo"] for row in protocol["photos"]]:
        raise ValueError("Forecast photo ordering differs from the supplemental cohort")
    truth_path = REPLICATION_RUN / "per_meal.json"
    if digest(truth_path) != protocol["reference_sha256"]:
        raise ValueError("Previously verified official scale records changed")
    truth = {row["photo"]: {int(code): grams for code, grams in row["weighed"].items()} for row in read(truth_path)}
    density = {row["id"]: row["kcal_per_100g"] / 100. for row in read(DATA / "menu.json")}
    evaluated = []
    for row in rows:
        if digest(ROOT / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"Source photo changed: {row['photo']}")
        full, crop = (candidate_map(row["proposals"][name]) for name in ("full", "ellipse"))
        if any(full[code] != crop[code] for code in full.keys() & crop):
            raise ValueError("Both views must use the same portion estimates")
        errors = {arm: evaluate_photo(truth[row["photo"]], row["proposals"][name], density)
                  for arm, name in (("baseline", "full"), ("energy_weighted", "ellipse"))}
        evaluated.append(row | {"errors": errors})
    summary = summarize_cohort(evaluated)
    report = {
        "meals": len(rows), "people": summary["people"], "source_meals": protocol["source_meals"],
        "participants_shared_with_original_100": len(protocol["participants_shared_with_original_100"]),
        "plate_found": sum(row["plate"]["plate_box"] is not None for row in rows),
        "metrics": {"full": summary["metrics"]["baseline"], "ellipse": summary["metrics"]["energy_weighted"]},
        "paired_ellipse_minus_full_95": summary["paired_weighted_minus_baseline_95"],
        "scope": protocol["scope"],
    }
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*IDENTITY_KEYS, "view", *COLUMNS])
        table.writeheader()
        for row in evaluated:
            for name, arm in (("full", "baseline"), ("ellipse", "energy_weighted")):
                table.writerow({key: row[key] for key in IDENTITY_KEYS} | {"view": name} | row["errors"][arm])
    write_new(output / "metrics.json", report)
    write_new(output / "score_lock.json", {"prediction_lock_sha256": digest(output / "prediction_lock.json"),
                                           "reference_sha256": digest(truth_path), "metrics_sha256": digest(output / "metrics.json"),
                                           "per_meal_sha256": digest(output / "per_meal.csv")})
    print(f"Scored {len(rows)} frozen supplemental meal pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "predict": predict, "score": score}[args.step](args.output.resolve())
