"""Compare full RGB grids with localized plate grids, keeping the mass estimator fixed."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file, save_file
import torch

import run_dfood_energy_public as study
from extract_dfood_public_plate_features import load_features, load_receipt
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo


ROOT = study.ROOT
DATA = ROOT / "data/processed/dfood_energy_public_676"
BASE = ROOT / "runs/dfood_energy_public_676"
CACHE = ROOT / "runs/dfood_public_plate_features_v1"
OUTPUT = ROOT / "runs/dfood_public_plate_crop_v1"
ROLES = ("development", "calibration")
ARMS = ("baseline", "plate_crop")


def freeze(output, cache):
    baseline = read(BASE / "model.json")
    locked_inputs = {str(path): digest(path) for path in study.protocol_files(DATA)}
    if baseline["inputs_sha256"] != locked_inputs:
        raise ValueError("Expanded full-RGB baseline has different source data")
    if any(digest(BASE / file) != sha for file, sha in baseline["assets_sha256"].items()):
        raise ValueError("An expanded baseline checkpoint changed")
    paths = (Path(__file__), ROOT / "scripts/extract_dfood_public_plate_features.py",
             ROOT / "scripts/score_dfood_energy_loss.py", BASE / "model.json",
             BASE / "evaluation/score_lock.json", BASE / "baseline.safetensors",
             BASE / "region.safetensors", BASE / "gallery.npz")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "inputs_sha256": locked_inputs | {str(path): digest(path) for path in paths},
        "cache": str(cache),
        "scope": "Use the identical unweighted training recipe, DINOv2 checkpoint, seeds and reporting "
                 "threshold for both recognizers. Compare full-RGB patches against automatic plate patches. "
                 "When a plate is ambiguous or absent, the challenger receives the same full-RGB patches. "
                 "Compute both arms' grams from the original full-RGB query and shared nine-person gallery.",
        "model": {"threshold": study.THRESHOLD, "seed": study.SEED, "region_epochs": study.REGION_EPOCHS,
                  "set_epochs": study.SET_EPOCHS},
        "gate": "Lower whole-meal kcal MAE, no increase in inclusive grams, and no extra missed dishes "
                "in development and calibration independently, before any holdout review.",
    })


def locked(output):
    protocol = read(output / "protocol.json")
    if any(digest(Path(path)) != sha for path, sha in protocol["inputs_sha256"].items()):
        raise ValueError("A frozen model or source input changed")
    return Path(protocol["cache"])


def fit(output):
    cache = locked(output)
    candidate_dir = output / "candidate"
    if candidate_dir.exists():
        raise ValueError("Choose a new study output directory")
    rows = study.load_dataset(DATA)["train"]
    codes, grams = study.load_training_truth(DATA, rows)
    nutrients = {row["id"]: row["kcal_per_100g"] for row in read(DATA / "menu.json")}
    density = np.asarray([nutrients[code] for code in codes])
    people = np.asarray([row["group"] for row in rows])
    features = load_features(DATA, cache, ("train",))
    heads, _ = study.fit_heads(features, grams, people, np.arange(len(rows)), density)
    candidate_dir.mkdir(exist_ok=False)
    for name in ("region", "baseline"):
        save_file(heads[name].state_dict(), str(candidate_dir / f"{name}.safetensors"))
    write_new(candidate_dir / "model.json", {
        "protocol_sha256": digest(output / "protocol.json"),
        "codes": codes, "train_meals": len(rows), "features": load_receipt(cache),
        "heads_sha256": {path.name: digest(path) for path in candidate_dir.glob("*.safetensors")},
    })


def load_heads(root, n_classes):
    heads = {"region": study.RegionBags(n_classes), "baseline": study.SetDishHead(n_classes, 4)}
    for name, head in heads.items():
        head.load_state_dict(load_file(str(root / f"{name}.safetensors")))
        head.eval()
    return heads


@torch.inference_mode()
def predict(output):
    cache = locked(output)
    if (output / "predictions.json").is_file():
        raise ValueError("Paired predictions were already frozen")
    candidate = output / "candidate"
    trained = read(candidate / "model.json")
    if (trained["protocol_sha256"] != digest(output / "protocol.json")
            or trained["features"] != load_receipt(cache)
            or any(digest(candidate / name) != sha for name, sha in trained["heads_sha256"].items())):
        raise ValueError("Challenger features or weights changed")
    cohorts = study.load_dataset(DATA)
    rows = [row for role in ROLES for row in cohorts[role]]
    codes = read(BASE / "model.json")["codes"]
    if codes != trained["codes"]:
        raise ValueError("Both arms must use the same labels")
    base_heads = load_heads(BASE, len(codes))
    base_heads["energy_weighted"] = base_heads["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["group"] for row in rows}:
            raise ValueError("A scoring participant occurs in the shared gallery")
        base_scores, masses = study.infer(base_heads, study.encode(rows, "cpu"), gallery["vectors"],
                                          gallery["grams"], gallery["people"])
    cropped = load_features(DATA, cache, ROLES)
    if len(cropped[0]) != len(rows):
        raise ValueError("Plate feature row count differs")
    heads = load_heads(candidate, len(codes))
    crop_scores = (heads["region"](*cropped).sigmoid().numpy()
                   + heads["baseline"].probabilities(*cropped).numpy()) * .5
    predictions = []
    for i, row in enumerate(rows):
        arms = {}
        for name, logits in (("baseline", base_scores["baseline"][i]), ("plate_crop", crop_scores[i])):
            arms[name] = [{"food_id": codes[j], "estimated_g": float(masses[i, j])}
                          for j in np.argsort(-logits, kind="stable")
                          if logits[j] >= study.THRESHOLD and masses[i, j] > 0]
        predictions.append({"role": row["role"], "photo": row["photo"], "person": row["group"],
                            "meal": row["meal"], "image_path": row["path"], "image_sha256": row["image_sha256"],
                            "proposals": arms})
    write_new(output / "predictions.json", predictions)
    write_new(output / "prediction_lock.json", {"predictions_sha256": digest(output / "predictions.json"),
                                                "candidate_sha256": digest(candidate / "model.json")})


def score(output):
    locked(output)
    prediction_lock = read(output / "prediction_lock.json")
    prediction_file = output / "predictions.json"
    if (prediction_lock["predictions_sha256"] != digest(prediction_file)
            or prediction_lock["candidate_sha256"] != digest(output / "candidate" / "model.json")):
        raise ValueError("The paired forecasts or candidate were replaced")
    rows = read(prediction_file)
    reference_path, base_file = DATA / "evaluation_truth.json", BASE / "evaluation/predictions.json"
    baseline_lock = read(BASE / "evaluation" / "score_lock.json")
    baseline_prediction_lock = BASE / "evaluation" / "prediction_lock.json"
    if (digest(baseline_prediction_lock) != baseline_lock["prediction_lock_sha256"]
            or digest(base_file) != read(baseline_prediction_lock)["predictions_sha256"]
            or digest(reference_path) != baseline_lock["truth_sha256"]):
        raise ValueError("Expanded baseline forecasts or original reference changed")
    previous = {row["photo"]: row for row in read(base_file)}
    truth, density, truth_hash = weighed_references({"truth": str(reference_path)}, rows, read(DATA / "menu.json"))
    results = []
    for row in rows:
        origin = previous[row["photo"]]
        expected = [{key: part[key] for key in ("food_id", "estimated_g")} for part in origin["proposals"]["baseline"]]
        if (row["proposals"]["baseline"] != expected
                or any(row[k] != origin[k] for k in ("role", "photo", "meal", "person", "image_sha256"))
                or digest(ROOT / row["image_path"]) != row["image_sha256"]):
            raise ValueError(f"Full-RGB control or image changed for {row['photo']}")
        errors = {name: evaluate_photo(truth[row["photo"]], row["proposals"][name], density) for name in ARMS}
        results.append(row | {"errors": errors})

    cohorts = {}
    for role in ROLES:
        summary = summarize_cohort([row | {"errors": {"baseline": row["errors"]["baseline"],
                                                      "energy_weighted": row["errors"]["plate_crop"]}}
                                    for row in results if row["role"] == role])
        summary["metrics"]["plate_crop"] = summary["metrics"].pop("energy_weighted")
        summary["paired_crop_minus_baseline_95"] = summary.pop("paired_weighted_minus_baseline_95")
        summary["gate"]["no_extra_misses"] = (
            summary["metrics"]["plate_crop"]["missed"] <= summary["metrics"]["baseline"]["missed"])
        summary["eligible"] = all(summary["gate"].values())
        cohorts[role] = summary
    identity = ("role", "photo", "person", "meal")
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*identity, "arm", *COLUMNS])
        table.writeheader()
        for row in results:
            for arm in ARMS:
                table.writerow({key: row[key] for key in identity} | {"arm": arm} | row["errors"][arm])
    write_new(output / "metrics.json", {"cohorts": cohorts, "eligible": all(row["eligible"] for row in cohorts.values()),
                                        "truth_sha256": truth_hash, "predictions_sha256": digest(prediction_file)})
    write_new(output / "score_lock.json", {"metrics_sha256": digest(output / "metrics.json"),
                                           "per_meal_sha256": digest(output / "per_meal.csv"),
                                           "prediction_lock_sha256": digest(output / "prediction_lock.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "fit", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    output = args.output.resolve()
    if args.step == "freeze":
        freeze(output, args.cache.resolve())
    else:
        {"fit": fit, "predict": predict, "score": score}[args.step](output)
