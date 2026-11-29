"""Compare the two existing unweighted DFood models on the same eligible replication photos."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

import run_dfood_energy_public as study
from replay_dfood_energy_public_replication import locked_manifest
from score_dfood_energy_loss import digest, read, summarize_cohort, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo


ROOT = study.ROOT
LARGE_DATA = ROOT / "data/processed/dfood_energy_public_676"
LARGE_RUN = ROOT / "runs/dfood_energy_public_676"
REPLICATION_COHORT = ROOT / "data/processed/dfood_energy_public_replication_v2"
REPLICATION_RUN = ROOT / "runs/dfood_energy_public_replication_v2"
OUTPUT = ROOT / "runs/dfood_training_scale_v1"


def inputs():
    return (
        Path(__file__), *study.protocol_files(LARGE_DATA), REPLICATION_COHORT / "manifest.json",
        REPLICATION_RUN / "predictions.json", REPLICATION_RUN / "prediction_lock.json",
        REPLICATION_RUN / "score_lock.json", LARGE_RUN / "model.json", LARGE_RUN / "baseline.safetensors",
        LARGE_RUN / "region.safetensors", LARGE_RUN / "gallery.npz",
    )


@torch.inference_mode()
def predict(output):
    hashes = {str(path): digest(path) for path in inputs()}
    larger_spec = read(LARGE_RUN / "model.json")
    if (larger_spec["inputs_sha256"] != {str(path): digest(path) for path in study.protocol_files(LARGE_DATA)}
            or any(digest(LARGE_RUN / file) != sha for file, sha in larger_spec["assets_sha256"].items())):
        raise ValueError("The 418-meal train artifacts are no longer the original frozen model")
    replica = locked_manifest(REPLICATION_COHORT)["rows"]
    same_group = {row["photo"]: row for row in replica}
    previous_gate = read(REPLICATION_RUN / "score_lock.json")
    if digest(REPLICATION_RUN / "prediction_lock.json") != previous_gate["prediction_lock_sha256"]:
        raise ValueError("Original replication scoring lock differs")
    if (digest(REPLICATION_RUN / "predictions.json") !=
            read(REPLICATION_RUN / "prediction_lock.json")["predictions_sha256"]):
        raise ValueError("Original replication forecasts differ")
    small_rows = read(REPLICATION_RUN / "predictions.json")
    if {row["photo"] for row in small_rows} != same_group.keys():
        raise ValueError("Replication forecast and manifest contain different photos")
    small = {row["photo"]: row for row in small_rows}
    larger_cohorts = study.load_dataset(LARGE_DATA)
    prior = [row for role in ("train", "development", "calibration") for row in larger_cohorts[role]]
    known_people = {row["group"] for row in prior}
    known_photos = {row["photo"] for row in prior}
    known_meals = {row["meal"] for row in prior}
    known_hashes = {row["image_sha256"] for row in prior}
    known_visual = [int(row["dhash"], 16) for row in prior]
    included, excluded = [], []
    for row in replica:
        if (row["group"] in known_people or row["photo"] in known_photos or row["meal"] in known_meals
                or row["image_sha256"] in known_hashes
                or any((int(row["dhash"], 16) ^ value).bit_count() <= 5 for value in known_visual)):
            excluded.append(row["photo"])
        else:
            included.append(row)
    if not included or len({row["group"] for row in included}) < 2:
        raise ValueError("No eligible multi-participant replication cohort remains")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "scope": "Diagnostic comparison, same photos as the previous 109-meal replication. "
                 "Both arms use unweighted training, the same DINOv2 configuration and a 0.50 cutoff. "
                 "Only eligibility exclusion is identity/near-duplicate overlap with the larger model's "
                 "training, development or calibration rows. Training sample, menu coverage and reference "
                 "gallery size may all contribute to any difference. No model selection uses this score.",
        "inputs_sha256": hashes, "eligible": [row["photo"] for row in included], "excluded": excluded,
    })
    size = len(larger_spec["codes"])
    heads = {"region": study.RegionBags(size), "baseline": study.SetDishHead(size, 4)}
    for name, model in heads.items():
        model.load_state_dict(load_file(str(LARGE_RUN / f"{name}.safetensors")))
        model.eval()
    heads["energy_weighted"] = heads["baseline"]
    with np.load(LARGE_RUN / "gallery.npz", allow_pickle=False) as gallery:
        scores, mass = study.infer(heads, study.encode(included, "cpu"), gallery["vectors"],
                                   gallery["grams"], gallery["people"])
    predictions = []
    for index, row in enumerate(included):
        original = small[row["photo"]]
        if (original["image_sha256"], original["meal"], original["person"]) != (
                row["image_sha256"], row["meal"], row["group"]):
            raise ValueError("Replication identity changed")
        prob = scores["baseline"][index]
        large = [
            {"food_id": larger_spec["codes"][column], "estimated_g": float(mass[index, column])}
            for column in np.argsort(-prob, kind="stable")
            if prob[column] >= larger_spec["threshold"] and mass[index, column] > 0
        ]
        predictions.append({key: original[key] for key in ("photo", "person", "meal", "image_sha256", "image_path")}
                           | {"proposals": {"80_meals": original["proposals"]["baseline"], "418_meals": large}})
    write_new(output / "predictions.json", predictions)
    write_new(output / "prediction_lock.json", {"protocol_sha256": digest(output / "protocol.json"),
                                                "predictions_sha256": digest(output / "predictions.json")})


def score(output):
    protocol = read(output / "protocol.json")
    lock = read(output / "prediction_lock.json")
    if (digest(output / "protocol.json") != lock["protocol_sha256"]
            or digest(output / "predictions.json") != lock["predictions_sha256"]
            or any(digest(Path(path)) != sha for path, sha in protocol["inputs_sha256"].items())):
        raise ValueError("Prediction or source lock differs")
    rows = read(output / "predictions.json")
    if [row["photo"] for row in rows] != protocol["eligible"]:
        raise ValueError("Eligible meals differ from the frozen list")
    existing_truth = REPLICATION_RUN / "per_meal.json"
    if digest(existing_truth) != read(REPLICATION_RUN / "score_lock.json")["per_meal_sha256"]:
        raise ValueError("Previously scored official scale records changed")
    weighed = {row["photo"]: {int(code): grams for code, grams in row["weighed"].items()}
               for row in read(existing_truth)}
    densities = {row["id"]: row["kcal_per_100g"] / 100 for row in read(LARGE_DATA / "menu.json")}
    results = []
    for row in rows:
        if digest(ROOT / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"RGB image differs: {row['photo']}")
        errors = {name: evaluate_photo(weighed[row["photo"]], items, densities)
                  for name, items in row["proposals"].items()}
        results.append(row | {"errors": {"baseline": errors["80_meals"], "energy_weighted": errors["418_meals"]}})
    summary = summarize_cohort(results)
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=["photo", "meal", "person", "training_meals", *COLUMNS])
        table.writeheader()
        for row in results:
            for group, name in ((80, "baseline"), (418, "energy_weighted")):
                table.writerow({key: row[key] for key in ("photo", "meal", "person")}
                               | {"training_meals": group} | row["errors"][name])
    write_new(output / "metrics.json", {
        "meals": len(results), "people": summary["people"], "excluded": protocol["excluded"],
        "metrics": {"80_meals": summary["metrics"]["baseline"], "418_meals": summary["metrics"]["energy_weighted"]},
        "paired_418_minus_80_95": summary["paired_weighted_minus_baseline_95"],
        "predictions_sha256": lock["predictions_sha256"], "reference_sha256": digest(existing_truth),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"predict": predict, "score": score}[options.step](options.output.resolve())
