"""Swap the two frozen recognition heads and mass galleries on the same 107 photos."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

import replay_dfood_training_scale as scale
import run_dfood_energy_public as study
from replay_dfood_energy_public_replication import ORIGINAL_RUN, frozen_model, locked_manifest
from score_dfood_energy_loss import digest, read, summarize_cohort, write_new
from score_dfood_set_prediction_heldout import evaluate_photo


OUTPUT = study.ROOT / "runs/dfood_scale_components_v1"
COMBINATIONS = {"80_head_80_gallery": (80, 80), "80_head_418_gallery": (80, 418),
                "418_head_80_gallery": (418, 80), "418_head_418_gallery": (418, 418)}
COMPARISONS = (
    ("80_head_80_gallery", "80_head_418_gallery"),
    ("80_head_418_gallery", "418_head_418_gallery"),
    ("80_head_80_gallery", "418_head_80_gallery"),
    ("418_head_80_gallery", "418_head_418_gallery"),
)


def head_scores(run, spec, features):
    size = len(spec["codes"])
    heads = {"region": study.RegionBags(size), "baseline": study.SetDishHead(size, 4)}
    for name, model in heads.items():
        model.load_state_dict(load_file(str(run / f"{name}.safetensors")))
        model.eval()
    heads["energy_weighted"] = heads["baseline"]
    with np.load(run / "gallery.npz", allow_pickle=False) as gallery:
        scores, mass = study.infer(heads, features, gallery["vectors"], gallery["grams"], gallery["people"])
    return scores["baseline"], mass


@torch.inference_mode()
def predict(output):
    small, _, _ = frozen_model()
    large = read(scale.LARGE_RUN / "model.json")
    specs = {80: small, 418: large}
    original = scale.OUTPUT / "predictions.json"
    locks = read(scale.OUTPUT / "prediction_lock.json")
    if (digest(original) != locks["predictions_sha256"]
            or digest(scale.OUTPUT / "protocol.json") != locks["protocol_sha256"]):
        raise ValueError("Existing 107-meal predictions changed")
    source = read(scale.OUTPUT / "protocol.json")
    if any(digest(Path(path)) != sha for path, sha in source["inputs_sha256"].items()):
        raise ValueError("Existing training-scale inputs changed")
    if small["threshold"] != large["threshold"]:
        raise ValueError("Both recognition heads must have the same original threshold")
    threshold = small["threshold"]
    base = read(original)
    index = {row["photo"]: row for row in locked_manifest(scale.REPLICATION_COHORT)["rows"]}
    rows = [index[row["photo"]] for row in base]
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "prediction_sha256": digest(original), "scale_lock_sha256": digest(scale.OUTPUT / "prediction_lock.json"),
        "source_sha256": digest(Path(__file__)), "source_meals": len(rows), "combinations": COMBINATIONS,
        "scope": "Post hoc same-image component check. Reuse scores and mass lookup without fitting, "
                 "recomputing identical native combinations before the two swaps. A proposed code absent "
                 "from the paired gallery is recorded as lacking a weight and is omitted from gram and kcal totals.",
    })
    features = study.encode(rows, "cpu")
    available = {n: head_scores(run, specs[n], features) for n, run in ((80, ORIGINAL_RUN), (418, scale.LARGE_RUN))}
    outputs = []
    for i, row in enumerate(rows):
        forecast, gaps = {}, {}
        for name, (head, gallery) in COMBINATIONS.items():
            score = available[head][0][i]
            codes = specs[head]["codes"]
            weights = dict(zip(specs[gallery]["codes"], available[gallery][1][i], strict=True))
            candidates = [codes[j] for j in np.argsort(-score, kind="stable") if score[j] >= threshold]
            forecast[name] = [{"food_id": code, "estimated_g": float(weights[code])} for code in candidates
                              if weights.get(code, 0) > 0]
            gaps[name] = [code for code in candidates if weights.get(code, 0) <= 0]
        original_predictions = base[i]["proposals"]
        for key, old in (("80_head_80_gallery", "80_meals"), ("418_head_418_gallery", "418_meals")):
            native = [{k: item[k] for k in ("food_id", "estimated_g")} for item in original_predictions[old]]
            if forecast[key] != native:
                raise ValueError(f"Native score and grams failed to reproduce for {row['photo']}")
        outputs.append({key: base[i][key] for key in ("photo", "person", "meal", "image_path", "image_sha256")}
                       | {"proposals": forecast, "missing_reference_food_ids": gaps})
    write_new(output / "predictions.json", outputs)
    write_new(output / "prediction_lock.json", {"prediction_sha256": digest(output / "predictions.json"),
                                                "protocol_sha256": digest(output / "protocol.json")})


def score(output):
    lock = read(output / "prediction_lock.json")
    path = output / "predictions.json"
    if (digest(path) != lock["prediction_sha256"] or digest(output / "protocol.json") != lock["protocol_sha256"]
            or digest(Path(__file__)) != read(output / "protocol.json")["source_sha256"]):
        raise ValueError("A frozen component comparison input changed")
    rows = read(path)
    measured = scale.REPLICATION_RUN / "per_meal.json"
    if digest(measured) != read(scale.REPLICATION_RUN / "score_lock.json")["per_meal_sha256"]:
        raise ValueError("Official replication score or reference changed")
    truth = {row["photo"]: {int(code): grams for code, grams in row["weighed"].items()} for row in read(measured)}
    density = {entry["id"]: entry["kcal_per_100g"] / 100 for entry in read(scale.LARGE_DATA / "menu.json")}
    results = [row | {"errors": {name: evaluate_photo(truth[row["photo"]], guesses, density)
                                 for name, guesses in row["proposals"].items()}} for row in rows]
    comparisons = []
    all_metrics = {}
    for first, second in COMPARISONS:
        report = summarize_cohort([row | {"errors": {"baseline": row["errors"][first],
                                                     "energy_weighted": row["errors"][second]}} for row in results])
        all_metrics[first], all_metrics[second] = report["metrics"]["baseline"], report["metrics"]["energy_weighted"]
        comparisons.append({"first": first, "second": second,
                            "paired_second_minus_first_95": report["paired_weighted_minus_baseline_95"]})
    write_new(output / "metrics.json", {
        "meals": len(rows), "people": len({row["person"] for row in rows}), "metrics": all_metrics,
        "missing_reference_proposals": {
            name: sum(len(row["missing_reference_food_ids"][name]) for row in rows) for name in COMBINATIONS
        },
        "comparisons": comparisons, "prediction_sha256": digest(path), "reference_sha256": digest(measured),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"predict": predict, "score": score}[options.stage](options.output.resolve())
