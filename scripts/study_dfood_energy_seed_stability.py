"""Check the predeclared energy-loss contrast across seeds on development and calibration."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from score_dfood_energy_loss import digest, read, weighed_references, write_new


DATA = study.ROOT / "data/processed/dfood_energy_public_676"
BASELINE = study.ROOT / "runs/dfood_energy_public_676/evaluation"
OUTPUT = study.ROOT / "runs/dfood_energy_seed_stability_v1"
SEEDS = range(26112615, 26112627)
ROLES = ("development", "calibration")


def evaluate(pred, actual, density, cohort):
    predictions, matches = pred[cohort], actual[cohort]
    delta = (predictions - matches).astype(np.float64)
    return {
        "meal_mae_kcal": float(np.abs(delta @ (density / 100)).mean()),
        "inclusive_g": float(np.abs(delta).sum() / np.count_nonzero(matches)),
        "missed": int(np.count_nonzero((matches > 0) & (predictions == 0))),
        "extra": int(np.count_nonzero((matches == 0) & (predictions > 0))),
    }


def run(output):
    lock = read(BASELINE / "score_lock.json")
    prediction_lock = BASELINE / "prediction_lock.json"
    expected_path = BASELINE / "predictions.json"
    if (digest(prediction_lock) != lock["prediction_lock_sha256"]
            or digest(expected_path) != read(prediction_lock)["predictions_sha256"]):
        raise ValueError("Expanded original-seed predictions changed")
    folders = study.load_dataset(DATA)
    train = folders["train"]
    queries = [row for role in ROLES for row in folders[role]]
    menu_path, truth_path = DATA / "menu.json", DATA / "evaluation_truth.json"
    if digest(truth_path) != lock["truth_sha256"]:
        raise ValueError("Development/calibration scale records changed")
    menu = read(menu_path)
    codes, grams = study.load_training_truth(DATA, train)
    density_by_code = {row["id"]: row["kcal_per_100g"] for row in menu}
    density = np.asarray([density_by_code[code] for code in codes])
    all_menu = sorted(density_by_code)
    columns = {code: i for i, code in enumerate(all_menu)}
    matching = [columns[code] for code in codes]
    all_density = np.asarray([density_by_code[code] for code in all_menu])
    train_features = study.encode(train, "cpu")
    query_features = study.encode(queries, "cpu")
    people = np.asarray([row["group"] for row in train])
    fitting = np.arange(len(train))
    masks = {role: np.asarray([row["role"] == role for row in queries]) for role in ROLES}
    expected = {row["photo"]: row["proposals"] for row in read(expected_path)}
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "seeds": list(SEEDS), "threshold": study.THRESHOLD, "unchanged_recipe": "418 training meals, "
        "same image features, same mass gallery, fixed cross-seed threshold. No seed selection and no heldout data.",
        "inputs_sha256": {str(path): digest(path) for path in (Path(__file__), *study.protocol_files(DATA),
                                                               BASELINE / "score_lock.json")},
    })
    predictions = {}
    original_seed = study.SEED
    try:
        for seed in SEEDS:
            # The original experiment's file is checksum-locked. Override its seed only inside this process.
            study.SEED = seed
            heads, _ = study.fit_heads(train_features, grams, people, fitting, density)
            scores, mass = study.infer(heads, query_features, train_features[-1].numpy(), grams, people)
            predicted = {}
            for arm, scores_for_arm in scores.items():
                present = (scores_for_arm >= study.THRESHOLD) & (mass > 0)
                if seed == original_seed:
                    for i, query in enumerate(queries):
                        found = {codes[j]: float(mass[i, j]) for j in np.flatnonzero(present[i])}
                        locked = {item["food_id"]: item["estimated_g"] for item in expected[query["photo"]][arm]}
                        if found != locked:
                            raise ValueError(f"Original seed did not reproduce the frozen {arm} output")
                prediction = np.zeros((len(queries), len(all_menu)), dtype=np.float64)
                prediction[:, matching] = mass * present
                predicted[arm] = prediction
            predictions[seed] = predicted
            print(f"Finished paired heads, seed {seed}", flush=True)
    finally:
        study.SEED = original_seed
    forecast_path = output / "predictions.npz"
    np.savez_compressed(forecast_path, photo=np.asarray([row["photo"] for row in queries]),
                        food_ids=np.asarray(all_menu),
                        **{f"{seed}_{arm}": grams for seed, entries in predictions.items() for arm, grams in entries.items()})
    forecast_sha = digest(forecast_path)
    write_new(output / "prediction_lock.json", {"predictions_sha256": forecast_sha,
                                                "protocol_sha256": digest(output / "protocol.json")})
    reference, _, truth_hash = weighed_references({"truth": str(truth_path)}, [
        {"photo": row["photo"], "person": row["group"]} for row in queries
    ], menu)
    actual = np.zeros((len(queries), len(all_menu)), dtype=np.float64)
    for i, query in enumerate(queries):
        for code, true_grams in reference[query["photo"]].items():
            actual[i, columns[code]] = true_grams
    results = []
    for seed, predicted in predictions.items():
        point = {role: {arm: evaluate(pred, actual, all_density, mask)
                        for arm, pred in predicted.items()} for role, mask in masks.items()}
        result = {"seed": seed, "cohorts": point}
        write_new(output / f"seed_{seed}.json", result)
        results.append(result)
    summaries = {}
    for role in ROLES:
        a = [r["cohorts"][role]["baseline"] for r in results]
        b = [r["cohorts"][role]["energy_weighted"] for r in results]
        details = {}
        for name in a[0]:
            deltas = np.asarray([new[name]-old[name] for old, new in zip(a, b, strict=True)])
            details[name] = {"median_delta": float(np.median(deltas)), "min_delta": float(deltas.min()),
                             "max_delta": float(deltas.max()), "improved_seeds": int((deltas < 0).sum())}
        summaries[role] = details
    passed = []
    for record in results:
        if all(pair["energy_weighted"]["meal_mae_kcal"] < pair["baseline"]["meal_mae_kcal"]
               and pair["energy_weighted"]["inclusive_g"] <= pair["baseline"]["inclusive_g"]
               for pair in record["cohorts"].values()):
            passed.append(record["seed"])
    write_new(output / "metrics.json", {"n_seeds": len(results), "both_cohorts_passed_seeds": passed,
                                        "predictions_sha256": forecast_sha, "truth_sha256": truth_hash,
                                        "summaries": summaries})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    run(args.output.resolve())
