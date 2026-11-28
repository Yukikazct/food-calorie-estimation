"""Evaluate regularized dish-specific score offsets with frozen DFood RGB weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, menu_identity, totals
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import GALLERY, MENU, SET, digest, put, read

REPORTING = ROOT / "runs/dfood_dish_reporting_v1"
TRAIN = REPORTING / "training"
HISTORICAL = REPORTING / "evaluation"
OUTPUT = ROOT / "runs/dfood_dish_calibration_v1"
STRENGTHS = (8, 24, 72)
OFFSET_LIMIT = 0.60
INCLUSIVE = "all_dish_error_g_per_true_portion"
KCAL = "meal_total_mae_kcal"


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input: {path}")


def logits(scores):
    bounded = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(bounded / (1 - bounded))


def fit_offsets(log_score, present, weights, people, strength):
    counts = Counter(people)
    exposure = np.array([len(people) / (len(counts) * counts[p]) for p in people])[:, None]
    exposure = exposure * (weights > 0)
    offset = np.zeros(log_score.shape[1])
    for _ in range(20):
        probability = 1 / (1 + np.exp(-(log_score + offset)))
        gradient = ((probability - present) * exposure).sum(axis=0) + strength * offset
        curvature = (probability * (1 - probability) * exposure).sum(axis=0) + strength
        offset = np.clip(offset - gradient / curvature, -OFFSET_LIMIT, OFFSET_LIMIT)
    return offset


def menu(codes, scores, weights, threshold):
    return [
        {"food_id": int(codes[j]), "estimated_g": float(weights[j])}
        for j in np.argsort(-scores, kind="stable") if scores[j] >= threshold and weights[j] > 0
    ]


def gates(baseline, candidate):
    return {
        "fewer_missed": candidate["missed"] < baseline["missed"],
        "no_increase_inclusive_g": candidate[INCLUSIVE] <= baseline[INCLUSIVE],
        "no_increase_meal_kcal": candidate[KCAL] <= baseline[KCAL],
    }


def menu_density():
    return {row["id"]: row["kcal_per_100g"] / 100 for row in read(MENU)}


def select(output):
    lock = read(TRAIN / "selection_lock.json")
    oof = TRAIN / "fold_predictions.jsonl"
    check_hash(oof, lock["fold_predictions_sha256"])
    check_hash(TRAIN / "selection.json", lock["selection_sha256"])
    rows = [json.loads(line) for line in oof.read_text().splitlines()]
    folds = np.array([row["fold"] for row in rows])
    people = np.array([row["participant"] for row in rows])
    if (len({row["photo"] for row in rows}), len(rows), len(set(people)), set(folds)) != (418, 418, 55, {1, 2, 3, 4}):
        raise ValueError("Training requires the four original participant folds")
    codes = np.array(read(SET / "model.json")["codes"])
    scores = np.array([row["scores"] for row in rows])
    log_score = logits(scores)
    weights = np.array([row["estimates_g"] for row in rows])
    grams = np.array([row["truth_g"] for row in rows])
    density = menu_density()
    records = {key: [] for key in ("baseline", *STRENGTHS)}
    for fold in sorted(set(folds)):
        held = folds == fold
        if set(people[held]) & set(people[~held]):
            raise ValueError("A participant crosses the held calibration fold")
        offset = {
            strength: fit_offsets(log_score[~held], grams[~held] > 0, weights[~held], people[~held], strength)
            for strength in STRENGTHS
        }
        for i in np.flatnonzero(held):
            actual = {int(code): float(g) for code, g in zip(codes, grams[i]) if g > 0}
            proposals = {"baseline": menu(codes, scores[i], weights[i], 0.5)}
            proposals.update({key: menu(codes, log_score[i] + value, weights[i], 0) for key, value in offset.items()})
            for key, prediction in proposals.items():
                records[key].append(menu_errors(prediction, actual, density, str(people[i])) | {"located": True})
    train_metrics = {key: totals(values) for key, values in records.items()}
    rank = lambda key: (train_metrics[key][INCLUSIVE], train_metrics[key][KCAL], -key)
    eligible = [key for key in STRENGTHS if all(gates(train_metrics["baseline"], train_metrics[key]).values())]
    primary = min(eligible, key=rank) if eligible else None
    challenger = primary if primary is not None else min(STRENGTHS, key=rank)
    fitted = fit_offsets(log_score, grams > 0, weights, people, challenger)
    output.mkdir(parents=True, exist_ok=False)
    put(output / "selection.json", {
        "selected": primary, "challenger": challenger, "offsets": fitted.tolist(), "codes": codes.tolist(),
        "metrics": train_metrics, "training_oof_sha256": digest(oof), "source_code_sha256": digest(Path(__file__)),
        "source_model_sha256": digest(SET / "model.json"), "density_sha256": digest(MENU),
        "protocol": "Intercept-only logistic offsets, participant-equal supported dishes, L2 strengths 8/24/72, "
                    "each offset clipped at +/-0.60, unchanged score order rule at a 0.50 calibrated threshold. "
                    "Meta-CV holds out original participants but the frozen base OOF fits depend on overlapping "
                    "training participants across folds. No development or historical calibration targets select parameters. "
                    "Select lowest inclusive grams only among fewer misses with no inclusive gram or meal kcal increase. "
                    "If none qualify, report the smallest-gram challenger as diagnostic only.",
    })


def predict(output):
    import torch
    from replay_dfood_augmented_menu import cached_views
    from study_dfood_region_bags import data
    from study_dfood_set_prediction import estimate

    selection = read(output / "selection.json")
    check_hash(Path(__file__), selection["source_code_sha256"])
    check_hash(SET / "model.json", selection["source_model_sha256"])
    history_path = HISTORICAL / "predictions.json"
    check_hash(history_path, read(HISTORICAL / "prediction_lock.json")["predictions_sha256"])
    history = {(r["role"], r["photo"]): r for r in read(history_path)}
    torch.set_num_threads(2)
    train, dev, _, _, _, _, tensors, _ = data()
    calibration, areas, mask, whole = cached_views()
    pairs = {"development": (dev, tuple(v[len(train):] for v in tensors[:3])),
             "calibration": (calibration, (areas, mask, whole))}
    frozen = []
    for role, (rows, features) in pairs.items():
        codes, weights, _, scores, threshold = estimate(SET, *features)
        if list(codes) != selection["codes"] or threshold != 0.5:
            raise ValueError("The published baseline changed")
        adjusted = logits(scores) + selection["offsets"]
        for i, row in enumerate(rows):
            previous = history[(role, row["photo"])]
            if previous["person"] != row["group"]:
                raise ValueError("Historical RGB participants changed")
            baseline = menu(codes, scores[i], weights[i], threshold) if previous["located"] else []
            if menu_identity(baseline) != menu_identity(previous["proposals"]["baseline"]):
                raise ValueError("Historical baseline did not reproduce")
            challenger = menu(codes, adjusted[i], weights[i], 0) if previous["located"] else []
            frozen.append({k: previous[k] for k in ("role", "photo", "person", "image_sha256", "located")}
                          | {"baseline": baseline, "challenger": challenger})
    if len(frozen) != len(history):
        raise ValueError("Missing frozen meal")
    put(output / "predictions.json", frozen)
    put(output / "prediction_lock.json", {
        "selection_sha256": digest(output / "selection.json"), "predictions_sha256": digest(output / "predictions.json"),
        "historical_predictions_sha256": digest(history_path), "gallery_sha256": digest(GALLERY),
    })


def score(output):
    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    lock = read(output / "prediction_lock.json")
    check_hash(output / "selection.json", lock["selection_sha256"])
    check_hash(output / "predictions.json", lock["predictions_sha256"])
    selection = read(output / "selection.json")
    check_hash(Path(__file__), selection["source_code_sha256"])
    check_hash(MENU, selection["density_sha256"])
    rows = read(output / "predictions.json")
    reference = {r["id"]: r for r in allowed_table_rows({r["photo"] for r in rows})}
    density = menu_density()
    report = {"selected": selection["selected"], "challenger": selection["challenger"], "cohorts": {}}
    for role, (meals, people, portions) in COHORTS.items():
        pool = [r for r in rows if r["role"] == role]
        records = {"baseline": [], "challenger": []}
        for row in pool:
            truth = reference[row["photo"]]
            if row["person"] != truth["patient_group"]:
                raise ValueError("Weighed participant differs")
            actual = {r["food_id"]: r["grams"] for r in truth["portions"]}
            for arm in records:
                result = menu_errors(row[arm], actual, density, row["person"]) | {"located": row["located"]}
                records[arm].append(result)
        baseline, challenger = (totals(records[arm]) for arm in records)
        if (baseline["meals"], len({r["person"] for r in pool}), baseline["portions"]) != (meals, people, portions):
            raise ValueError("Incomplete historical cohort")
        report["cohorts"][role] = {
            "baseline": baseline, "challenger": challenger, "gate": gates(baseline, challenger),
            "paired_95": compare(records["baseline"], records["challenger"]),
        }
    report["eligible"] = selection["selected"] is not None and all(
        all(cohort["gate"].values()) for cohort in report["cohorts"].values())
    put(output / "metrics.json", report)
    put(output / "score_lock.json", {"prediction_lock_sha256": digest(output / "prediction_lock.json"),
                                    "metrics_sha256": digest(output / "metrics.json"),
                                    "reference_sha256": digest(CHECKED_TABLE)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.action](args.output)
