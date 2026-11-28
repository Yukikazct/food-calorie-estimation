"""Test a bounded whole-plate adjustment of RGB-only DFood-TJ portion estimates."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, totals
from replay_dfood_photo_to_meal import read_inputs
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import CAL_FEATURE, CAL_WORK, DEV_FEATURE, DEV_WORK, GALLERY, MENU, digest, put, read, utc

OUT = ROOT / "runs/dfood_meal_scale_v1"
PARENT = ROOT / "runs/dfood_dish_reporting_v1"
CAL_RECEIPT = CAL_FEATURE.with_name("feature_receipt.json")
DEV_PROTOCOL = DEV_FEATURE.with_name("protocol.json")
MAX_CHANGE = 0.15
PEERS = 9
BASE_THRESHOLD = 0.50
G_ERROR = "all_dish_error_g_per_true_portion"
KCAL_ERROR = "meal_total_mae_kcal"
EPS = 1.e-9


@dataclass(frozen=True)
class Adjustment:
    target: str = "grams"
    direction: str = "both"
    allocation: str = "uniform"
    strength: float = 0.


BASE = Adjustment()
GRID = [BASE] + [
    Adjustment(*config) for config in product(
        ("grams", "kcal"), ("both", "decrease", "increase"),
        ("uniform", "confidence"), (0.125, 0.25, 0.50),
    )
]


def peer_totals(query, vectors, people, grams, density):
    order = np.argsort(-(query @ vectors.T), kind="stable")
    _, first = np.unique(people[order], return_index=True)
    peers = order[np.sort(first)[:PEERS]]
    if len(peers) != PEERS:
        raise ValueError("Exactly nine distinct fitting people are required for a meal prior")
    values = grams[peers].astype(np.float64)
    return {"grams": float(np.median(values.sum(axis=1))), "kcal": float(np.median(values @ density))}


def adjust(proposals, prior, density, config):
    if not proposals or config.strength == 0:
        return proposals
    current_total = sum(
        item["estimated_g"] * (density[item["food_id"]] if config.target == "kcal" else 1.)
        for item in proposals
    )
    if current_total <= 0:
        return proposals
    fraction = config.strength * (prior[config.target] / current_total - 1.)
    if config.direction == "decrease":
        fraction = min(0., fraction)
    elif config.direction == "increase":
        fraction = max(0., fraction)
    fraction = max(-MAX_CHANGE, min(MAX_CHANGE, fraction))
    updated = []
    for item in proposals:
        evidence = item["score"]
        multiplier = 1.
        if config.allocation == "confidence":
            multiplier = 0.5 + 0.5 * evidence if fraction >= 0 else 1.5 - evidence
        grams = round(item["estimated_g"] * (1. + fraction * multiplier), 1)
        updated.append({**item, "estimated_g": grams})
    return updated


def checked_baselines():
    training = PARENT / "training"
    replay = PARENT / "evaluation"
    for directory, lock_file, mapping in (
        (training, "selection_lock.json", {"fold_predictions.jsonl": "fold_predictions_sha256", "selection.json": "selection_sha256"}),
        (replay, "prediction_lock.json", {"predictions.json": "predictions_sha256"}),
    ):
        lock = read(directory / lock_file)
        for filename, key in mapping.items():
            if digest(directory / filename) != lock[key]:
                raise ValueError(f"Frozen source changed: {filename}")
    return training, replay


def training_samples(directory, density):
    train, _, codes, grams, whole, folds = read_inputs()
    settings = read(directory / "selection.json")
    if settings["selected"] != {"rule": "baseline", "threshold": BASE_THRESHOLD}:
        raise ValueError("Only current-menu training predictions are registered")
    people = np.asarray([r["group"] for r in train])
    costs = np.asarray([density[code] for code in codes])
    records = {row["photo"]: row for row in map(json.loads, (directory / "fold_predictions.jsonl").read_text().splitlines())}
    if len(records) != len(train) or len(set(people)) != 55 or len(folds) != 4:
        raise ValueError("Training-fold evidence does not contain 418 meals and 55 people")
    for index, row in enumerate(train):
        saved = records[row["photo"]]
        fitting = np.asarray([entry["validation_group"] not in folds[saved["fold"] - 1] for entry in train])
        truth = grams[index]
        if row["group"] != saved["participant"] or fitting[index] or row["group"] in people[fitting] or not np.array_equal(truth, saved["truth_g"]):
            raise ValueError("Training evidence must come from the participant-held fold")
        prior = peer_totals(whole[index], whole[:len(train)][fitting], people[fitting], grams[:len(train)][fitting], costs)
        scores, weights = np.asarray(saved["scores"]), np.asarray(saved["estimates_g"])
        ranked = np.argsort(-scores, kind="stable")
        baseline = [
            {"food_id": codes[j], "estimated_g": float(weights[j]), "score": float(scores[j])}
            for j in ranked if scores[j] >= BASE_THRESHOLD and weights[j] > 0
        ]
        actual = {code: float(g) for code, g in zip(codes, truth) if g > 0}
        yield row, prior, baseline, actual


def training(out):
    train_dir, _ = checked_baselines()
    paths = [
        Path(__file__).resolve(), MENU, DEV_FEATURE, DEV_PROTOCOL, GALLERY,
        train_dir / "fold_predictions.jsonl", train_dir / "selection_lock.json",
    ]
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "utc": utc(),
        "scope": "418 RGB training meals in four participant-held folds select once. Only the existing 89 development and "
                 "69 historical calibration images can evaluate. All cooked recipes and reported menu IDs are fixed. "
                 "No user-confirmed mass or final-role data enters either prediction.",
        "adjustment": "Compare unaltered grams to a bounded move toward the nine matching whole-plate peers' median "
                      "grams or recipe kcal. Unique donors from fitting folds only, one image per donor. Optionally "
                      "allow only up/down moves or allocate more of a decrease to low-score reports and increases "
                      "to high-score reports. Per-dish change before display rounding cannot exceed 15 percent. "
                      "Scores are ranking evidence, not calibrated probabilities.",
        "selection": "Minimum meal kcal MAE on training provided inclusive grams and matched dish MAE do not "
                     "exceed baseline. Tie favors less adjustment then registered order. Separately freeze a "
                     "descriptive nonidentity minimum-kcal arm; it cannot supersede the training selection.",
        "bootstrap": "4,000 paired bootstrap draws by participant separately in each score cohort.",
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "grid": [asdict(rule) for rule in GRID],
    }
    put(out / "protocol.json", protocol)
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    folds = list(training_samples(train_dir, density))
    results = []
    for config in GRID:
        scored = [
            menu_errors(adjust(proposals, prior, density, config), truth, density, row["group"]) | {"located": True}
            for row, prior, proposals, truth in folds
        ]
        results.append(totals(scored))
    baseline = results[0]
    if (baseline["meals"], baseline["portions"], baseline["matched"], baseline["missed"], baseline["extra"]) != (418, 1626, 1037, 589, 155):
        raise ValueError("Frozen menu baseline did not reproduce")
    if abs(baseline[G_ERROR] - 113970 / 1626) > EPS:
        raise ValueError("Frozen baseline grams did not reproduce")
    for score in results:
        score["passes_training_guard"] = (
            score[G_ERROR] <= baseline[G_ERROR] + EPS
            and score["matched_mae_g"] <= baseline["matched_mae_g"] + EPS
        )
    rank = lambda i: (results[i][KCAL_ERROR], GRID[i].strength, i)
    chosen = min((i for i, score in enumerate(results) if score["passes_training_guard"]), key=rank)
    diagnostic = min(range(1, len(GRID)), key=rank)
    selection = {
        "selected": asdict(GRID[chosen]), "diagnostic": asdict(GRID[diagnostic]),
        "grid": [{**asdict(config), **score} for config, score in zip(GRID, results)],
    }
    put(out / "selection.json", selection)
    put(out / "selection_lock.json", {f"{name}_sha256": digest(out / f"{name}.json") for name in ("protocol", "selection")})
    print(f"Training selected {GRID[chosen]}, diagnostic {GRID[diagnostic]}", flush=True)


def predict(out):
    lock = read(out / "selection_lock.json")
    if any(digest(out / f"{name}.json") != lock[f"{name}_sha256"] for name in ("protocol", "selection")):
        raise ValueError("Need a frozen training selection")
    for path, expected in read(out / "protocol.json")["sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Experiment source changed: {path}")
    _, replay = checked_baselines()
    selection = read(out / "selection.json")
    configs = {name: Adjustment(**selection[name]) for name in ("selected", "diagnostic")}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    if digest(DEV_FEATURE) != read(DEV_PROTOCOL)["global_sha256"] or digest(CAL_FEATURE) != read(CAL_RECEIPT)["features"] or digest(CAL_WORK) != read(CAL_RECEIPT)["worklist"]:
        raise ValueError("Frozen original RGB features changed")
    with np.load(DEV_FEATURE, allow_pickle=False) as descriptors:
        views = {r["photo"]: descriptors[r["photo"]].astype(np.float32) for r in read(DEV_WORK)}
    with np.load(CAL_FEATURE, allow_pickle=False) as descriptors:
        views.update({p: v.astype(np.float32) for p, v in zip(descriptors["photos"], descriptors["whole"], strict=True)})
    with np.load(GALLERY, allow_pickle=False) as gallery:
        vectors = gallery["vec"].astype(np.float32)
        people, grams = gallery["people"], gallery["grams"]
        costs = np.asarray([density[int(code)] for code in gallery["codes"]])
    source = read(replay / "predictions.json")
    if len(source) != 158 or len(views) != 158:
        raise ValueError("Expected only the two predeclared RGB cohorts")
    predictions = []
    for row in source:
        if row["person"] in people:
            raise ValueError("An evaluation participant is present in the whole-plate gallery")
        prior = peer_totals(views[row["photo"]], vectors, people, grams, costs) if row["located"] else None
        baseline = row["proposals"]["baseline"]
        menus = {"baseline": baseline, **{
            name: adjust(baseline, prior, density, config) if prior is not None else baseline
            for name, config in configs.items()
        }}
        predictions.append({**row, "prior": prior, "proposals": menus})
    put(out / "predictions.json", predictions)
    put(out / "prediction_lock.json", {
        "utc": utc(), "selection_lock_sha256": digest(out / "selection_lock.json"),
        "predictions_sha256": digest(out / "predictions.json"),
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in (DEV_WORK, CAL_WORK, CAL_FEATURE, CAL_RECEIPT, replay / "predictions.json")},
    })
    print("Sealed the two historical cohorts before scoring", flush=True)


def score(out):
    lock = read(out / "prediction_lock.json")
    if (digest(out / "predictions.json") != lock["predictions_sha256"]
            or digest(out / "selection_lock.json") != lock["selection_lock_sha256"]
            or any(digest(ROOT / p) != expected for p, expected in lock["sha256"].items())):
        raise ValueError("Predictions and sources must remain sealed")
    selection_lock = read(out / "selection_lock.json")
    if any(digest(out / f"{name}.json") != selection_lock[f"{name}_sha256"] for name in ("protocol", "selection")):
        raise ValueError("The selected rule changed after predictions")
    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    rows = read(out / "predictions.json")
    if len(rows) != 158 or len({r["photo"] for r in rows}) != 158:
        raise ValueError("Missing RGB cohort predictions")
    truth = {r["id"]: r for r in allowed_table_rows({r["photo"] for r in rows})}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    selection = read(out / "selection.json")
    output = {key: selection[key] for key in ("selected", "diagnostic")}
    output["cohorts"] = {}
    details = []
    for cohort, (meals, people, dishes) in COHORTS.items():
        scores = {arm: [] for arm in ("baseline", "selected", "diagnostic")}
        for row in (r for r in rows if r["role"] == cohort):
            original = truth[row["photo"]]
            if row["person"] != original["patient_group"]:
                raise ValueError("Participant does not match the weighed source")
            actual = {item["food_id"]: item["grams"] for item in original["portions"]}
            report = {}
            for arm, proposals in row["proposals"].items():
                record = menu_errors(proposals, actual, density, row["person"]) | {"located": row["located"]}
                scores[arm].append(record)
                report[arm] = record
            details.append({**row, "scores": report})
        metrics = {arm: totals(records) for arm, records in scores.items()}
        baseline = metrics["baseline"]
        if (baseline["meals"], len({r["person"] for r in scores["baseline"]}), baseline["portions"]) != (meals, people, dishes):
            raise ValueError("Evaluation cohort denominator changed")
        historical = read(PARENT / "evaluation/metrics.json")["cohorts"][cohort]["metrics"]["baseline"]
        if any(not np.isclose(baseline[field], historical[field], rtol=1.e-12, atol=1.e-9) for field in (G_ERROR, KCAL_ERROR, "matched_mae_g", "missed", "extra")):
            raise ValueError("Published baseline scores did not reproduce")
        selected = metrics["selected"]
        output["cohorts"][cohort] = {
            "metrics": metrics,
            "paired_people_bootstrap_95": {arm: compare(scores["baseline"], scores[arm]) for arm in ("selected", "diagnostic")},
            "eligible": selected[KCAL_ERROR] < baseline[KCAL_ERROR] - EPS
                        and selected[G_ERROR] <= baseline[G_ERROR] + EPS
                        and selected["matched_mae_g"] <= baseline["matched_mae_g"] + EPS,
        }
        for arm, values in metrics.items():
            print(f"{cohort} {arm}: {values[G_ERROR]:.3f} g/portion, {values['matched_mae_g']:.3f} g/match, {values[KCAL_ERROR]:.3f} kcal/meal")
    output["eligible"] = all(v["eligible"] for v in output["cohorts"].values())
    put(out / "metrics.json", output)
    put(out / "per_meal.json", details)
    put(out / "score_lock.json", {
        "utc": utc(), "prediction_lock_sha256": digest(out / "prediction_lock.json"),
        "weighed_source_sha256": digest(CHECKED_TABLE),
        "metrics_sha256": digest(out / "metrics.json"), "per_meal_sha256": digest(out / "per_meal.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("training", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"training": training, "predict": predict, "score": score}[args.action](args.output)
