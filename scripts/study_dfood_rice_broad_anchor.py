"""Re-test RGB region signals against the strong DFood-TJ same-class median."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from study_dfood_rgb_rice_localization import (
    HISTORY, OUT as ROI_OUT, ROOT, cohort, digest, fit_heatmap, observed, read, read_features, save, stable, summary,
)

OUT = ROOT / "runs/dfood_rice_broad_anchor_v1"
PENALTIES = (.2, 1., 5.)
COLUMNS = {"area": ("log_area",), "area_aspect": ("log_area", "log_plate_aspect")}


def plan():
    paths = [Path(__file__), Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
             HISTORY / "cohort_train.jsonl", ROI_OUT / "protocol.json", ROI_OUT / "result.json"]
    return {
        "question": "Can RGB rice area improve the actual strong same-dish median if absolute calibration is held to the broad baseline and people who previously provided shape masks can contribute cross-fitted training predictions?",
        "scope": "Same 90 previously scored DFood-TJ rice targets; this is a follow-up exploratory development analysis. No final or calibration data is decoded.",
        "partition": "Use the previous train-only ROI architecture and ridge/cutoff. Add the 78 original mask-training targets to the 233 mass-training targets. For each mass model outer train fold, cross-fit ROI features within its fitting complement by four participant folds. For the outer held participant fold, ROI fitting excludes all those participants. Baseline medians come from the whole original training set, excluding the outer held participants; never derive the anchor from the narrow correction cohort. For the final development prediction repeat cross-fitting on all train and apply the full training ROI head to development.",
        "candidate": "Predict log adjustment to the strong same-food train median using remaining differences in predicted projected area, optionally controlling log plate aspect. Centers are within-food training medians. Fit equal-participant Huber regression with no intercept. Area slope is nonnegative. Select this one variant/penalty by nested train-only outer folds; keep both arms in evaluation results for transparency.",
        "penalties": list(PENALTIES),
        "comparison": "Compare on the same eligible targets. Require at least 40 retained meals, 8 participants, 65% coverage, and at least 5% lower ordinary and equal-participant MAE than the broad fixed median. No final test or deployment follows from this run.",
        "source_hashes": {str(p.resolve().relative_to(ROOT)): digest(p) for p in paths},
        "features_sha256": read(ROI_OUT / "result.json")["features_sha256"],
    }


def create_anchor(rows):
    values = defaultdict(list)
    for row in rows:
        values[row["food_id"]].append(row["grams"])
    return {key: median(grams) for key, grams in values.items()}


def crossfit(rows, labeled, features, roi, folds):
    groups = sorted({r["group"] for r in rows}, key=lambda key: stable("anchor-crossfit-" + key))
    observations = []
    for k in range(folds):
        held = set(groups[k::folds])
        masked = [r for r in labeled if r["group"] not in held]
        scoring = [r for r in rows if r["group"] in held]
        model = fit_heatmap(masked, features, roi["roi_ridge"])
        observations.extend(observed(scoring, features, model, roi["roi_cutoff"]))
    return observations


def design(rows, centers, fields, anchor):
    selected = [r for r in rows if r["food_id"] in centers and r["food_id"] in anchor]
    matrix = np.asarray([[row[key] for key in fields] for row in selected]) - np.asarray(
        [centers[r["food_id"]] for r in selected]
    )
    baseline = np.asarray([anchor[r["food_id"]] for r in selected])
    return selected, matrix, baseline


def fitted(rows, fields, anchor, penalty):
    classes = sorted({r["food_id"] for r in rows})
    centers = {c: np.median([[r[key] for key in fields] for r in rows if r["food_id"] == c], axis=0)
               for c in classes}
    selected, matrix, baseline = design(rows, centers, fields, anchor)
    mass = np.asarray([r["grams"] for r in selected])
    weights = Counter(r["group"] for r in selected)
    participant_weight = np.asarray([1 / weights[r["group"]] for r in selected])
    participant_weight /= participant_weight.sum()
    scale = np.maximum(np.sqrt(participant_weight @ matrix**2), .05)
    x = matrix / scale
    y = np.log(mass / baseline)
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        error = y - x @ beta
        p = participant_weight * np.minimum(1., math.log(1.25) / np.maximum(np.abs(error), 1e-6))
        cov = x.T @ (p[:, None] * x) + penalty * np.eye(len(beta))
        target = x.T @ (p * y)
        beta = np.linalg.solve(cov, target)
        if beta[0] < 0:
            beta[0] = 0
            if len(beta) > 1:
                beta[1:] = np.linalg.solve(cov[1:, 1:], target[1:])
    return centers, beta / scale


def forecasts(train, test, fields, anchor, penalty):
    centers, beta = fitted(train, fields, anchor, penalty)
    rows, matrix, baseline = design(test, centers, fields, anchor)
    ratio = np.exp(np.clip(matrix @ beta, -math.log(2), math.log(2)))
    result = {row["source_photo"]: {"group": row["group"], "meal": row["meal"], "food_id": row["food_id"],
                                    "grams": row["grams"], "broad_prior": float(prior), "predicted": float(prior * scalar)}
              for row, prior, scalar in zip(rows, baseline, ratio, strict=True)}
    return result, beta.tolist()


def evaluate(protocol, destination):
    if digest(ROI_OUT / "rgb_patches.npz") != protocol["features_sha256"]:
        raise ValueError("Cached ROI features changed")
    rows = cohort()
    features = read_features(ROI_OUT)
    roi = read(ROI_OUT / "result.json")
    original = [json.loads(line) for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines()]
    annotated = [r for r in rows["mask_train"] if r["source_photo"] in features
                 and features[r["source_photo"]][2].sum() >= 3]
    train = rows["mask_train"] + rows["mass_train"]
    dev = rows["mass_development"]
    people = sorted({r["group"] for r in train}, key=lambda key: stable("broad-anchor-outer-" + key))
    configurations = [(arm, value) for arm in COLUMNS for value in PENALTIES]
    trials = {config: [] for config in configurations}
    for k in range(5):
        held = set(people[k::5])
        fit_items = [r for r in train if r["group"] not in held]
        test_items = [r for r in train if r["group"] in held]
        roi_fit = [r for r in annotated if r["group"] not in held]
        observed_fit = crossfit(fit_items, roi_fit, features, roi, 4)
        roi_model = fit_heatmap(roi_fit, features, roi["roi_ridge"])
        observed_test = observed(test_items, features, roi_model, roi["roi_cutoff"])
        anchor = create_anchor([r for r in original if r["person"] not in held])
        for arm, penalty in configurations:
            predicted, _ = forecasts(observed_fit, observed_test, COLUMNS[arm], anchor, penalty)
            trials[arm, penalty].extend(predicted.values())
    scores = {config: summary(items, "predicted") for config, items in trials.items()}
    selected = {arm: min(PENALTIES, key=lambda p: scores[arm, p]["participant_mae_g"]) for arm in COLUMNS}
    choice = min(COLUMNS, key=lambda a: scores[a, selected[a]]["participant_mae_g"])
    final_train = crossfit(train, annotated, features, roi, 5)
    roi_model = fit_heatmap(annotated, features, roi["roi_ridge"])
    final_dev = observed(dev, features, roi_model, roi["roi_cutoff"])
    anchor = create_anchor(original)
    fits = {a: forecasts(final_train, final_dev, fields, anchor, selected[a]) for a, fields in COLUMNS.items()}
    original_forecasts = {r["source_photo"]: r for r in read(ROI_OUT / "development_predictions.json")}
    results = []
    for photo, row in fits[choice][0].items():
        same = original_forecasts[photo]
        if same["broad_median"] != row["broad_prior"] or same["grams"] != row["grams"]:
            raise ValueError("Strong baseline or target differs from previous evaluation")
        results.append({"photo": photo, **{k: v for k, v in row.items() if k != "predicted"},
                        **{a: estimate[0][photo]["predicted"] for a, estimate in fits.items()},
                        "narrow_roi_area": same["area"]})
    methods = ("broad_prior", "narrow_roi_area", *COLUMNS)
    metrics = {a: summary(results, a) for a in methods}
    current = metrics[choice]
    gate = (current["meals"] >= 40 and current["people"] >= 8 and len(results) >= .65 * len(dev)
            and all(current[key] <= .95 * metrics["broad_prior"][key] for key in ("mae_g", "participant_mae_g")))
    by_person = defaultdict(list)
    for row in results:
        by_person[row["group"]].append(abs(row["broad_prior"] - row["grams"]) - abs(row[choice] - row["grams"]))
    differences = [mean(values) for values in by_person.values()]
    bootstrap = np.random.default_rng(20261125).choice(differences, (4000, len(differences)), replace=True).mean(axis=1)
    report = {
        "participant_train_cv": {str(config): result for config, result in scores.items()},
        "selected": choice, "penalties": selected, "coefficients": {a: result[1] for a, result in fits.items()},
        "regression_training_targets": len(final_train),
        "regression_training_people": len({r["group"] for r in final_train}),
        "scope_targets": len(dev), "development": metrics,
        "by_food": {c: {a: summary([r for r in results if r["food_id"] == c], a) for a in methods}
                    for c in sorted({r["food_id"] for r in results})},
        "equal_person_improvement_95_g": np.quantile(bootstrap, [.025, .975]).tolist(),
        "gate_passed": bool(gate), "holdout_opened": False, "deployed": False,
        "protocol_sha256": digest(destination / "protocol.json"),
    }
    save(destination / "development_predictions.json", results)
    report["prediction_sha256"] = digest(destination / "development_predictions.json")
    save(destination / "result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "participant_train_cv"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    protocol = plan()
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "protocol.json", protocol)
    elif read(args.output / "protocol.json") != protocol:
        raise ValueError("Frozen protocol changed")
    else:
        evaluate(protocol, args.output)
