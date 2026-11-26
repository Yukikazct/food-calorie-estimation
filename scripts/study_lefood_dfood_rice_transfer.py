"""Transfer a fixed-camera rice area rule to audited DFood-TJ rice regions."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

import study_lefood_rgb_rice_area as lefood
from study_dfood_rice_broad_anchor import create_anchor, crossfit
from study_dfood_rgb_rice_localization import (
    HISTORY, OUT as RGB, ROOT, cohort, digest, fit_heatmap, observed, read, read_features, save, stable, summary,
)

OUT = ROOT / "runs/lefood_dfood_rice_transfer_v1"
PREVIOUS = ROOT / "runs/dfood_rice_broad_anchor_v1"
SOURCE_RUN = ROOT / "runs/lefood_rgb_rice_area_v1_receipt_recheck"
ROLES = ("mask_train", "mass_train", "mass_development")
PRIORS = (0., .1, 1., 5.)
AREA_CANDIDATES = ("same_dish_median", "linear_area", "geometric_area",
                   "lefood_exponent", "target_exponent", "source_regularized", "prior_choice")
FOLDS = 5
RATIO_LIMIT = math.log(2.)


def source_fit_inputs():
    result = read(SOURCE_RUN / "result.json")
    if (result["features_sha256"] != digest(SOURCE_RUN / "features.json")
            or result["protocol_sha256"] != digest(SOURCE_RUN / "protocol.json")
            or result["predictions_sha256"] != digest(SOURCE_RUN / "predictions.json")):
        raise ValueError("LeFood is missing its verified geometry study")
    receipt = read(lefood.SOURCE / "audit.json")
    if any(digest(lefood.SOURCE / name) != sha for name, sha in receipt["output_sha256"].items()):
        raise ValueError("LeFood source receipts changed")
    return result


def protocol():
    archive = read(RGB / "result.json")
    if archive["features_sha256"] != digest(RGB / "rgb_patches.npz"):
        raise ValueError("Frozen DFood RGB region cache changed")
    source_fit_inputs()
    files = [
        Path(__file__), Path(lefood.__file__), lefood.SOURCE / "audit.json",
        lefood.SOURCE / "answer_key.json", SOURCE_RUN / "protocol.json", SOURCE_RUN / "features.json",
        SOURCE_RUN / "result.json", SOURCE_RUN / "predictions.json",
        RGB / "protocol.json", RGB / "result.json", HISTORY / "cohort_receipt.json",
        HISTORY / "cohort_train.jsonl", HISTORY / "cohort_development.jsonl",
        PREVIOUS / "protocol.json", PREVIOUS / "result.json",
    ]
    return {
        "question": "Does the portion-area rule of a measured fixed-view white-rice dataset retain "
                    "accuracy on different camera views, changed dishware and mixed trays?",
        "source": "Use the LeFood fixed-camera Nasi before photos and original measured grams only. "
                  "Re-use the frozen automatic mask area. Select a conservative one-dimensional slope "
                  "using only LeFood numbered blocks with a one-block embargo. This source informs a "
                  "slope on log area deviation, not raw grams, the DFood intercept, or classification.",
        "target": "DFood-TJ with confirmed white or mixed-grain rice. Reference grams come from the "
                  "broad audited target train median, and the median area comes from train "
                  "participant-cross-fitted automatic regions of that rice type. No input scale, true "
                  "crop, photo of another serving, or current total weight. The Indonesian training "
                  "data share no source participants or photos with DFood-TJ.",
        "arms": "Fixed exponent 1 (linear density) and 1.5 (shape-similar solid proxy); fixed LeFood "
                "slope, DFood-only constrained Huber slope, LeFood-centered penalty, exact same-dish "
                "mass median, and the participant-train-fold-selected penalty policy. None allows "
                "reading development truth during fitting. Area is a relative projection, not "
                "physical area, and does not justify assuming common scale across dishes.",
        "selection": "In DFood, fit regional features cross-fold; ring-fence the validation "
                     "participant in both region training and mass training. Penalty center is "
                     "the LeFood slope except for the DFood-only control. Select all penalties "
                     "within DFood training, using macro MAE across participants. Ensure the final "
                     "DFood arm can fall back to the full training median when localization fails. "
                     "Observed DFood development is diagnostic only; no final labels or deployment.",
        "gate": "Require >=40 dishes from >=8 DFood development participants, >=65% area coverage, "
                "ordinary and person-weighted MAE lower by 5% relative to the broad median, "
                "and upper endpoint of the paired participant error-difference 95% interval below zero.",
        "source_folds": "LeFood fitting is blocked by contiguous anonymized acquisition index; "
                        "this setup lacks independent capture device or participant across batches.",
        "regularizer_weights": list(PRIORS), "huber_log_radius": math.log(1.25),
        "correction_ratio_limits": [.5, 2.],
        "sha256": {str(path.resolve().relative_to(ROOT)): digest(path) for path in files},
        "region_cache_sha256": archive["features_sha256"],
    }


def lefood_slope():
    rows = read(SOURCE_RUN / "predictions.json")
    samples = lefood.samples()
    answers = read(lefood.SOURCE / "answer_key.json")
    features = read(SOURCE_RUN / "features.json")
    if len(rows) != len(samples) or {r["pair"] for r in rows} != samples.keys():
        raise ValueError("Not all frozen LeFood source items are available")
    for row in rows:
        key = row["pair"]
        if (row["block"] != samples[key]["block"] or row["grams"] != answers[key]["served_weight_g"]
                or row["features"] != features.get(key)):
            raise ValueError(f"Source geometry or weighed item changed: {key}")
    fields = lefood.GEOMETRY["area"]
    scores = {}
    for penalty in lefood.PENALTIES:
        predictions = []
        for block in sorted({row["block"] for row in rows}):
            fit, validation = lefood.split(rows, block)
            model = lefood.fit(fit, fields, penalty)
            predictions.extend(r | {"estimate": lefood.prediction(r, fields, model)} for r in validation)
        scores[penalty] = lefood.summarize(predictions, "estimate")
    selected = min(scores, key=lambda penalty: (scores[penalty]["block_mae_g"], penalty))
    _, _, slope = lefood.fit(rows, fields, selected)
    return float(slope[0]), {"penalty": selected, "blocking_scores": scores, "photos": len(rows),
                             "photos_with_regions": len(features)}


def area_references(rows):
    areas = defaultdict(list)
    for row in rows:
        areas[row["food_id"]].append(row["log_area"])
    return {food: median(values) for food, values in areas.items()}


def regularized_slope(rows, anchor, centers, reference, penalty):
    people = Counter(row["group"] for row in rows)
    weights = np.asarray([1. / people[row["group"]] for row in rows])
    weights /= weights.sum()
    x = np.asarray([row["log_area"] - centers[row["food_id"]] for row in rows])
    y = np.log([row["grams"] / anchor[row["food_id"]] for row in rows])
    scale = max(float(np.sqrt(weights @ (x ** 2))), .05)
    x /= scale
    scaled_reference = scale * reference
    beta = scaled_reference
    for _ in range(12):
        error = abs(y - x * beta)
        w = weights * np.minimum(1., math.log(1.25) / np.maximum(error, 1e-8))
        beta = max(0., float((w @ (x * y) + penalty * scaled_reference) / (w @ (x * x) + penalty)))
    return beta / scale


def evaluate_area(rows, predictions, anchor, centers, slope):
    lookup = {r["source_photo"]: r for r in predictions}
    result = []
    for row in rows:
        key = row["source_photo"]
        area = lookup[key]["log_area"] if key in lookup else None
        baseline = anchor[row["food_id"]]
        effect = 0. if area is None else slope * (area - centers[row["food_id"]])
        prediction = float(baseline * np.exp(np.clip(effect, -RATIO_LIMIT, RATIO_LIMIT)))
        result.append({"photo": key, "group": row["group"], "meal": row["meal"],
                       "food_id": row["food_id"], "grams": row["grams"], "area": area,
                       "same_dish_median": baseline, "estimated": prediction})
    return result


def interval(rows, candidate, control):
    errors = defaultdict(list)
    for row in rows:
        errors[row["group"]].append(abs(row[candidate] - row["grams"]) - abs(row[control] - row["grams"]))
    keys = sorted(errors)
    sums = np.asarray([sum(errors[key]) for key in keys])
    counts = np.asarray([len(errors[key]) for key in keys])
    sampled = np.random.default_rng(20261125).integers(0, len(keys), (5000, len(keys)))
    pooled = sums[sampled].sum(1) / counts[sampled].sum(1)
    macro = (sums / counts)[sampled].mean(1)
    return {"paired_mae_delta_95_g": np.quantile(pooled, [.025, .975]).tolist(),
            "participant_mae_delta_95_g": np.quantile(macro, [.025, .975]).tolist()}


def develop(output):
    proved = read(output / "protocol.json")
    if proved != protocol() or (output / "result.json").exists():
        raise ValueError("Frozen geometry transfer evidence changed or already scored")
    source, source_info = lefood_slope()
    archived = read(RGB / "result.json")
    feature_rows = read_features(RGB)
    data = cohort()
    if not set(ROLES).issubset(data):
        raise ValueError("Audited DFood train and development roles were not returned")
    annotations = [r for r in data["mask_train"] if r["source_photo"] in feature_rows
                   and feature_rows[r["source_photo"]][2].sum() >= 3]
    train = data["mask_train"] + data["mass_train"]
    development = data["mass_development"]
    original = [json.loads(line) for line in (HISTORY / "cohort_train.jsonl").read_text().splitlines()]
    people = sorted({r["group"] for r in train}, key=lambda value: stable("geometry-transfer/" + value))
    trials = {penalty: [] for penalty in PRIORS}
    for fold in range(FOLDS):
        held = set(people[fold::FOLDS])
        in_fit = [r for r in train if r["group"] not in held]
        check = [r for r in train if r["group"] in held]
        roi_fit = [r for r in annotations if r["group"] not in held]
        observed_fit = crossfit(in_fit, roi_fit, feature_rows, archived, 4)
        roi = fit_heatmap(roi_fit, feature_rows, archived["roi_ridge"])
        observed_check = observed(check, feature_rows, roi, archived["roi_cutoff"])
        anchor = create_anchor([r for r in original if r["person"] not in held])
        centers = area_references(observed_fit)
        for penalty in PRIORS:
            ridge = penalty if penalty else .1
            slope = regularized_slope(observed_fit, anchor, centers, source if penalty else 0., ridge)
            trials[penalty].extend(evaluate_area(check, observed_check, anchor, centers, slope))
    training = {p: summary(rows, "estimated") for p, rows in trials.items()}
    score_key = lambda p: (training[p]["participant_mae_g"], training[p]["mae_g"], p)
    selected = min(training, key=score_key)
    transfer = min((p for p in training if p > 0), key=score_key)
    theory = {"same_dish_median": 0., "linear_area": 1., "geometric_area": 1.5, "lefood_exponent": source}
    observed_fit = crossfit(train, annotations, feature_rows, archived, FOLDS)
    centers = area_references(observed_fit)
    anchor = create_anchor(original)
    target_slope = regularized_slope(observed_fit, anchor, centers, 0., .1)
    transfer_slope = regularized_slope(observed_fit, anchor, centers, source, transfer)
    slopes = theory | {"target_exponent": target_slope, "source_regularized": transfer_slope,
                       "prior_choice": target_slope if selected == 0. else transfer_slope}
    roi = fit_heatmap(annotations, feature_rows, archived["roi_ridge"])
    observed_dev = observed(development, feature_rows, roi, archived["roi_cutoff"])
    repeated = read(PREVIOUS / "development_predictions.json")
    expected = {r["photo"]: (r["food_id"], r["grams"], r["broad_prior"]) for r in repeated}
    rows = evaluate_area(development, observed_dev, anchor, centers, 0.)
    for row in rows:
        row.pop("estimated")
        if expected.get(row["photo"], (row["food_id"], row["grams"], row["same_dish_median"])) != (
                row["food_id"], row["grams"], row["same_dish_median"]):
            raise ValueError("Prior DFood weight or strong median does not reproduce")
    for arm in AREA_CANDIDATES:
        predictions = evaluate_area(development, observed_dev, anchor, centers, slopes[arm])
        for row, prediction in zip(rows, predictions, strict=True):
            row[arm] = prediction["estimated"]
    comparable = [r for r in rows if r["area"] is not None]
    coarse = {arm: summary(rows, arm) for arm in AREA_CANDIDATES}
    advantage = interval(rows, "prior_choice", "same_dish_median")
    candidate = coarse["prior_choice"]
    gate = (len(comparable) >= .65 * len(rows) and candidate["meals"] >= 40 and candidate["people"] >= 8
            and all(candidate[k] <= .95 * coarse["same_dish_median"][k]
                    for k in ("mae_g", "participant_mae_g"))
            and advantage["paired_mae_delta_95_g"][1] < 0.)
    save(output / "predictions.json", rows)
    result = {
        "source_slope": source, "source_provenance": source_info, "dfood_fitted_slopes": slopes,
        "dfood_train_cv": training, "target_regularizer": selected, "transfer_regularizer": transfer,
        "holdout_opened": False, "deployed": False, "gate_passed": bool(gate),
        "development": coarse, "area_regions": len(comparable), "source_meals": len(rows),
        "by_rice": {food: {arm: summary([r for r in rows if r["food_id"] == food], arm) for arm in AREA_CANDIDATES}
                    for food in sorted({r["food_id"] for r in rows})},
        "candidate_minus_median": advantage,
        "predictions_sha256": digest(output / "predictions.json"), "protocol_sha256": digest(output / "protocol.json"),
    }
    save(output / "result.json", result)
    print("LeFood area exponent", source)
    print("DFood estimated exponents", slopes)
    print("MAE per portion / participant", {
        arm: [round(v["mae_g"], 2), round(v["participant_mae_g"], 2)] for arm, v in coarse.items()})
    print("Gate passed:", bool(gate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "develop"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", protocol())
    else:
        develop(args.output)
