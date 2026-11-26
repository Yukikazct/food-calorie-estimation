"""Measure whether localized rice area improves an earlier personal weighed reference."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from study_dfood_rgb_rice_localization import (
    OUT as RGB_OUT,
    ROOT,
    cohort,
    digest,
    fit_heatmap,
    observed,
    read,
    read_features,
    save,
    summary,
)


OUT = ROOT / "runs/dfood_rice_roi_history_v1"
POWERS = (0., .25, .5, .75, 1., 1.5)
ASPECT_LIMIT = .12


def plan():
    documents = [Path(__file__), Path(__file__).with_name("study_dfood_rgb_rice_localization.py"),
                 RGB_OUT / "protocol.json", RGB_OUT / "result.json"]
    result = read(RGB_OUT / "result.json")
    return {
        "hypothesis": "A relative rice-only area between the current image and one earlier personally weighed same-dish image may improve personalized grams while cancelling typical plate-scale variation.",
        "scope": "Known plain-rice or mixed-grain category on original independent DFood-TJ development cohort; mask learner reproduces the earlier RGB model selected only on training participants. No final or calibration data is open. The reused broader development cohort has previously been reported.",
        "selection": "Pair each later same-person same-dish meal to that person's earliest real same-dish meal, and do not replace it if its RGB ROI is unavailable. Only fixed exponents from the given set are compared. Select exponent by equal-participant MAE from the independent gram-training participants who did not train the ROI model, tie toward the smaller exponent.",
        "controls": "Earlier individual's measured grams (power zero), and same dish's earlier fixed all-training cohort median. No query weights, manual pixel outlines or guessed portions enter adjustment. Clamp corrected weight / earlier grams to [0.5,2].",
        "aspect_sensitivity": "Secondary paired subset with absolute difference in log plate aspect no more than .12. Aspect consistency can screen different projection but does not establish identical physical plate or angle. Scoring uses the same selected exponent and all controls.",
        "powers": list(POWERS), "similar_aspect_limit": ASPECT_LIMIT,
        "ci": "4000 paired participant-level resamples, seed 20261125. Positive gain denotes improvement over unadjusted earlier measured grams.",
        "gate": "Fixed candidate must beat earlier weighed grams on both per-dish and per-participant MAE by 5%, score >=40 meals from >=8 people, and participant bootstrap 95% lower bound >0. No development results select methods or trigger any holdout.",
        "input_sha256": {str(path.resolve().relative_to(ROOT)): digest(path) for path in documents},
        "rgb_feature_sha256": result["features_sha256"],
    }


def pairs(source, regions):
    episodes = defaultdict(list)
    valid = {r["source_photo"]: r for r in regions}
    for r in source:
        episodes[r["group"], r["food_id"]].append(r)
    output, exclusions = [], Counter()
    for event in episodes.values():
        reference, *queries = sorted(event, key=lambda item: item["ordinal"])
        first = valid.get(reference["source_photo"])
        exclusions["no_earlier_meal"] += 1
        for query in queries:
            current = valid.get(query["source_photo"])
            if first is None or current is None:
                exclusions["missing_roi_for_reference_or_query"] += 1
                continue
            if reference["meal"] == query["meal"] or reference["ordinal"] >= query["ordinal"]:
                raise ValueError("Reference is not an earlier separate physical meal")
            output.append({
                "photo": query["source_photo"], "earlier_photo": reference["source_photo"],
                "earlier_meal": reference["meal"], "meal": query["meal"], "group": query["group"],
                "food_id": query["food_id"], "grams": query["grams"], "history": reference["grams"],
                "delta_log_area": current["log_area"] - first["log_area"],
                "delta_log_plate_aspect": current["log_plate_aspect"] - first["log_plate_aspect"],
            })
    if len(output) + sum(exclusions.values()) != len(source):
        raise ValueError("Pairs and exclusions do not account for the complete cohort")
    return output, exclusions


def with_estimates(rows, exponent):
    return [dict(r, adjusted=r["history"] * math.exp(float(np.clip(exponent * r["delta_log_area"],
                                                                  -math.log(2), math.log(2)))))
            for r in rows]


def bootstrap(rows):
    by_person = defaultdict(list)
    for row in rows:
        by_person[row["group"]].append(abs(row["history"] - row["grams"]) - abs(row["adjusted"] - row["grams"]))
    if not by_person:
        return None
    differences = np.asarray([mean(group) for group in by_person.values()])
    values = np.random.default_rng(20261125).choice(differences, size=(4000,len(differences)), replace=True).mean(axis=1)
    return {"person_equal_g": float(differences.mean()), "interval95_g": np.quantile(values, [.025,.975]).tolist()}


def evaluate(destination, protocol):
    if digest(RGB_OUT / "rgb_patches.npz") != protocol["rgb_feature_sha256"]:
        raise ValueError("Cached RGB features changed during follow-up")
    rgb = read(RGB_OUT / "result.json")
    rows = cohort()
    features = read_features(RGB_OUT)
    trusted = [r for r in rows["mask_train"] if r["source_photo"] in features
               and features[r["source_photo"]][2].sum() >= 3]
    model = fit_heatmap(trusted, features, rgb["roi_ridge"])
    roles = ("mass_train", "mass_development")
    inputs = {role: pairs(rows[role], observed(rows[role], features, model, rgb["roi_cutoff"])) for role in roles}
    train, development = (inputs[role][0] for role in roles)
    settings = {str(p): summary(with_estimates(train, p), "adjusted") for p in POWERS}
    selected = min(POWERS, key=lambda p: settings[str(p)]["participant_mae_g"])
    gram_predictions = {r["source_photo"]: r["broad_median"] for r in read(RGB_OUT / "development_predictions.json")}
    evaluated = with_estimates(development, selected)
    for row in evaluated:
        row["broad_median"] = gram_predictions[row["photo"]]
    methods = ("history", "broad_median", "adjusted")
    full = {arm: summary(evaluated, arm) for arm in methods}
    stable = [r for r in evaluated if abs(r["delta_log_plate_aspect"]) <= ASPECT_LIMIT]
    gain = bootstrap(evaluated)
    weights = full["adjusted"]
    success = (weights["meals"] >= 40 and weights["people"] >= 8 and gain["interval95_g"][0] > 0
               and all(weights[key] <= .95 * full["history"][key] for key in ("mae_g", "participant_mae_g")))
    result = {
        "train_metrics_by_exponent": settings, "chosen_exponent": selected,
        "coverage": {role: {"input_targets": len(rows[role]), "scored_pairs": len(inputs[role][0]),
                            "exclusions": inputs[role][1]} for role in roles},
        "development": full, "paired_gain": gain,
        "similar_aspect": {arm: summary(stable, arm) for arm in methods}, "similar_aspect_paired_gain": bootstrap(stable),
        "gate_passed": bool(success), "holdout_opened": False, "deployed": False,
        "protocol_sha256": digest(destination / "protocol.json"),
    }
    save(destination / "development_predictions.json", evaluated)
    result["predictions_sha256"] = digest(destination / "development_predictions.json")
    save(destination / "result.json", result)
    print(json.dumps(result, indent=2))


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
        evaluate(args.output, protocol)
