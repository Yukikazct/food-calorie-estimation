"""Test serving-scale geometry on the released Singapore food atlas photographs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median

import numpy as np

from study_dfood_roi_depth_mass import ROOT, digest, read, save

SOURCE = ROOT / "data/processed/singapore_food_atlas_series_v1"
OUT = ROOT / "runs/singapore_atlas_portion_geometry_v1"
PREFIX = "sg-atlas-rgb-scale-v1/"
REGULARIZERS = (.05, .2, 1.)
SINGLE_BASE = "tableware_median"
SINGLE_ARMS = ("image_area", "plate_relative_area", "diameter_scaled_area")
REFERENCE_BASE = "reference_grams"
REFERENCE_ARMS = ("area_linear", "solid_power", "adjusted_ratio")
FOLDS = 5


def order(group):
    return sha256((PREFIX + group).encode()).hexdigest()


def metadata():
    paths = {name: SOURCE / (name + ".json") for name in ("photos", "series_groups", "answer_key", "audit")}
    audit = read(paths["audit"])
    if any(digest(SOURCE / name) != value for name, value in audit["output_sha256"].items()):
        raise ValueError("Audited atlas inputs changed")
    photos, groups = (read(paths[key]) for key in ("photos", "series_groups"))
    counts = Counter(row["series_group"] for row in photos.values())
    if (len(photos) != audit["verified_image_count"] or set(groups) != set(counts)
            or any(len(groups[key]["edible_grams_in_display_order"]) != count for key, count in counts.items())
            or len({row["image_sha256"] for row in photos.values()}) != len(photos)):
        raise ValueError("The source atlas series and photo identities must be distinct")
    return photos, sorted(groups, key=order), paths


def freeze(destination):
    photos, groups, paths = metadata()
    if len(groups) != 67:
        raise ValueError("Require all 67 atlas series")
    development, final = groups[14:], groups[:14]
    protocol = {
        "source": "https://doi.org/10.3389/fnut.2026.1930409",
        "question": "Do automatic RGB footprint and the supplied diameter beat historical serving "
                    "medians across held-out recipe series? Separately, can footprint ratios improve "
                    "when given one reference photo and its actual weight?",
        "population": "Tripod, fixed nominal 45° and standard published tableware. All repeated "
                      "portions within a published photo series kept in a single fold. Preparation "
                      "or tableware may be repeated across entries without released specimen IDs. "
                      "No claim about mixed food plates, phone photos, or independent households.",
        "split": "First 14 groups ranked by a fixed seeded SHA-256 are untouched evaluation groups. "
                 "Every other published series contributes to five group-fold development. "
                 "No evaluation feature extraction or development parameter changes before decision.",
        "primary_single": "Each image separately; published plate or bowl width explicitly supplied "
                          "alongside a known plate or bowl. Estimate image area, fraction of dish "
                          "or projected diameter-scaled area from automatic regions. Ignore display "
                          "order and group ID at inference. All fitting medians and invariant "
                          "transform parameters are training-series only. Fallback to the same "
                          "tableware training median when visual geometry is incomplete.",
        "reference": "Each ordered pair of different photographs in the same assigned food series "
                     "supplies one actual reference portion weight and the reference RGB photograph. "
                     "Target weights are never inputs or used to order the pair. Use no template "
                     "routine or ranking by measured grams. This is a distinct two-photo reference "
                     "study, not the primary single-photo scope.",
        "comparisons": "Group-balanced robust prediction of log residual, clipped to one-third "
                       "through triple the prior. Single photo compares medians with each size proxy. "
                       "Reference compares holding the reference weight constant, direct footprint "
                       "ratio, fixed similar-shape volume exponent 1.5, or a train-fitted exponent. "
                       "Missing visual estimates preserve all expected targets with baseline fallback.",
        "decision": "Freeze score winner by development group-macro MAE then portion MAE. "
                    "The single candidate must beat tableware median by 5% on both reported MAEs, "
                    "cover 65% of eligible portions, and have a paired source-series bootstrap upper "
                    "endpoint below zero versus that median. The reference candidate must "
                    "similarly improve over both unchanged reference weight and fixed solid "
                    "exponent; it cannot authorize single-photo claims. The holdout requires its "
                    "own frozen feature file and is opened only for passed scopes.",
        "regularizers": list(REGULARIZERS),
        "development": development, "final": final,
        "development_photos": sum(row["series_group"] in development for row in photos.values()),
        "final_photos": sum(row["series_group"] in final for row in photos.values()),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (*paths.values(), Path(__file__))},
    }
    destination.mkdir(parents=True, exist_ok=False)
    save(destination / "protocol.json", protocol)


def role_rows(stage, evidence, features_path):
    photos, _, _ = metadata()
    features = read(features_path)
    role = "development" if stage == "develop" else "final"
    declared = {key: photo for key, photo in photos.items() if photo["series_group"] in evidence[role]}
    if set(features) != set(declared):
        raise ValueError("Require exactly one automatic feature receipt per assigned photo, including abstentions")
    answers = read(SOURCE / "answer_key.json")
    records = []
    for key, photo in declared.items():
        visual, answer = features[key], answers[key]
        if digest(ROOT / photo["image_path"]) != photo["image_sha256"] or not (
                visual["image_sha256"] == photo["image_sha256"] == answer["image_sha256"]):
            raise ValueError("Unverified image, answer or feature source")
        tool = re.fullmatch(r"(\d+(?:\.\d+)?)\s*cm\s+(plate|bowl)", answer["published_tableware"], re.I)
        measured = float(answer["edible_weight_g"])
        if not 0 < measured <= 2500:
            raise ValueError("Unexpected edible weight")
        def positive(field):
            value = visual.get(field)
            return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None

        area = positive("food_area_px")
        plate = positive("plate_area_px")
        span = positive("plate_span_px")
        image_area = photo["width"] * photo["height"]
        if area and area > image_area or plate and plate > image_area:
            raise ValueError("Region receipt outside source image area")
        width = float(tool[1]) if tool else None
        frame = {"photo": key, "series": photo["series_group"], "grams": measured,
                 "food_name": answer["food_name"], "tableware": answer["published_tableware"],
                 "ware_type": tool[2].lower() if tool else "other", "diameter_cm": width,
                 "image_area": area / image_area if area else None,
                 "plate_relative_area": area / plate if area and plate and area < plate else None,
                 "diameter_scaled_area": area * (width / span) ** 2 if area and width and span else None}
        records.append(frame)
    return records


def fitting_medians(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["series"]].append(row)
    by_ware, by_type = defaultdict(list), defaultdict(list)
    series_values = []
    for group in groups.values():
        value = median(row["grams"] for row in group)
        series_values.append(value)
        by_ware[group[0]["tableware"]].append(value)
        by_type[group[0]["ware_type"]].append(value)
    return (median(series_values), {key: median(vals) for key, vals in by_ware.items() if len(vals) >= 3},
            {key: median(vals) for key, vals in by_type.items() if len(vals) >= 3})


def prior(row, anchors):
    common, by_ware, by_type = anchors
    return by_ware.get(row["tableware"], by_type.get(row["ware_type"], common))


def group_weights(rows):
    counts = Counter(row["series"] for row in rows)
    weights = np.asarray([1. / counts[row["series"]] for row in rows])
    return weights / weights.sum()


def slope(x, y, weights, regularization, reference=0.):
    x, y = np.asarray(x), np.asarray(y)
    scale = max(float(np.sqrt(weights @ (x ** 2))), .1)
    x = x / scale
    beta = reference * scale
    for _ in range(12):
        residual = abs(y - x * beta)
        w = weights * np.minimum(1., math.log(1.35) / np.maximum(1e-7, residual))
        beta = max(0., float((w @ (x * y) + regularization * reference * scale)
                             / (w @ (x * x) + regularization)))
    return beta / scale


def single_fit(train, arm, penalty, mutable):
    usable = [row for row in train if all(row[feature] is not None for feature in SINGLE_ARMS)]
    if len(usable) < 12:
        raise ValueError("Insufficient common automatic region, ware and scale fitting support")
    centers = {}
    for kind in {row["ware_type"] for row in usable}:
        centers[kind] = median(math.log(row[arm]) for row in usable if row["ware_type"] == kind)
    x = [math.log(row[arm]) - centers[row["ware_type"]] for row in usable]
    y = [math.log(row["grams"] / prior(row, mutable[row["series"]])) for row in usable]
    return centers, slope(x, y, group_weights(usable), penalty)


def single_forecasts(train, validation, candidates):
    main = fitting_medians(train)
    groups = {row["series"] for row in train}
    cross = {key: fitting_medians([row for row in train if row["series"] != key]) for key in groups}
    specs = {arm: {p: single_fit(train, arm, p, cross) for p in candidates[arm]} for arm in candidates}
    outputs = {}
    for row in validation:
        anchor = prior(row, main)
        out = dict(row, tableware_median=anchor)
        for arm, values in specs.items():
            for p, (centers, power) in values.items():
                feature = row[arm]
                residual = 0.
                if feature is not None and row["ware_type"] in centers:
                    residual = power * (math.log(feature) - centers[row["ware_type"]])
                out[config_key(arm, p)] = anchor * float(np.exp(np.clip(residual, -math.log(3), math.log(3))))
        outputs[row["photo"]] = out
    return outputs


def config_key(arm, p):
    return f"{arm}_r{p:.2f}"


def make_pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["series"]].append(row)
    records = []
    for key, series in groups.items():
        for reference in series:
            for target in series:
                if target["photo"] == reference["photo"]:
                    continue
                left = reference["plate_relative_area"]
                right = target["plate_relative_area"]
                ratio = math.log(right / left) if left is not None and right is not None else None
                records.append({"reference_photo": reference["photo"], "photo": target["photo"], "series": key,
                                "reference_grams": reference["grams"], "grams": target["grams"], "ratio": ratio})
    return records


def reference_forecasts(train, validation, candidates):
    usable = [row for row in make_pairs(train) if row["ratio"] is not None]
    if len(usable) < 20:
        raise ValueError("Insufficient common RGB area pairs")
    ratios = [row["ratio"] for row in usable]
    actual = [math.log(row["grams"] / row["reference_grams"]) for row in usable]
    power = {p: slope(ratios, actual, group_weights(usable), p, 1.) for p in candidates}
    outputs = {}
    for row in make_pairs(validation):
        factor = row["ratio"] or 0.
        start = row["reference_grams"]
        outputs[row["reference_photo"], row["photo"]] = dict(row, area_linear=start * math.exp(factor),
            solid_power=start * math.exp(1.5 * factor),
            **{config_key("adjusted_ratio", p): start * math.exp(float(np.clip(
                exp * factor, -math.log(5.), math.log(5.)))) for p, exp in power.items()})
    return outputs


def metrics(rows, arm):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["series"]].append(abs(row[arm] - row["grams"]))
    errors = [v for values in by_group.values() for v in values]
    return {"mae": mean(errors), "group_mae": mean(map(mean, by_group.values())),
            "p90": float(np.quantile(errors, .90)), "n": len(rows), "series": len(by_group)}


def interval(rows, arm, base):
    groups = defaultdict(list)
    for row in rows:
        groups[row["series"]].append(abs(row[arm] - row["grams"]) - abs(row[base] - row["grams"]))
    keys = sorted(groups)
    totals = np.array([sum(groups[key]) for key in keys])
    counts = np.array([len(groups[key]) for key in keys])
    idx = np.random.default_rng(20261125).integers(0, len(keys), (5000, len(keys)))
    return np.quantile(totals[idx].sum(1) / counts[idx].sum(1), [.025, .975]).tolist()


def normalized_score(result):
    return (result["group_mae"], result["mae"])


def result_for(rows, methods, selected, controls, supported):
    metrics_by_arm = {arm: metrics(rows, arm) for arm in methods}
    differences = {control: interval(rows, selected, control) for control in controls}
    gate = (supported >= .65 * len(rows)
            and all(differences[control][1] < 0. and all(metrics_by_arm[selected][k] <= .95 * metrics_by_arm[control][k]
                for k in ("mae", "group_mae")) for control in controls))
    return {"metrics": metrics_by_arm, "selected": selected, "paired_error_delta_95_g": differences,
            "supported": supported, "gate_passed": bool(gate)}


def develop(records, plan):
    groups = plan["development"]
    image_rows, pair_rows = [], []
    candidates = {arm: REGULARIZERS for arm in SINGLE_ARMS}
    for fold in range(FOLDS):
        excluded = set(groups[fold::FOLDS])
        fitting = [row for row in records if row["series"] not in excluded]
        validation = [row for row in records if row["series"] in excluded]
        image_rows.extend(single_forecasts(fitting, validation, candidates).values())
        pair_rows.extend(reference_forecasts(fitting, validation, REGULARIZERS).values())
    image_metrics = {config_key(arm, p): metrics(image_rows, config_key(arm, p))
                     for arm, values in candidates.items() for p in values}
    pair_metrics = {config_key("adjusted_ratio", p): metrics(pair_rows, config_key("adjusted_ratio", p))
                    for p in REGULARIZERS}
    single_choice = {arm: min(REGULARIZERS, key=lambda p: (normalized_score(image_metrics[config_key(arm, p)]), p))
                     for arm in SINGLE_ARMS}
    best_single = min(SINGLE_ARMS, key=lambda arm: (normalized_score(image_metrics[config_key(arm, single_choice[arm])]), arm))
    best_pair = min(REGULARIZERS, key=lambda p: (normalized_score(pair_metrics[config_key("adjusted_ratio", p)]), p))
    for row in image_rows:
        for arm in SINGLE_ARMS:
            row[arm + "_grams"] = row[config_key(arm, single_choice[arm])]
    for row in pair_rows:
        row["adjusted_ratio"] = row[config_key("adjusted_ratio", best_pair)]
    single = result_for(image_rows, (SINGLE_BASE, *(arm + "_grams" for arm in SINGLE_ARMS)),
                        best_single + "_grams", (SINGLE_BASE,), sum(row[best_single] is not None for row in image_rows))
    reference = result_for(pair_rows, (REFERENCE_BASE, *REFERENCE_ARMS), "adjusted_ratio",
                           (REFERENCE_BASE, "solid_power"), sum(row["ratio"] is not None for row in pair_rows))
    return {"single_photo": single, "paired_reference": reference,
            "selection": {"single_penalties": single_choice, "paired_penalty": best_pair,
                          "single_choice": best_single},
            "train_cv": {"single": image_metrics, "reference": pair_metrics}}, image_rows, pair_rows


def final(records, test, plan, lock):
    selected = lock["selection"]
    result, image_rows, pair_rows = {}, [], []
    if lock["single_photo"]["gate_passed"]:
        params = {arm: [p] for arm, p in selected["single_penalties"].items()}
        image_rows = list(single_forecasts(records, test, params).values())
        for row in image_rows:
            for arm, (p,) in params.items():
                row[arm + "_grams"] = row[config_key(arm, p)]
        chosen = selected["single_choice"]
        result["single_photo"] = result_for(image_rows, (SINGLE_BASE, *(arm + "_grams" for arm in SINGLE_ARMS)),
            chosen + "_grams", (SINGLE_BASE,), sum(row[chosen] is not None for row in image_rows))
    if lock["paired_reference"]["gate_passed"]:
        p = selected["paired_penalty"]
        pair_rows = list(reference_forecasts(records, test, [p]).values())
        for row in pair_rows:
            row["adjusted_ratio"] = row[config_key("adjusted_ratio", p)]
        result["paired_reference"] = result_for(pair_rows, (REFERENCE_BASE, *REFERENCE_ARMS), "adjusted_ratio",
            (REFERENCE_BASE, "solid_power"), sum(row["ratio"] is not None for row in pair_rows))
    return result, image_rows, pair_rows


def evaluate(stage, destination, feature_file):
    plan = read(destination / "protocol.json")
    for path, expected in plan["source_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Frozen source or implementation changed")
    result_file = destination / f"{stage}.json"
    if result_file.exists() or (destination / f"{stage}_predictions.json").exists():
        raise FileExistsError("Already scored")
    if stage == "final":
        dev = read(destination / "develop.json")
        if (not dev["single_photo"]["gate_passed"] and not dev["paired_reference"]["gate_passed"]
                or dev["protocol_sha256"] != digest(destination / "protocol.json")
                or dev["predictions_sha256"] != digest(destination / "develop_predictions.json")):
            raise ValueError("No development-approved candidate")
        dev_features = ROOT / dev["feature_file"]
        if digest(dev_features) != dev["features_sha256"]:
            raise ValueError("Changed development feature receipt")
        records = role_rows("develop", plan, dev_features)
    rows = role_rows(stage, plan, feature_file)
    result, single, reference = develop(rows, plan) if stage == "develop" else final(records, rows, plan, dev)
    save(destination / f"{stage}_predictions.json", {"single_photo": single, "paired_reference": reference})
    save(result_file, result | {"feature_file": str(feature_file.resolve().relative_to(ROOT)),
                               "features_sha256": digest(feature_file),
                               "predictions_sha256": digest(destination / f"{stage}_predictions.json"),
                               "protocol_sha256": digest(destination / "protocol.json"), "deployed": False})
    print(json.dumps({key: val for key, val in result.items() if key != "train_cv"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "develop", "final"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.output)
    elif args.features is None:
        parser.error("Evaluation requires the separate fixed automatic feature receipt")
    else:
        evaluate(args.stage, args.output, args.features)
