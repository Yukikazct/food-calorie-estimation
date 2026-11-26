"""Compare robust, class-centered dual-view calibration on the ECUSTFD development cohort."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np

from evaluate_reference_mask_mass import OUT as SOURCE
from evaluate_reference_mask_mass import ROOT, features, summary


OUTPUT = ROOT / "runs/ecust_dual_view_calibration_v1"
PENALTIES = (0.01, 0.1, 1.0)
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
BASELINES = ("class_median", "bbox_two", "mask_two", "mask_knn")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, contents):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write("\n")


def protocol():
    files = [Path(__file__), Path(__file__).with_name("evaluate_reference_mask_mass.py")]
    files.extend(SOURCE / name for name in (
        "protocol.json", "development_cohort.json", "development_shapes.jsonl",
        "development_metrics.json", "development_predictions.json",
    ))
    return {
        "question": "Does separately calibrating coin-scaled dual-view food shape and box-to-mask gaps improve grams over the old tied exponent and the dual-view box control?",
        "scope": "Same known food, supplied ECUSTFD food and 25 mm coin boxes, paired views and available masks as the previous development replay. Development scores were already published; final photos, features and outcomes are not read.",
        "features": "Log top mask area, log side mask average height, log top box-to-mask area ratio and log side box-to-mask height ratio. The median of group medians for each food centers each feature and anchors the mass. Fit the log actual-to-anchor ratio using group-balanced Huber regression, no fitted overall intercept. Clip the final ratio to [1/4, 4].",
        "training": "Leave out each physical group. Only the other groups fit coefficients. When calculating class anchor and centers for a fitting row, separately exclude that row's own physical group. Equal weight per fitting physical group. Select by physical-group-equal MAE across pure training folds, smaller penalty/weight tie breaks. Three independent reference groups required.",
        "huber_delta_log": log(1.25),
        "ridge_penalties": list(PENALTIES),
        "blend": "Also test geometric blends with the existing dual-view box model at the weights below. The box comparator retains its historical train-only slope. Select the blend on training LOGO alone. Weight zero is the box fallback, and cannot pass the improvement test.",
        "robust_weights_for_blend": list(BLENDS),
        "development_gate": "On >=8 groups with >=80% paired-mask coverage, beat the class median by >=10% and the fixed dual-view box by >=5%, both by-serving and by-group. No development scores enter model selection; even a pass does not authorize scoring final data.",
        "input_digests": {path.relative_to(ROOT).as_posix(): digest(path) for path in files},
    }


def measured_shape(row):
    top_mask, side_mask = row["vector"]
    top_box = row["bbox_top"] / 1.5
    side_box = row["bbox_two"] - top_box
    return [top_mask, side_mask, top_box - top_mask, side_box - side_mask]


def centers(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["food"], row["group"]].append([*measured_shape(row), row["actual"], row["bbox_two"]])
    by_food = defaultdict(list)
    for (food, group), values in grouped.items():
        by_food[food].append((group, np.median(values, axis=0)))
    return by_food


def with_baselines(rows, tables, box_slope, exclude_own=False):
    cases = []
    for row in rows:
        others = [values for group, values in tables[row["food"]] if not exclude_own or group != row["group"]]
        if len(others) < 3:
            continue
        robust_center = np.median(others, axis=0)
        prior, box_center = robust_center[-2:]
        cases.append(dict(row, delta=np.asarray(measured_shape(row)) - robust_center[:4],
                          class_median=float(prior),
                          bbox_two=float(prior * np.exp(box_slope * (row["bbox_two"] - box_center)))))
    return cases


def fit(rows, penalty):
    count = Counter(r["group"] for r in rows)
    weight = np.asarray([1 / count[r["group"]] for r in rows])
    weight /= weight.sum()
    design = np.stack([r["delta"] for r in rows])
    scale = np.maximum(np.sqrt(weight @ design**2), 0.05)
    design /= scale
    actual = np.log([r["actual"] / r["class_median"] for r in rows])
    beta = np.zeros(design.shape[1])
    for _ in range(12):
        residual = np.maximum(np.abs(actual - design @ beta), 1e-9)
        huber = weight * np.minimum(1., log(1.25) / residual)
        beta = np.linalg.solve(design.T @ (huber[:, None] * design) + penalty * np.eye(len(beta)),
                               design.T @ (huber * actual))
    return beta / scale


def predict(rows, beta):
    return [{**r, "robust": float(r["class_median"] * np.exp(np.clip(r["delta"] @ beta, -log(4), log(4))))}
            for r in rows]


def blend(rows, weight):
    return [dict(row, blend=float(row["robust"] ** weight * row["bbox_two"] ** (1 - weight))) for row in rows]


def run(out):
    rows, excluded = features("development")
    train, dev = ([r for r in rows if r["split"] == role and r.get("vector")] for role in ("train", "val"))
    groups = sorted({r["group"] for r in train})
    if set(groups) & {r["group"] for r in dev} or {r["source_portion"] for r in train} & {r["source_portion"] for r in dev}:
        raise ValueError("Physical item appeared on both sides of train/development")
    published = read(SOURCE / "development_metrics.json")
    frozen_box_slope = published["slopes"]["bbox_two"]
    cv = {p: [] for p in PENALTIES}
    for held in groups:
        selected = [row for row in train if row["group"] != held]
        table = centers(selected)
        testing = with_baselines([row for row in train if row["group"] == held], table, frozen_box_slope)
        if not testing:
            continue
        training = with_baselines(selected, table, frozen_box_slope, exclude_own=True)
        for penalty in PENALTIES:
            cv[penalty].extend(predict(testing, fit(training, penalty)))
    robust_cv = {penalty: summary(rows, "robust") for penalty, rows in cv.items()}
    selected_penalty = min(PENALTIES, key=lambda p: robust_cv[p]["group_mae"])
    blend_cv = {weight: summary(blend(cv[selected_penalty], weight), "blend") for weight in BLENDS}
    selected_weight = min(BLENDS, key=lambda w: blend_cv[w]["group_mae"])
    table = centers(train)
    fit_rows = with_baselines(train, table, frozen_box_slope, exclude_own=True)
    beta = fit(fit_rows, selected_penalty)
    forecasts = blend(predict(with_baselines(dev, table, frozen_box_slope), beta), selected_weight)
    earlier = {r["id"]: r for r in read(SOURCE / "development_predictions.json")}
    if {r["id"] for r in forecasts} != set(earlier) or len(forecasts) != 55:
        raise ValueError("Comparison does not use the same 55 development records")
    for row in forecasts:
        ref = earlier[row["id"]]
        for key in ("actual", "group", "food", "source_portion", "mixed"):
            if ref[key] != row[key]:
                raise ValueError(f"Frozen reference mismatch: {row['id']}/{key}")
        for key in ("class_median", "bbox_two"):
            if not np.isclose(ref[key], row[key], rtol=0, atol=1e-10):
                raise ValueError(f"Comparator replay mismatch: {row['id']}/{key}")
        row.update({key: ref[key] for key in ("mask_two", "mask_knn")})
        row["delta"] = row["delta"].tolist()
    modes = BASELINES + ("robust", "blend")
    metrics = {name: summary(forecasts, name) for name in modes}
    geometry_valid = sum(r["split"] == "val" for r in rows)
    gate = len(dev) >= .8 * geometry_valid and metrics["blend"]["groups"] >= 8 and all(
        metrics["blend"][key] <= .90 * metrics["class_median"][key]
        and metrics["blend"][key] <= .95 * metrics["bbox_two"][key]
        for key in ("mae", "group_mae")
    )
    result = {
        "training_groups": len(groups), "training_pairs": len(fit_rows), "training_robust_logo": robust_cv,
        "training_blends_logo": blend_cv, "ridge_penalty": selected_penalty, "robust_blend_weight": selected_weight,
        "robust_coefficients_log": beta.tolist(),
        "development_geometry_valid": geometry_valid, "development_two_masks": len(dev),
        "development_scored": len(forecasts), "geometry_exclusions_all": len(excluded),
        "development": metrics, "development_mixed": {k: summary([r for r in forecasts if r["mixed"]], k) for k in modes},
        "candidate": "blend", "gate_passed": bool(gate), "final_opened": False, "deployed": False,
        "protocol_sha256": digest(out / "protocol.json"),
    }
    save(out / "development_predictions.json", forecasts)
    result["predictions_sha256"] = digest(out / "development_predictions.json")
    save(out / "result.json", result)
    print(json.dumps({k: result[k] for k in ("ridge_penalty", "robust_blend_weight", "development", "gate_passed")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    current = protocol()
    if args.stage == "plan":
        args.output.mkdir(exist_ok=True, parents=True)
        save(args.output / "protocol.json", current)
    else:
        if read(args.output / "protocol.json") != current:
            raise ValueError("Frozen plan or inputs changed")
        run(args.output)
