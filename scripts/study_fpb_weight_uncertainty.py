"""Test whether fixed FPB predictions expose cases with unreliable gram estimates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.runtime import file_sha256
from score_fpb_all_dishes import checked
from study_fpb_detected_mass import DETECTOR, EXTERNAL, OUT as HISTORY, external_rows, match, read
from study_fpb_size_blend import BASE, CPU_ARCHIVE, development, group_folds, inputs
from verify_fpb_web_fusion import checked_archive, store


DEFAULT = ROOT / "runs/fpb_weight_uncertainty_v1"
ARMS = {"constant": 0, "predicted_size": 1, "size_and_disagreement": 2}
ERROR_THRESHOLD = 100.
EMPIRICAL_COVERAGE = .80
FLAG_TOP = .25
PENALTY = 12.


def weighted_quantile(x, weights, q):
    order = np.argsort(x, kind="stable")
    steps = np.cumsum(weights[order])
    return float(x[order[min(len(x) - 1, np.searchsorted(steps, q * steps[-1]))]])


def balanced_weights(g):
    _, same, counts = np.unique(g, return_inverse=True, return_counts=True)
    return 1. / counts[same]


def real_features(raw, base):
    difference = np.abs(base - raw) / BASE
    return np.column_stack((np.log1p(base), np.log1p(difference)))


def matrix(x, center, scale):
    return np.column_stack((np.ones(len(x)), np.clip((x - center) / scale, -3., 3.)))


def fit_arm(x, errors, groups, n):
    x = x[:, :n]
    w = balanced_weights(groups)
    center = np.average(x, weights=w, axis=0)
    scale = np.maximum(np.sqrt(np.average((x - center)**2, weights=w, axis=0)), .10)
    phi = matrix(x, center, scale)
    prior = np.array([0.] + [PENALTY] * n)
    large = (errors > ERROR_THRESHOLD).astype(float)
    def loss(coeff):
        logits = phi @ coeff
        penalty = coeff * prior
        objective = w @ (np.logaddexp(0., logits) - large * logits) + .5 * (penalty @ coeff)
        gradient = phi.T @ (w * (expit(logits) - large)) + penalty
        return objective, gradient
    result = minimize(loss, np.zeros(n + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Logistic risk model failed: {result.message}")
    p = expit(phi @ result.x)
    features = phi.T * w
    error_coeff = np.linalg.solve(features @ phi + np.diag(prior), features @ np.log1p(errors))
    radius_weight = weighted_quantile(errors / np.exp(phi @ error_coeff), w, EMPIRICAL_COVERAGE)
    return {"location": center.tolist(), "scale": scale.tolist(),
            "logit_coef": result.x.tolist(), "error_coef": error_coeff.tolist(), "radius_weight": radius_weight,
            "flag_at_probability_strictly_greater": weighted_quantile(p, w, 1 - FLAG_TOP)}


def evaluate_arm(model, x, baseline):
    phi = matrix(x[:, :len(model["location"])], np.array(model["location"]), np.array(model["scale"]))
    p = expit(phi @ model["logit_coef"])
    radius = np.exp(phi @ model["error_coef"]) * model["radius_weight"]
    return np.column_stack((p, p > model["flag_at_probability_strictly_greater"],
                            np.maximum(0., baseline - radius), baseline + radius))


def auc(p, y, w):
    positive, negative = p[y], p[~y]
    if not len(positive) or not len(negative):
        return None
    pairs = positive[:, None] - negative[None, :]
    credit = (pairs > 0) + .5 * (pairs == 0)
    return float((w[y] / w[y].sum()) @ credit @ (w[~y] / w[~y].sum()))


def interval_points(predicted, y):
    low, high = predicted[:, 2:].T
    outside = np.maximum(low - y, 0.) + np.maximum(y - high, 0.)
    return (outside == 0), (high - low), (high - low + 2 / (1 - EMPIRICAL_COVERAGE) * outside)


def metrics(predicted, base, y, groups):
    w = balanced_weights(groups)
    risk = np.abs(base - y) > ERROR_THRESHOLD
    p, flags = predicted[:, 0], predicted[:, 1].astype(bool)
    coverage, width, score = interval_points(predicted, y)
    mean_group = lambda a: float(np.average(a, weights=w))
    return {"matched_portions": len(y), "groups": len(set(groups)), "over100g": int(risk.sum()),
            "risk": {"auc_group_balanced": auc(p, risk, w), "brier_equal_group": mean_group((p - risk)**2),
                     "mean_predicted_risk_equal_group": mean_group(p), "observed_risk_equal_group": mean_group(risk),
                     "matched_flagged": int(flags.sum()), "matched_flagged_fraction": float(flags.mean()),
                     "large_error_flagged": int((risk & flags).sum()),
                     "large_error_rate_among_flagged": float(risk[flags].mean()) if flags.any() else None,
                     "large_error_rate_among_unflagged": float(risk[~flags].mean()) if (~flags).any() else None},
            "interval": {"covered": int(coverage.sum()), "absolute_coverage": float(coverage.mean()),
                         "equal_group_coverage": mean_group(coverage), "mean_width_g": float(width.mean()),
                         "equal_group_width_g": mean_group(width), "interval_score_equal_group_g": mean_group(score),
                         "errors_below_lower_endpoint": int(np.count_nonzero(y < predicted[:, 2])),
                         "errors_above_upper_endpoint": int(np.count_nonzero(y > predicted[:, 3]))}}


def select(output):
    pairs, _, _ = development(inputs())
    raw, base, truth = np.array([p[:3] for p in pairs]).T
    groups = np.array([p[3] for p in pairs])
    x, e = real_features(raw, base), np.abs(base - truth)
    output.mkdir(parents=True, exist_ok=False)
    store(output / "protocol.json", {
        "population": "Project-development 269 RGBs/68 source groups (380 positive matched dishes), "
                      "Five held physical-group folds. This historical cohort already selected the original context head "
                      "or the fixed .75 blend previously. The historical official validation is separate and stays "
                      "unread during selection. No official test inference or labels. Same fixed boxes and point estimates.",
        "risk": "Compare fitting-group-balanced penalized logistic models for matched absolute gram error >100. "
                "Inputs are no features, log(1+baseline estimate), or add log(1+original/context head disagreement). "
                "The training-score 75th percentile sets the strictly-greater flag cutoff. Constant scores can flag nothing.",
        "interval": "Fixed .75 center and normalized symmetric absolute error. Estimate log(1+absolute error) with "
                    "equal-group weighted ridge and the same inputs. Set interval radius by the fitting-group-weighted "
                    "80th percentile of absolute errors divided by predicted scale. The zero-clipped lower "
                    "and upper are descriptive reference bounds; no independent repeated physical-serving guarantee.",
        "locked_selection": "Risk uses held-group Brier then fewer inputs. Interval minimizes held-group "
                            "interval score subject to equal-group coverage at least .79 and no more than .01 lower "
                            "than constant. Ties favor fewer inputs. Constant is default if none qualifies. "
                            "Compare all frozen arms externally, never alter the operational choice using those labels.",
        "software": {str(path.relative_to(ROOT)): file_sha256(path) for path in
                     (Path(__file__), HISTORY / "independent_verification.json", HISTORY / "development_predictions.json",
                      ROOT / "scripts/study_fpb_size_blend.py", CPU_ARCHIVE / "lock.json", EXTERNAL / "protocol.json")},
    })
    held_results = {arm: np.empty((len(truth), 4)) for arm in ARMS}
    for held in group_folds(groups):
        fit = ~held
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("A physical group appears in both sides of a fold")
        for arm, n in ARMS.items():
            model = fit_arm(x[fit], e[fit], groups[fit], n)
            held_results[arm][held] = evaluate_arm(model, x[held], base[held])
    report = {arm: metrics(v, base, truth, groups) for arm, v in held_results.items()}
    risk = min(ARMS, key=lambda a: (report[a]["risk"]["brier_equal_group"], ARMS[a]))
    constant_coverage = report["constant"]["interval"]["equal_group_coverage"]
    qualified = [a for a in ARMS if report[a]["interval"]["equal_group_coverage"] >= max(.79, constant_coverage - .01)]
    interval = min(qualified, key=lambda a: (report[a]["interval"]["interval_score_equal_group_g"], ARMS[a])) if qualified else "constant"
    store(output / "selection.json", {
        "risk": risk, "interval": interval, "group_held_metrics": report,
        "models": {arm: fit_arm(x, e, groups, n) for arm, n in ARMS.items()},
    })
    store(output / "selection_lock.json", {name+"_sha256": file_sha256(output / f"{name}.json") for name in ("protocol", "selection")})
    print("Selected from development: risk", risk, "interval", interval, flush=True)


def selection(out):
    lock = read(out / "selection_lock.json")
    for name in ("protocol", "selection"):
        checked(out / f"{name}.json", lock[name+"_sha256"])
    for path, digest in read(out / "protocol.json")["software"].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError(f"Frozen software or corpus differs: {path}")
    return read(out / "selection.json")


def predict(out):
    models = selection(out)["models"]
    lock = read(CPU_ARCHIVE / "lock.json")
    plan = checked(CPU_ARCHIVE / "plan.json", lock["plan_sha256"])
    source = checked(CPU_ARCHIVE / "predictions.json", lock["predictions_sha256"])
    rows = []
    for photo, record in zip(plan["cohort"], source, strict=True):
        if photo["photo"] != record["photo"]:
            raise ValueError("External prediction not from the same frozen photo")
        boxes = []
        for guess in record["guesses"]:
            original, base = guess["grams_estimate"], guess["fused_g"]
            values = {}
            if original is not None and base is not None and original > 0 and base > 0:
                xf = real_features(np.array([original]), np.array([base]))
                values = {a: evaluate_arm(m, xf, np.array([base]))[0].tolist() for a, m in models.items()}
            boxes.append({k: guess[k] for k in ("bbox", "source_class_id")}
                         | {"base": base, "predictions": values})
        rows.append({k: photo[k] for k in ("photo", "sha256", "group")} | {"boxes": boxes})
    if len(rows) != 85:
        raise ValueError("External scope changed")
    store(out / "predictions.json", rows)
    store(out / "prediction_lock.json", {name + "_sha256": file_sha256(out / f"{name}.json")
                                          for name in ("selection_lock", "predictions")})


def score(out):
    selected = selection(out)
    lock = read(out / "prediction_lock.json")
    for name in ("selection_lock", "predictions"):
        checked(out / f"{name}.json", lock[name+"_sha256"])
    source = checked_archive()
    actual = {row["photo"]: row for row in read(source)}
    names = {int(i): v for i, v in read(DETECTOR / "config.json")["id2label"].items()}
    upstream = {r["photo"]: r for r in external_rows(names)}
    if set(actual) != set(upstream) or any(actual[p]["truth"] != r["truth"] for p, r in upstream.items()):
        raise ValueError("Frozen labels disagree with original FPB validation")
    counts, grouped = Counter(), []
    raw = {arm: [] for arm in ARMS}
    for row in read(out / "predictions.json"):
        record = actual[row["photo"]]
        if (record["group"], record["sha256"]) != (row["group"], row["sha256"]):
            raise ValueError("Frozen identity mismatch")
        annotations, boxes = record["truth"], row["boxes"]
        pairings = match(annotations, boxes)
        assigned = {ref["guess"] for ref in pairings}
        counts.update(photos=1, detections=len(boxes), positive_truth=sum(a["measured_grams"] is not None for a in annotations),
                      spurious_detections=len(boxes) - len(assigned),
                      detected_with_uncertainty=sum(bool(b["predictions"]) for b in boxes),
                      images_without_predictions=int(not boxes))
        for a in ARMS:
            counts[f"flags_all_detected_{a}"] += sum(b["predictions"][a][1] for b in boxes if b["predictions"])
            counts[f"flags_spurious_{a}"] += sum(
                b["predictions"][a][1] for i, b in enumerate(boxes) if i not in assigned and b["predictions"]
            )
        for pair in pairings:
            true, box = annotations[pair["truth"]]["measured_grams"], boxes[pair["guess"]]
            if true is None:
                counts["matches_unknown_grams"] += 1
            elif box["predictions"]:
                grouped.append((box["base"], true, row["group"]))
                for arm in ARMS:
                    raw[arm].append(box["predictions"][arm])
    counts["matched_positive_with_uncertainty"] = len(grouped)
    counts["missed_positive_or_weight_unavailable"] = counts["positive_truth"] - len(grouped)
    if (counts["photos"], counts["detections"], counts["positive_truth"], len(grouped), counts["spurious_detections"]) != (
        85, 246, 255, 205, 40,
    ):
        raise ValueError("External matched or all-dish denominator changed")
    b, y = np.array([r[:2] for r in grouped]).T
    g = np.array([r[2] for r in grouped])
    results = {arm: metrics(np.array(points), b, y, g) for arm, points in raw.items()}
    store(out / "metrics.json", {
        "selected_from_fitting": {k: selected[k] for k in ("risk", "interval")},
        "counts_separate_from_matched_error": dict(counts), "external_matched_only": results,
        "undetected_policy": "None of the risk scores or intervals measures the missed known portions or annotates "
                             "the true extent of pending or false dishes. Count them separately. "
                             "Only existing positive matched dishes can verify numerical errors.",
        "predictions_sha256": file_sha256(out / "predictions.json"), "official_val_label_evidence_sha256": file_sha256(source),
    })
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.phase](args.output.resolve())
