"""Select a conservative FPB portion-size blend without accessing official test files."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.runtime import file_sha256
from score_fpb_all_dishes import checked, score_photo, summary
from study_fpb_detected_mass import AUDIT, DETECTOR, EXTERNAL, MANIFEST, OUT as HISTORY, development_rows, external_rows, match, read
from verify_fpb_web_fusion import DEFAULT as CPU_ARCHIVE, checked_archive, store


DEFAULT = ROOT / "runs/fpb_size_blend_v1"
BASE = .75
SIZES = ("lt150", "150to300", "ge300")
SHARES = (.50, .625, BASE, .875, 1.)
PRIORS = (8, 20, 40)
MIN_GROUPS_PER_SIZE = 8
FOLDS = 5
SEED = 20261128
INCLUSIVE = "absolute_mass_error_including_false_positives_per_positive_g"


def weight_bin(estimate):
    if estimate < 150:
        return "lt150"
    if estimate < 300:
        return "150to300"
    return "ge300"


def group_averages(errors, groups):
    return np.array([errors[groups == group].mean() for group in np.unique(groups)])


def paired_metrics(pred, truth, groups):
    error = pred - truth
    absolute = np.abs(error)
    return {"paired_dishes": len(absolute), "groups": len(set(groups)), "mae_g": float(absolute.mean()),
            "macro_group_mae_g": float(group_averages(absolute, groups).mean()),
            "signed_bias_g": float(error.mean()), "p90_absolute_error_g": float(np.quantile(absolute, .9))}


def fuse(raw, baseline, share):
    # Equivalent to (1-share)*FPB + share*context; also works with the locked
    # external replay, which retains FPB and the served 25/75 blend only.
    return raw + (baseline - raw) * (share / BASE)


def group_folds(groups):
    keys = np.unique(groups)
    order = np.random.default_rng(SEED).permutation(keys)
    return [np.isin(groups, part) for part in np.array_split(order, FOLDS)]


def fit_size_weights(raw, baseline, truth, groups, sizes, prior):
    weights = {}
    for size in SIZES:
        use = sizes == size
        support = len(set(groups[use]))
        if support < MIN_GROUPS_PER_SIZE:
            winner = BASE
        else:
            def rank(share):
                diff = np.abs(fuse(raw[use], baseline[use], share) - truth[use])
                return (float(group_averages(diff, groups[use]).mean()), abs(share - BASE), share)
            winner = min(SHARES, key=rank)
        shrunk = BASE + (winner - BASE) * support / (support + prior)
        weights[size] = {"context_share": shrunk, "unshrunk_share": winner, "fitting_groups": support}
    return weights


def inputs():
    audit = read(AUDIT)
    prior = read(HISTORY / "independent_verification.json")
    protocol = read(EXTERNAL / "protocol.json")
    original = file_sha256(MANIFEST)
    external_scope = prior["external_sources"]
    if not (
        audit["passed"] and not audit["official_test_images_used"]
        and audit["manifest_sha256"] == protocol["local_fpb_records"] == original
        and prior["verified"] and external_scope["local_photos_reaudited"] == 1717
        and external_scope["matched_local_by_raw_rgb_group_vector_or_joint_dhash"] == 0
    ):
        raise ValueError("Independent training vs external-val identity review changed")
    return prior


def development(prior):
    cache = HISTORY / "development_predictions.json"
    images = checked(cache, prior["development"]["prediction_sha256"])
    names = {int(i): v for i, v in read(DETECTOR / "config.json")["id2label"].items()}
    annotations = {r["photo"]: r for r in development_rows(names)}
    pairs, classes, sizes = [], defaultdict(set), defaultdict(set)
    for im in images:
        source = annotations.pop(im["photo"])
        if any(source[k] != im[k] for k in ("sha256", "group", "truth")):
            raise ValueError("Frozen development identity or published annotations changed")
        refs = match(im["truth"], im["guesses"])
        if refs != im["matches"]:
            raise ValueError("Frozen class and geometry pairing changed")
        for assignment in refs:
            label = im["truth"][assignment["truth"]]
            pred = im["guesses"][assignment["guess"]]
            y, raw, context = label["measured_grams"], pred["grams_estimate"], pred["context_grams"]
            if not all(value is not None and value > 0 for value in (y, raw, context)):
                continue
            base = (1 - BASE) * raw + BASE * context
            size = weight_bin(base)
            classes[label["source_class"]].add(im["group"])
            sizes[size].add(im["group"])
            pairs.append((raw, base, y, im["group"], size))
    if annotations or (len(images), len({r[3] for r in pairs}), len(pairs), len(classes)) != (269, 68, 380, 90):
        raise ValueError("Unexpected disjoint development population")
    return pairs, {k: len(v) for k, v in classes.items()}, {k: len(v) for k, v in sizes.items()}


def select(output):
    prior = inputs()
    pairs, class_support, size_support = development(prior)
    raw, baseline, truth = np.array([r[:3] for r in pairs]).T
    groups, sizes = np.array([r[3:] for r in pairs]).T
    candidates = {prior_groups: np.empty_like(baseline) for prior_groups in PRIORS}
    fitting = {p: [] for p in candidates}
    output.mkdir(parents=True, exist_ok=False)
    store(output / "protocol.json", {
        "scope": "Develop only on 269 project development images from the official train split, with "
                 "68 physical group components kept intact across folds. The current context checkpoint already used those "
                 "groups for prior checkpoint selection, making the fit-stage comparison descriptive. All project source "
                 "bytes, decoded pixels, physical groups, mass-vector and paired-dHash overlap were screened out of "
                 "the later 85 official validation RGBs. Reused historical val, no untouched official test use.",
        "method": "Class-specific fitting requires at least eight independent groups per parameter. No class qualifies "
                  "therefore only low/medium/high size bins on the existing .75 estimated grams can change weights. "
                  "For each bin choose context share by equally-weighted fitting group MAE, then distance from .75. "
                  "Shrink winning shares toward .75 with actual fitting group counts versus prior counts; "
                  "test shrink strengths by held-source-group repetitions. Official validation never changes the choice. "
                  "Missing baseline or original grams preserve current fallback. No detector score, class or box changes.",
        "selection": "Group-held validation: lower micro and macro matched MAE required. Among eligible choose "
                     "smallest macro group MAE then smallest micro MAE then strongest prior. Otherwise keep fixed .75 "
                     "and retain one diagnostic candidate only. External replay compares both arms on the same matches "
                     "and all weighed dishes plus unmatched detection weights, including original omitted portions.",
        "size_breaks_g_on_prediction": [150, 300], "shares_before_shrink": SHARES, "prior_groups": PRIORS,
        "requested_min_fit_groups": MIN_GROUPS_PER_SIZE, "seed": SEED, "folds": FOLDS,
        "sources_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in
                           (Path(__file__), AUDIT, MANIFEST, HISTORY / "independent_verification.json",
                            HISTORY / "development_predictions.json", EXTERNAL / "protocol.json",
                            CPU_ARCHIVE / "lock.json")},
    })
    baseline_metric = paired_metrics(baseline, truth, groups)
    for held in group_folds(groups):
        fit = ~held
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("A physical group appears in both sides of a fold")
        for p, prediction in candidates.items():
            weights = fit_size_weights(raw[fit], baseline[fit], truth[fit], groups[fit], sizes[fit], p)
            prediction[held] = fuse(raw[held], baseline[held],
                                    np.array([weights[k]["context_share"] for k in sizes[held]]))
            fitting[p].append(weights)
    scores = {p: paired_metrics(pred, truth, groups) for p, pred in candidates.items()}

    def order(p):
        return scores[p]["macro_group_mae_g"], scores[p]["mae_g"], -p

    valid = [p for p, metric in scores.items()
             if all(metric[k] < baseline_metric[k] for k in ("macro_group_mae_g", "mae_g"))]
    selected = min(valid, key=order) if valid else None
    diagnostic = min(candidates, key=order)
    actual = selected if selected is not None else diagnostic
    selection = {
        "size_group_support": size_support, "class_group_support": class_support,
        "class_specific_supported": [k for k, v in class_support.items() if v >= MIN_GROUPS_PER_SIZE],
        "group_held_baseline": baseline_metric, "group_held_candidates": scores, "group_held_fold_weights": fitting,
        "selected_prior": selected, "diagnostic_prior": diagnostic, "replayed_prior": actual,
        "external_fixed_size_weights": fit_size_weights(raw, baseline, truth, groups, sizes, actual),
    }
    store(output / "selection.json", selection)
    store(output / "selection_lock.json", {name + "_sha256": file_sha256(output / f"{name}.json")
                                          for name in ("protocol", "selection")})
    print(json.dumps({k: selection[k] for k in ("group_held_baseline", "group_held_candidates", "selected_prior")},
                     ensure_ascii=False))


def checked_selection(out):
    lock = read(out / "selection_lock.json")
    for name in ("protocol", "selection"):
        checked(out / f"{name}.json", lock[name + "_sha256"])
    protocol = read(out / "protocol.json")
    for p, digest in protocol["sources_sha256"].items():
        if file_sha256(ROOT / p) != digest:
            raise ValueError(f"Input used by frozen selection changed: {p}")
    return read(out / "selection.json")


def predict(out):
    selection = checked_selection(out)
    lock = read(CPU_ARCHIVE / "lock.json")
    plan = checked(CPU_ARCHIVE / "plan.json", lock["plan_sha256"])
    rows = checked(CPU_ARCHIVE / "predictions.json", lock["predictions_sha256"])
    if len(rows) != 85 or [row["photo"] for row in rows] != [row["photo"] for row in plan["cohort"]]:
        raise ValueError("External photolist changed")
    weights = selection["external_fixed_size_weights"]
    forecasts = []
    for row, image in zip(rows, plan["cohort"], strict=True):
        boxes = []
        for estimate in row["guesses"]:
            old, raw = estimate["fused_g"], estimate["grams_estimate"]
            new = old
            if old is not None and raw is not None:
                new = float(fuse(raw, old, weights[weight_bin(old)]["context_share"]))
            boxes.append({k: estimate[k] for k in ("bbox", "source_class_id", "source_class")}
                         | {"baseline": old, "adaptive": new})
        forecasts.append({k: image[k] for k in ("photo", "group", "sha256")} | {"boxes": boxes})
    store(out / "predictions.json", forecasts)
    store(out / "prediction_lock.json", {name + "_sha256": file_sha256(out / f"{name}.json")
                                          for name in ("selection", "selection_lock", "predictions")})


def score(out):
    selection = checked_selection(out)
    lock = read(out / "prediction_lock.json")
    for name in ("selection", "selection_lock", "predictions"):
        checked(out / f"{name}.json", lock[name + "_sha256"])
    rows = read(out / "predictions.json")
    actual = {r["photo"]: r for r in read(checked_archive())}
    mapped_names = {int(i): v for i, v in read(DETECTOR / "config.json")["id2label"].items()}
    upstream = {row["photo"]: row for row in external_rows(mapped_names)}
    if any(row["truth"] != upstream[k]["truth"] for k, row in actual.items()):
        raise ValueError("Historical val truth conflicts with upstream")
    arms = ("baseline", "adaptive")
    whole = defaultdict(list)
    paired = []
    budget = Counter()
    for row in rows:
        source = actual[row["photo"]]
        if (source["group"], source["sha256"]) != (row["group"], row["sha256"]):
            raise ValueError("External inference and truth do not refer to same original")
        boxes = row["boxes"]
        assignments = match(source["truth"], boxes)
        pairs = [(m["truth"], m["guess"]) for m in assignments]
        for arm in arms:
            whole[arm].append(score_photo(source, [box[arm] for box in boxes], pairs))
        for i, j in pairs:
            box = boxes[j]
            target = source["truth"][i]["measured_grams"]
            if target is not None and all(box[arm] is not None for arm in arms):
                paired.append((box["baseline"], box["adaptive"], target, source["group"], weight_bin(box["baseline"])))
                budget[weight_bin(box["baseline"])] += 1
    values = {arm: summary(entries) for arm, entries in whole.items()}
    if (values["baseline"]["photos"], values["baseline"]["groups"], values["baseline"]["positive"], len(paired)) != (
        85, 27, 255, 205,
    ):
        raise ValueError("Historical val cohort counts differ")
    a, b, y = np.array([p[:3] for p in paired]).T
    g, size = np.array([p[3:] for p in paired]).T
    delta = np.abs(b - y) - np.abs(a - y)
    groups = np.unique(g)
    sums = np.array([delta[g == group].sum() for group in groups])
    counts = np.array([np.count_nonzero(g == group) for group in groups])
    picks = np.random.default_rng(SEED).integers(len(groups), size=(10000, len(groups)))
    bootstrap = sums[picks].sum(1) / counts[picks].sum(1)
    summary_matched = {key: paired_metrics(v, y, g) for key, v in zip(arms, (a, b), strict=True)}
    eligibility = selection["selected_prior"] is not None and all([
        summary_matched["adaptive"]["mae_g"] < summary_matched["baseline"]["mae_g"],
        summary_matched["adaptive"]["macro_group_mae_g"] < summary_matched["baseline"]["macro_group_mae_g"],
        values["adaptive"][INCLUSIVE] <= values["baseline"][INCLUSIVE],
    ])
    store(out / "metrics.json", {
        "external_images_adapted": sum(any(box["baseline"] != box["adaptive"] for box in row["boxes"]) for row in rows),
        "requested_gate_met_descriptive_only": eligibility, "eligible_for_automatic_deployment": False,
        "validation_fixed_weights": selection["external_fixed_size_weights"], "fitting_selected_prior": selection["selected_prior"],
        "source_groups_covered_by_matched_arms": len(groups), "paired_matches": summary_matched,
        "paired_micro_delta_g_and_ci95": [float(delta.mean()), *np.quantile(bootstrap, [.025, .975]).tolist()],
        "all_weighed_and_unmatched": values,
        "paired_by_frozen_predicted_size": {k: {arm: paired_metrics(pred[size == k], y[size == k], g[size == k])
                                              for arm, pred in zip(arms, (a, b), strict=True)}
                                           for k in SIZES if budget[k]},
        "stage_lock_sha256": file_sha256(out / "prediction_lock.json"),
    })
    print(json.dumps({"external_matched": summary_matched,
                      "inclusive_g": {arm: v[INCLUSIVE] for arm, v in values.items()},
                      "fixed_weights": selection["external_fixed_size_weights"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.phase](args.output.resolve())
