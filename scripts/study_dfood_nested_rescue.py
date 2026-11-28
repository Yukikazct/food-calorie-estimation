"""Learn which one missing dish to add, with nested participant folds."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit

from study_dfood_protected_rescue import (
    AUXILIARY, CAL_FEATURE, CAL_WORK, COHORTS, CONTROL, DEV_FEATURE, DEV_WORK,
    GALLERY, LOCAL, LOCAL_EPOCH, MENU, OUT as PREVIOUS, ROOT, SET, SINGLE, assess,
    check_control, check_frozen_output, compare, data, digest, donor_counts,
    feature_scores, frozen_models, menu_errors, menu_identity, metrics, proposals,
    put, read, save_lock, single_data, totals, train_head as train_local,
    update_total,
)
from study_dfood_dish_reporting import references
from study_dfood_region_bags import run_fold
from study_dfood_set_prediction import train_head as train_set


OUT = ROOT / "runs/dfood_nested_rescue_v1"
THRESHOLDS = (.50, .60, .70, .80, .90)
PENALTIES = (.01, .05, .20)
NEIGHBORS = 7
FEATURES = ("baseline_logit", "local_logit", "inverse_baseline_rank", "inverse_local_rank",
            "neighbor_presence", "neighbor_minus_global", "presence_region_count")


def features(base, local, weights, support, query, bank, people, grams, n_regions):
    """Bound the candidate set before computing reference-only evidence."""
    base_order = np.argsort(-base, kind="stable")
    allowed = [
        j for j in base_order[:8]
        if .04 <= base[j] < .50 and weights[j] > 0 and support[j] >= 9
    ]
    if not allowed:
        return allowed, np.empty((0, len(FEATURES)))
    local_rank = np.argsort(np.argsort(-local, kind="stable"), kind="stable") + 1
    base_rank = np.argsort(base_order, kind="stable") + 1
    order = np.argsort(-(bank @ query), kind="stable")
    _, first = np.unique(people[order], return_index=True)
    nearest = order[np.sort(first)[:NEIGHBORS]]
    if len(nearest) != NEIGHBORS:
        raise ValueError("Too few fitting neighbors")
    _, groups = np.unique(people, return_inverse=True)
    participant_equal = 1 / (max(groups + 1) * np.bincount(groups)[groups])
    neighbor_presence = (grams[nearest][:, allowed] > 0).mean(axis=0)
    global_presence = participant_equal @ (grams[:, allowed] > 0)
    clipped_logits = lambda score: logit(np.clip(score[allowed], 1e-5, 1 - 1e-5))
    return allowed, np.column_stack((
        clipped_logits(base), clipped_logits(local), 1 / base_rank[allowed], 1 / local_rank[allowed],
        neighbor_presence, neighbor_presence - global_presence, np.log1p(np.full(len(allowed), n_regions)),
    ))


def apply(model, x):
    standardized = (x - model["center"]) / model["spread"]
    return expit(standardized @ model["coefficient"] + model["intercept"])


def fit(rows, penalty):
    rows = [r for r in rows if len(r["candidates"])]
    x = np.concatenate([r["x"] for r in rows])
    y = np.concatenate([r["truth"][r["candidates"]] > 0 for r in rows])
    if not y.any() or y.all():
        raise ValueError("Missing positive or negative fitting examples")
    _, people = np.unique([r["person"] for r in rows], return_inverse=True)
    weights = np.concatenate([
        np.full(len(r["candidates"]), 1 / (len(r["candidates"]) * n))
        for r, n in zip(rows, np.bincount(people)[people], strict=True)
    ])
    weights /= weights.sum()
    center = weights @ x
    spread = np.maximum(np.sqrt(weights @ (x - center)**2), .01)
    inputs = np.column_stack((np.ones(len(x)), (x - center) / spread))

    def loss(params):
        linear = inputs @ params
        coefficients = params[1:]
        value = weights @ (np.logaddexp(0, linear) - y * linear) + .5 * penalty * (coefficients @ coefficients)
        slope = inputs.T @ ((expit(linear) - y) * weights)
        slope[1:] += penalty * coefficients
        return value, slope

    result = minimize(loss, np.zeros(inputs.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError(f"Fitting logistic rescuer failed: {result.message}")
    return {"center": center.tolist(), "spread": spread.tolist(),
            "intercept": float(result.x[0]), "coefficient": result.x[1:].tolist(), "examples": len(x)}


def best_omission(model, row, threshold):
    if not row["candidates"]:
        return None
    values = apply(model, row["x"])
    best = int(np.argmax(values))
    return row["candidates"][best] if values[best] >= threshold else None


class TrainingData:
    def __init__(self):
        self.train, _, self.codes, self.grams, self.whole, self.roles, self.tensors, self.native = data()
        self.people = np.asarray([r["group"] for r in self.train])
        if (len(self.train), len(set(self.people)), len(self.roles)) != (418, 55, 4):
            raise ValueError("Unexpected existing training set")
        self.folds = [
            np.flatnonzero([r["validation_group"] in fold for r in self.train]) for fold in self.roles
        ]
        if len(set(np.concatenate(self.folds))) != len(self.train):
            raise ValueError("Unexpected training folds")
        self.aux = (*single_data(self.codes), read(AUXILIARY / "train_pairs.json"))
        self.original = check_control()
        check_frozen_output(PREVIOUS, "training_lock.json", ("protocol.json", "selection.json", "local_oof.json"))
        self.local = {r["photo"]: r["local_scores"] for r in read(PREVIOUS / "local_oof.json")}

    def data_excluding(self, *folds):
        holdout = np.concatenate([self.folds[fold] for fold in folds])
        fitting = np.setdiff1d(np.arange(len(self.train)), holdout)
        if set(self.people[holdout]) & set(self.people[fitting]):
            raise ValueError("Participant overlap in nested fitting")
        if len(folds) == 1:
            paths = [self.train[i]["photo"] for i in holdout]
            base = np.array([self.original[p]["scores"] for p in paths], dtype=np.float32)
            weights = np.array([self.original[p]["estimates_g"] for p in paths], dtype=np.float32)
            local = np.array([self.local[p] for p in paths], dtype=np.float32)
        else:
            w = run_fold(self.train, fitting, holdout, self.tensors, self.native, True, [36])[36]
            s, _ = train_set("four_hidden_exemplars", self.train, fitting, holdout, self.tensors, self.native, self.aux, [56])
            base = (w + s[56]) / 2
            local_out, _ = train_local(
                self.train, fitting, holdout, self.tensors, self.native, self.aux[:3], self.aux[3], [LOCAL_EPOCH]
            )
            local = local_out[LOCAL_EPOCH]
            weights, _ = references(self.grams, self.whole, self.people, fitting, holdout)
        support = donor_counts(self.grams[fitting], self.people[fitting])
        rows = {}
        for row, i in enumerate(holdout):
            ids, x = features(
                base[row], local[row], weights[row], support, self.whole[i], self.whole[fitting],
                self.people[fitting], self.grams[fitting], int(self.tensors[1][i].sum()),
            )
            rows[int(i)] = {
                "person": self.people[i], "truth": self.grams[i], "weights": weights[row],
                "reported": (base[row] >= .50) & (weights[row] > 0), "candidates": ids, "x": x,
            }
        return rows


def train(output):
    from collections import defaultdict

    torch.set_num_threads(2)
    source = TrainingData()
    dependency = {
        str(p.relative_to(ROOT)): digest(p)
        for p in (Path(__file__), MENU, CONTROL/"selection_lock.json", PREVIOUS/"training_lock.json",
                  LOCAL/"training_lock.json", SET/"model.json")
    }
    output.mkdir(parents=True, exist_ok=False)
    put(output / "protocol.json", {
        "scope": "Exclude every outer participant from all heads, retrieval and binary fitting used for that outer decision. "
                 "For inner calibration proposals, retrain all heads excluding both the outer and inner folds. "
                 "Each original >=0.50 candidate and its grams is preserved. At most one addition, original rank <=8, "
                 "score >=0.04, at least nine same-dish donors. Existing subject-independent nine-peer gram recipe unchanged.",
        "features": FEATURES, "thresholds": THRESHOLDS, "l2_penalties": PENALTIES,
        "selection": "Among rules improving training misses and not increasing inclusive g or kcal MAE, choose minimum "
                     "inclusive grams then kcal. Otherwise select one nonempty diagnostic for historical replay only.",
        "all_sha256": dependency,
    })
    outer_rows = {fold: source.data_excluding(fold) for fold in range(4)}
    inner_rows = {}
    for pair in combinations(range(4), 2):
        inner_rows[pair] = source.data_excluding(*pair)
        print(f"Finished leaving out training folds {pair}", flush=True)

    density_by_code = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    density = np.array([density_by_code[c] for c in source.codes])
    aggregate = {(p, t): defaultdict(float) for p in PENALTIES for t in THRESHOLDS}
    baseline = defaultdict(float)
    for outer in range(4):
        calibration = [
            inner_rows[tuple(sorted((outer, inner)))][i]
            for inner in range(4) if inner != outer
            for i in source.folds[inner]
        ]
        queries = list(outer_rows[outer].values())
        if {r["person"] for r in calibration} & {r["person"] for r in queries}:
            raise ValueError("Outer-query labels entered meta fitting")
        for r in queries:
            update_total(baseline, r["reported"], r["weights"], r["truth"], density)
        for penalty in PENALTIES:
            model = fit(calibration, penalty)
            for r in queries:
                for threshold in THRESHOLDS:
                    reported = r["reported"].copy()
                    index = best_omission(model, r, threshold)
                    if index is not None:
                        reported[index] = True
                    update_total(aggregate[penalty, threshold], reported, r["weights"], r["truth"], density)
    if [baseline[k] for k in ("absolute_grams", "actual", "hit", "reported")] != read(CONTROL/"selection.json")["verified_baseline_counts"]:
        raise ValueError("Training reporting baseline failed parity")
    control = metrics(baseline)
    options = [{"penalty": p, "threshold": t, **metrics(x)} for (p, t), x in aggregate.items() if x["reported"] > baseline["reported"]]
    options.sort(key=lambda r: (r["inclusive_g_per_portion"], r["meal_kcal_mae"], -r["threshold"], -r["penalty"]))
    eligible = [r for r in options if all(assess(control, r, "inclusive_g_per_portion", "meal_kcal_mae", "missed").values())]
    chosen = (eligible or options)[0] if options else None
    fitted = fit([r for fold in outer_rows.values() for r in fold.values()], chosen["penalty"]) if chosen else None
    put(output / "selection.json", {
        "baseline": control, "options": options, "selected": chosen, "fitted": fitted,
        "training_gate": bool(eligible), "training_eligible_count": len(eligible),
    })
    save_lock(output, "training_lock.json", ("protocol.json", "selection.json"))
    print("Nested selection:", chosen, flush=True)


def predict(output):
    from replay_dfood_augmented_menu import cached_views

    torch.set_num_threads(2)
    check_frozen_output(output, "training_lock.json", ("protocol.json", "selection.json"))
    for path, hash_value in read(output / "protocol.json")["all_sha256"].items():
        if digest(ROOT / path) != hash_value:
            raise ValueError(f"Nested inference input changed: {path}")
    selection = read(output / "selection.json")
    train_rows, dev, _, _, _, _, tensors, _ = data()
    cal, regions, masks, whole = cached_views()
    with np.load(GALLERY, allow_pickle=False) as gallery:
        bank, people, weights = gallery["vec"].astype(np.float32), gallery["people"], gallery["grams"]
    heads = frozen_models(PREVIOUS)
    codes, _, _, _, _, support, _ = heads
    dfiles = (DEV_FEATURE, DEV_WORK, CAL_FEATURE, CAL_WORK, GALLERY)
    control = read(SET / "both_locked.json")
    records = []
    for role, rows, batch in (("development", dev, tuple(x[len(train_rows):] for x in tensors[:3])), ("calibration", cal, (regions, masks, whole))):
        previous = SET/role/"predictions.json"
        if digest(previous) != control[role]:
            raise ValueError("Fixed historical controls changed")
        base, local, grams = feature_scores(batch, heads)
        for i, (row, prior) in enumerate(zip(rows, read(previous), strict=True)):
            if row["photo"] != prior["photo"] or row["group"] != prior["person"]:
                raise ValueError("Photo or participant order differs")
            located = row.get("plate_bbox", True) is not None
            baseline = proposals(codes, base[i], grams[i], .50) if located else []
            if menu_identity(baseline) != menu_identity(prior["suggestions"]["set_prediction"]):
                raise ValueError("Fixed historical prediction differs")
            augmented = baseline.copy()
            if located and selection["selected"]:
                ids, x = features(base[i], local[i], grams[i], support, batch[2][i].numpy(),
                                  bank, people, weights, int(batch[1][i].sum()))
                idx = best_omission(selection["fitted"], {"candidates": ids, "x": x}, selection["selected"]["threshold"])
                if idx is not None:
                    augmented.append({"food_id": int(codes[idx]), "estimated_g": float(grams[i, idx])})
            records.append({"role": role, "photo": row["photo"], "person": row["group"],
                            "located": located, "baseline": baseline, "nested": augmented})
    put(output / "predictions.json", records)
    put(output / "inputs.json", {str(p.relative_to(ROOT)): digest(p) for p in dfiles})
    save_lock(output, "prediction_lock.json", ("training_lock.json", "inputs.json", "predictions.json"))


def score(output):
    from prepare_dfood_single_dish_views import allowed_table_rows

    check_frozen_output(output, "prediction_lock.json", ("training_lock.json", "inputs.json", "predictions.json"))
    data_rows = read(output / "predictions.json")
    ids = {r["photo"] for r in data_rows}
    truth = {r["id"]: r for r in allowed_table_rows(ids)}
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    report = {}
    for role, expected in COHORTS.items():
        rows = [r for r in data_rows if r["role"] == role]
        arms = {"baseline": [], "nested": []}
        for row in rows:
            source = truth[row["photo"]]
            if source["patient_group"] != row["person"]:
                raise ValueError("Different scoring participant")
            actual = {r["food_id"]: r["grams"] for r in source["portions"]}
            for key in arms:
                arms[key].append(menu_errors(row[key], actual, density, row["person"]) | {"located": row["located"]})
        summaries = {key: totals(rows) for key, rows in arms.items()}
        if (len(rows), len({r["person"] for r in rows}), summaries["baseline"]["portions"]) != expected:
            raise ValueError("Wrong historical denominator")
        gate = assess(summaries["baseline"], summaries["nested"], "all_dish_error_g_per_true_portion", "meal_total_mae_kcal", "missed")
        report[role] = {"metrics": summaries, "gate": gate, "paired_people_95": compare(arms["baseline"], arms["nested"])}
    eligible = read(output / "selection.json")["training_gate"] and all(all(r["gate"].values()) for r in report.values())
    put(output / "metrics.json", {"eligible": eligible, "cohorts": report})
    save_lock(output, "score_lock.json", ("prediction_lock.json", "metrics.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"train": train, "predict": predict, "score": score}[args.phase](args.output)
