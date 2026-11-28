"""Train and evaluate a region-only DFood-TJ candidate reranker."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import menu_errors, menu_identity, totals
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import CAL_FEATURE, CAL_WORK, DEV_FEATURE, DEV_WORK, GALLERY, MENU, SET, digest, put, read, utc
from study_dfood_dish_reporting import metrics, update_total
from study_dfood_region_bags import SEED, data
from study_dfood_set_prediction import AUXILIARY, SINGLE, load_models
from study_dfood_singleton_supervision import single_data

OUT = ROOT / "runs/dfood_local_rerank_v1"
CONTROL = ROOT / "runs/dfood_dish_reporting_v1/training"
COHORTS = {"development": (89, 13, 360), "calibration": (69, 10, 271)}
EPOCHS = (8, 24, 48)
SHARES = (.15, .30, .50, .70, 1.)
THRESHOLDS = (.35, .40, .45, .50, .55, .60, .65)
BASELINE = ("baseline", 0, 0., .50)
CONFIGS = (BASELINE,) + tuple(
    (method, epoch, share, threshold)
    for method in ("blend", "boost")
    for epoch in EPOCHS
    for share in SHARES
    for threshold in THRESHOLDS
    if method != "boost" or share >= .50
)


class LocalDishHead(nn.Module):
    """A region classifier and a plate-level noisy-OR over the visible proposals."""

    def __init__(self, dishes):
        super().__init__()
        self.region = nn.Linear(384, dishes + 1)

    def forward(self, regions, valid):
        probs = self.region(regions * 15).softmax(-1)[..., :-1] * valid[..., None]
        return -torch.expm1(torch.log1p(-probs.clamp(max=1. - 1.e-7)).sum(1))


def exemplars(tensors, native, single, pairs, train, fitting):
    fitting_idx = set(fitting.tolist())
    fitting_people = {train[i]["group"] for i in fitting}
    vectors, people, labels = native
    use = np.isin(people, list(fitting_people))
    native_source = (vectors[use], labels[use])
    views, vectors, labels = single
    eligible = [i for i, row in enumerate(views) if row["group"] in fitting_people and labels[i] >= 0]
    matched = [row for row in pairs if row["train_idx"] in fitting_idx
               and views[row["single_idx"]]["group"] in fitting_people]
    paired_vectors = torch.stack([tensors[0][r["train_idx"], r["region_pos"]] for r in matched])
    paired_labels = labels[[r["single_idx"] for r in matched]]
    single_source = (torch.cat((vectors[eligible], paired_vectors)), torch.cat((labels[eligible], paired_labels)))
    return native_source, single_source


def train_head(train, fitting, queries, tensors, native, single, pairs, epochs):
    regions, masks, _, labels = tensors
    sources = exemplars(tensors, native, single, pairs, train, fitting)
    people = Counter(train[i]["group"] for i in fitting)
    weights = np.array([1. / people[train[i]["group"]] for i in fitting])
    weights /= weights.sum()
    rng = np.random.default_rng(SEED)
    aux_rng = np.random.default_rng(SEED + 1)
    torch.manual_seed(SEED)
    model = LocalDishHead(labels.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.025)

    def region_loss():
        selected = [aux_rng.choice(len(vectors), size=32) for vectors, _ in sources]
        crops = torch.cat([v[idx] for (v, _), idx in zip(sources, selected, strict=True)])
        targets = torch.cat([y[idx] for (_, y), idx in zip(sources, selected, strict=True)])
        return F.cross_entropy(model.region(crops * 15), targets)

    def step(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for _ in range(48):
        step(region_loss())

    scores = {}
    for epoch in range(1, max(epochs) + 1):
        for start in range(0, len(fitting), 40):
            indices = rng.choice(fitting, size=min(40, len(fitting) - start), replace=True, p=weights)
            output = model(regions[indices], masks[indices]).clamp(1.e-6, 1. - 1.e-6)
            step(F.binary_cross_entropy(output, labels[indices]) + .30 * region_loss())
        if epoch in epochs and queries.size:
            with torch.inference_mode():
                scores[epoch] = model(regions[queries], masks[queries]).numpy()
    return scores, model.eval()


def rerank(baseline, local, method, share):
    if method == "blend":
        return (1. - share) * baseline + share * local
    if method == "boost":
        return np.maximum(baseline, share * local)
    if method == "baseline":
        return baseline
    raise ValueError(f"Unknown evidence fusion: {method}")


def check_control():
    lock = read(CONTROL / "selection_lock.json")
    if digest(CONTROL / "fold_predictions.jsonl") != lock["fold_predictions_sha256"]:
        raise ValueError("Frozen out-of-fold baseline scores have changed")
    with (CONTROL / "fold_predictions.jsonl").open() as stream:
        return {r["photo"]: r for r in map(json.loads, stream)}


def check_frozen_output(output, stage, paths):
    lock = read(output / stage)
    for name in paths:
        if digest(output / name) != lock["sha256"][name]:
            raise ValueError(f"Frozen research artifact has changed: {name}")
    return lock


def save_lock(output, stage, paths):
    put(output / stage, {"utc": utc(), "sha256": {name: digest(output / name) for name in paths}})


def train(output):
    torch.set_num_threads(2)
    baseline_by_photo = check_control()
    train_rows, _, codes, grams, _, folds, tensors, native = data()
    single = single_data(codes)
    pairs = read(AUXILIARY / "train_pairs.json")
    if (len(train_rows), len({r["group"] for r in train_rows}), len(folds), len(baseline_by_photo)) != (418, 55, 4, 418):
        raise ValueError("Training cohort or fold count changed")
    density_by_code = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    density = np.array([density_by_code[c] for c in codes])
    tracked = (Path(__file__).resolve(), MENU, SINGLE / "crop_receipt.json", AUXILIARY / "train_pairs.json",
               CONTROL / "selection_lock.json", SET / "selection.json", SET / "model.json")
    output.mkdir(parents=True, exist_ok=False)
    put(output / "protocol.json", {
        "utc": utc(),
        "inputs_sha256": {str(p.relative_to(ROOT)): digest(p) for p in tracked},
        "scope": "One regional visual classifier. No whole plate coordinates/features input to the new head. "
                 "Named crops come only from fitting participants. Regional presence learned from weighed fitting meal names, "
                 "not weights. Candidate baseline scores, same-dish reference grams and their provenance are frozen.",
        "selection": "Use only the four existing training-person folds. A challenger needs lower pooled inclusive grams "
                     "and meal kcal MAE and strictly fewer missed dishes on training. Compare strictly eligible candidates "
                     "by inclusive grams, then meal kcal, then tuple order. If none qualify, record the best challenger "
                     "for descriptive evaluation, with release ineligible regardless of later metrics. "
                     "Freeze model and threshold then both external-to-fit sets of predicted menus before consulting their answers.",
        "configs": [list(c) for c in CONFIGS],
        "evaluation": "Same historical development and calibration cohorts as threshold study. No final 98 meals. "
                      "Release requires fewer misses plus no worsening in inclusive grams or meal kcal MAE in each cohort.",
    })
    people = np.array([r["group"] for r in train_rows])
    all_totals = {c: defaultdict(float) for c in CONFIGS}
    fold_receipts = []
    queried = set()
    for number, held in enumerate(folds, 1):
        supported = np.array([row["validation_group"] not in held for row in train_rows])
        fitting, queries = np.flatnonzero(supported), np.flatnonzero(~supported)
        if set(people[fitting]) & set(people[queries]) or queried.intersection(queries.tolist()):
            raise ValueError("People or queries cross training folds")
        queried.update(queries.tolist())
        entries = [baseline_by_photo[train_rows[j]["photo"]] for j in queries]
        for j, row in zip(queries, entries, strict=True):
            if row["fold"] != number or row["participant"] != people[j] or row["truth_g"] != grams[j].tolist():
                raise ValueError("Frozen and current fold rows disagree")
        original = np.array([r["scores"] for r in entries], dtype=np.float32)
        estimates = np.array([r["estimates_g"] for r in entries], dtype=np.float32)
        measured = grams[queries]
        local, _ = train_head(train_rows, fitting, queries, tensors, native, single, pairs, EPOCHS)
        fold_rows = []
        for key in CONFIGS:
            method, epoch, share, threshold = key
            score = rerank(original, local.get(epoch), method, share)
            chosen = (score >= threshold) & (estimates > 0)
            fold_total = defaultdict(float)
            for idx in range(len(chosen)):
                update_total(fold_total, chosen[idx], estimates[idx], measured[idx], density)
            for metric, value in fold_total.items():
                all_totals[key][metric] += value
            fold_rows.append({"config": list(key), **metrics(fold_total)})
        fold_receipts.append({"fold": number, "fitting_people": len(set(people[fitting])),
                              "query_people": sorted(set(people[queries])), "metrics": fold_rows})
        print(f"Fitted local visual head on fold {number}/{len(folds)}", flush=True)
    if len(queried) != len(train_rows):
        raise ValueError("A training meal did not receive an out-of-fold evaluation")
    scored = {config: metrics(totals) for config, totals in all_totals.items()}
    baseline = scored[BASELINE]
    verified = [baseline[key] for key in ("absolute_grams", "actual", "hit", "reported")]
    if verified != read(CONTROL / "selection.json")["verified_baseline_counts"]:
        raise ValueError("Threshold-study baseline did not reproduce")
    goals = ("inclusive_g_per_portion", "meal_kcal_mae", "missed")
    candidates = sorted(CONFIGS[1:], key=lambda key: (*(scored[key][g] for g in goals), key))
    eligible = [key for key in candidates if all(scored[key][g] < baseline[g] for g in goals)]
    chosen = eligible[0] if eligible else candidates[0]
    _, local_model = train_head(train_rows, np.arange(len(train_rows)), np.array([], dtype=int),
                                tensors, native, single, pairs, [chosen[1]])
    with (output / "reranker.npz").open("xb") as stream:
        np.savez(stream, codes=np.asarray(codes), weights=local_model.region.weight.detach().numpy(),
                 bias=local_model.region.bias.detach().numpy())
    put(output / "selection.json", {
        "baseline": {"config": list(BASELINE), **baseline},
        "selected": {"config": list(chosen), **scored[chosen]},
        "training_gate": bool(eligible),
        "training_eligible_count": len(eligible),
        "grid": [{"config": list(key), **scored[key]} for key in candidates],
        "folds": fold_receipts,
    })
    save_lock(output, "training_lock.json", ("protocol.json", "selection.json", "reranker.npz"))
    print(f"Selected {chosen}; train release gate {bool(eligible)}; inclusive grams "
          f"{baseline['inclusive_g_per_portion']:.2f} → {scored[chosen]['inclusive_g_per_portion']:.2f}", flush=True)


def load_reranker(output):
    check_frozen_output(output, "training_lock.json", ("protocol.json", "selection.json", "reranker.npz"))
    for path, expected in read(output / "protocol.json")["inputs_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed training dependency: {path}")
    with np.load(output / "reranker.npz", allow_pickle=False) as previous:
        codes = previous["codes"]
        local = LocalDishHead(len(codes))
        local.load_state_dict({"region.weight": torch.from_numpy(previous["weights"]),
                               "region.bias": torch.from_numpy(previous["bias"])})
    return codes, local.eval(), read(output / "selection.json")["selected"]["config"]


def proposals(codes, scores, weights, cut):
    return [{"food_id": int(codes[j]), "estimated_g": float(weights[j]), "score": float(scores[j])}
            for j in np.argsort(-scores, kind="stable") if scores[j] >= cut and weights[j] > 0]


def predict(output):
    from replay_dfood_augmented_menu import cached_views, masses_for

    torch.set_num_threads(2)
    codes, local, (rule, _, strength, cut) = load_reranker(output)
    training, development, _, _, _, _, tensors, _ = data()
    calibration, regions, masks, whole = cached_views()
    spec, net, base, mix, original_cut = load_models(SET)
    if spec["codes"] != codes.tolist() or original_cut != BASELINE[-1]:
        raise ValueError("Frozen baseline codes or cutoff changed")
    training_people = {r["group"] for r in training}
    historical_lock = read(SET / "both_locked.json")
    paths = [DEV_FEATURE, CAL_FEATURE, DEV_WORK, CAL_WORK, GALLERY, SET / "both_locked.json"]
    records = []
    for role, rows, features in (("development", development, tuple(t[len(training):] for t in tensors[:3])),
                                 ("calibration", calibration, (regions, masks, whole))):
        expected_n, expected_people, _ = COHORTS[role]
        people = {r["group"] for r in rows}
        historical_path = SET / role / "predictions.json"
        paths.append(historical_path)
        if (len(rows) != expected_n or len(people) != expected_people or training_people & people
                or digest(historical_path) != historical_lock[role]):
            raise ValueError(f"Unexpected historical cohort identity: {role}")
        controls = read(historical_path)
        with torch.inference_mode():
            original = mix * net.probabilities(*features).numpy() + (1. - mix) * base(*features).sigmoid().numpy()
            altered = rerank(original, local(*features[:2]).numpy(), rule, strength)
        weight_codes, weights = masses_for(features[-1])
        if not np.array_equal(codes, weight_codes):
            raise ValueError("Reference gram columns changed")
        for i, (row, historic) in enumerate(zip(rows, controls, strict=True)):
            triplet = row["photo"], row["group"], row["meal"]
            if (triplet != (historic["photo"], historic["person"], historic["meal"])
                    or digest(ROOT / row["path"]) != row["image_sha256"]):
                raise ValueError(f"Historical RGB identity mismatch: {role}/{row['photo']}")
            located = row.get("plate_bbox", True) is not None
            baseline = proposals(codes, original[i], weights[i], original_cut) if located else []
            if menu_identity(baseline) != menu_identity(historic["suggestions"]["set_prediction"]):
                raise ValueError(f"Historical ordered name/grams mismatch: {role}/{row['photo']}")
            challenge = proposals(codes, altered[i], weights[i], cut) if located else []
            records.append({"role": role, "photo": row["photo"], "person": row["group"], "meal": row["meal"],
                            "image_path": row["path"], "image_sha256": row["image_sha256"], "located": located,
                            "proposals": {"baseline": baseline, "rerank": challenge}})
    if len({r["photo"] for r in records}) != 158:
        raise ValueError("Two historical sets must contain 158 different photos")
    put(output / "prediction_receipt.json", {"sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths}})
    put(output / "predictions.json", records)
    save_lock(output, "prediction_lock.json", ("training_lock.json", "prediction_receipt.json", "predictions.json"))
    print("Sealed both baseline and reranker on 158 RGB inputs before reading their labels", flush=True)


def score(output):
    check_frozen_output(output, "training_lock.json", ("protocol.json", "selection.json", "reranker.npz"))
    check_frozen_output(output, "prediction_lock.json", ("training_lock.json", "prediction_receipt.json", "predictions.json"))
    for path, expected in read(output / "prediction_receipt.json")["sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed evaluation dependency: {path}")
    records = read(output / "predictions.json")
    IDs = {r["photo"] for r in records}
    if len(records) != len(IDs) or Counter(r["role"] for r in records) != Counter({r: s[0] for r, s in COHORTS.items()}):
        raise ValueError("To score, predictions must cover both full cohorts")

    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    labels = {r["id"]: r for r in allowed_table_rows(IDs)}
    if set(labels) != IDs:
        raise ValueError("Weighed dataset omitted historical photos")
    recipes = {r["id"]: r for r in read(MENU)}
    density = {code: item["kcal_per_100g"] / 100 for code, item in recipes.items()}
    result = {"selection": read(output / "selection.json")["selected"]["config"], "cohorts": {}}
    details = []
    for role, (num_meals, num_people, num_portions) in COHORTS.items():
        role_records = [r for r in records if r["role"] == role]
        if len({r["person"] for r in role_records}) != num_people:
            raise ValueError(f"Unexpected number of participants in {role}")
        arrays = {"baseline": [], "rerank": []}
        for row in role_records:
            weighed = labels[row["photo"]]
            truth = {r["food_id"]: r["grams"] for r in weighed["portions"]}
            if row["person"] != weighed["patient_group"] or len(truth) != len(weighed["portions"]):
                raise ValueError(f"Ambiguous or inconsistent scale record for {row['photo']}")
            errors = {key: menu_errors(guess, truth, density, row["person"]) | {"located": row["located"]}
                      for key, guess in row["proposals"].items()}
            for key, values in errors.items():
                arrays[key].append(values)
            details.append({**row, "actual_dishes": truth, "errors": errors})
        scores = {key: totals(values) for key, values in arrays.items()}
        baseline, challenger = scores["baseline"], scores["rerank"]
        original = read(SET / role / "metrics.json")["metrics"]["set_prediction"]
        if ((baseline["meals"], baseline["portions"]) != (num_meals, num_portions)
                or any(not np.isclose(baseline[key], value, rtol=1.e-12, atol=1.e-9) for key, value in original.items())):
            raise ValueError(f"Historical baseline error failed to reproduce: {role}")
        checks = {key: challenger[key] <= baseline[key] for key in
                  ("all_dish_error_g_per_true_portion", "meal_total_mae_kcal")}
        checks["missed"] = challenger["missed"] < baseline["missed"]
        result["cohorts"][role] = {
            "people": num_people, "metrics": scores, "gate": checks,
            "paired_people_bootstrap_95": compare(arrays["baseline"], arrays["rerank"]),
        }
        print(role, {r: {k: s[k] for k in ("missed", "extra", "all_dish_error_g_per_true_portion", "meal_total_mae_kcal")}
                     for r, s in scores.items()}, flush=True)
    result["training_gate"] = read(output / "selection.json")["training_gate"]
    result["eligible"] = result["training_gate"] and all(all(s["gate"].values()) for s in result["cohorts"].values())
    put(output / "per_meal.json", details)
    put(output / "metrics.json", result)
    put(output / "score_receipt.json", {"weighed_table_sha256": digest(CHECKED_TABLE)})
    save_lock(output, "score_lock.json", ("prediction_lock.json", "metrics.json", "per_meal.json", "score_receipt.json"))
    print("Release eligible:", result["eligible"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"train": train, "predict": predict, "score": score}[args.action](args.output.resolve())


if __name__ == "__main__":
    main()
