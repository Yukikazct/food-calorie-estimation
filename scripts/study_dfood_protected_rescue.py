"""Check whether regional evidence can recover one dish without deleting any baseline report."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from study_dfood_local_rerank import (
    CAL_FEATURE, CAL_WORK, COHORTS, CONTROL, DEV_FEATURE, DEV_WORK, GALLERY, MENU, ROOT, SET,
    OUT as LOCAL, check_control, check_frozen_output, compare, data, digest, load_reranker,
    menu_errors, menu_identity, metrics, proposals, put, read, save_lock, totals, train_head, update_total, utc,
)
from study_dfood_set_prediction import AUXILIARY, SINGLE, load_models
from study_dfood_singleton_supervision import single_data


OUT = ROOT / "runs/dfood_protected_rescue_v1"
BASE_CUT = 0.50
LOCAL_EPOCH = 48
BASE_SHARE = 0.70
MIN_DONORS = 9
GRID = tuple(product((5, 8), (0.04, 0.10), (0.20, 0.35, 0.50, 0.65)))


def donor_counts(grams, people):
    return np.array([len(np.unique(people[column > 0])) for column in grams.T])


def rescue_index(original, local, grams, support, config):
    """Return at most one missing name that both whole-plate and local evidence support."""
    rank_limit, minimum_baseline, minimum_local = config
    ranked = np.argsort(-original, kind="stable")[:rank_limit]
    eligible = ranked[(original[ranked] < BASE_CUT) & (original[ranked] >= minimum_baseline)
                      & (local[ranked] >= minimum_local) & (grams[ranked] > 0)
                      & (support[ranked] >= MIN_DONORS)]
    if not len(eligible):
        return None
    scores = BASE_SHARE * original[eligible] + (1 - BASE_SHARE) * local[eligible]
    return int(eligible[np.argmax(scores)])


def paired_menus(codes, original, local, grams, support, config):
    baseline = proposals(codes, original, grams, BASE_CUT)
    rescue = rescue_index(original, local, grams, support, config)
    enhanced = baseline.copy()
    if rescue is not None:
        enhanced.append({"food_id": int(codes[rescue]), "estimated_g": float(grams[rescue]),
                         "score": float(original[rescue]), "local_score": float(local[rescue]),
                         "reference_people": min(int(support[rescue]), MIN_DONORS)})
    return {"baseline": baseline, "rescue": enhanced}


def assess(baseline, challenger, grams, kcal, misses):
    return {
        "inclusive_g_does_not_increase": challenger[grams] <= baseline[grams],
        "meal_kcal_does_not_increase": challenger[kcal] <= baseline[kcal],
        "misses_decrease": challenger[misses] < baseline[misses],
    }


def train(output):
    torch.set_num_threads(2)
    train_rows, _, codes, grams, _, folds, tensors, native = data()
    baseline_by_photo = check_control()
    if (len(train_rows), len(folds), len({r["group"] for r in train_rows})) != (418, 4, 55):
        raise ValueError("Training cohort changed")
    single = single_data(codes)
    pairs = read(AUXILIARY / "train_pairs.json")
    dependencies = (Path(__file__).resolve(), MENU, CONTROL / "selection_lock.json",
                    LOCAL / "training_lock.json", SINGLE / "crop_receipt.json", AUXILIARY / "train_pairs.json")
    output.mkdir(parents=True, exist_ok=False)
    put(output / "protocol.json", {
        "utc": utc(), "baseline_cut": BASE_CUT, "local_head_epochs": LOCAL_EPOCH,
        "base_share_for_candidate_ranking": BASE_SHARE, "min_same_dish_donors": MIN_DONORS,
        "grid_columns": ["max_baseline_rank", "minimum_baseline_score", "minimum_local_score"],
        "grid": GRID, "design": "Preserve every baseline report and all its fields. Append at most one omitted dish. "
                                "Local head is refit on other-person training folds. Keep same-dish grams fixed. "
                                "Choose with fewer misses and no worse inclusive grams and meal kcal on training folds. "
                                "If none qualifies, freeze the best nonempty option for diagnosis only.",
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in dependencies},
    })
    people = np.asarray([r["group"] for r in train_rows])
    recipes = {int(r["id"]): r["kcal_per_100g"] / 100 for r in read(MENU)}
    densities = np.array([recipes[c] for c in codes])
    scores = {config: defaultdict(float) for config in (None, *GRID)}
    fold_receipts, oof, used = [], [], set()
    for number, fold in enumerate(folds, 1):
        query_mask = np.array([r["validation_group"] in fold for r in train_rows])
        fit, held = np.flatnonzero(~query_mask), np.flatnonzero(query_mask)
        if set(people[fit]) & set(people[held]) or used.intersection(held):
            raise ValueError("Person or meal leakage across training folds")
        used.update(held.tolist())
        support = donor_counts(grams[fit], people[fit])
        local, _ = train_head(train_rows, fit, held, tensors, native, single, pairs, [LOCAL_EPOCH])
        local = local[LOCAL_EPOCH]
        for at, index in enumerate(held):
            row = baseline_by_photo[train_rows[index]["photo"]]
            if row["fold"] != number or row["participant"] != people[index] or row["truth_g"] != grams[index].tolist():
                raise ValueError("Frozen and current fold rows disagree")
            baseline = np.asarray(row["scores"], dtype=np.float32)
            estimates = np.asarray(row["estimates_g"], dtype=np.float32)
            normal = (baseline >= BASE_CUT) & (estimates > 0)
            truth = grams[index]
            update_total(scores[None], normal, estimates, truth, densities)
            for config in GRID:
                extra = rescue_index(baseline, local[at], estimates, support, config)
                changed = normal.copy()
                if extra is not None:
                    changed[extra] = True
                update_total(scores[config], changed, estimates, truth, densities)
            oof.append({"photo": row["photo"], "local_scores": local[at].tolist()})
        fold_receipts.append({"fold": number, "held_people": sorted(set(people[held])), "photos": len(held)})
        print(f"Local crop head OOF fold {number}/{len(folds)}", flush=True)
    if len(used) != len(train_rows) or len(baseline_by_photo) != len(used):
        raise ValueError("Missing fold output")
    results = {config: metrics(score) for config, score in scores.items()}
    baseline = results[None]
    counts = [baseline[key] for key in ("absolute_grams", "actual", "hit", "reported")]
    if counts != read(CONTROL / "selection.json")["verified_baseline_counts"]:
        raise ValueError("Training baseline does not reproduce")
    proposals_ranked = sorted(
        (config for config in GRID if results[config]["reported"] > baseline["reported"]),
        key=lambda c: (results[c]["inclusive_g_per_portion"], results[c]["meal_kcal_mae"], results[c]["missed"], c),
    )
    eligible = [c for c in proposals_ranked if all(assess(baseline, results[c], "inclusive_g_per_portion", "meal_kcal_mae", "missed").values())]
    chosen = eligible[0] if eligible else proposals_ranked[0]
    put(output / "selection.json", {
        "baseline": baseline, "selected": {"config": chosen, **results[chosen]},
        "training_gate": bool(eligible), "training_eligible_count": len(eligible),
        "grid": [{"config": config, **results[config]} for config in GRID],
        "codes": codes, "folds": fold_receipts,
    })
    put(output / "local_oof.json", oof)
    save_lock(output, "training_lock.json", ("protocol.json", "selection.json", "local_oof.json"))
    print("Selected", chosen, "training gate", bool(eligible), flush=True)


def frozen_models(output):
    check_frozen_output(output, "training_lock.json", ("protocol.json", "selection.json", "local_oof.json"))
    for path, value in read(output / "protocol.json")["sha256"].items():
        if digest(ROOT / path) != value:
            raise ValueError(f"Changed study input: {path}")
    selection = read(output / "selection.json")
    codes, visual, (_, epoch, _, _) = load_reranker(LOCAL)
    spec, whole_head, regional_head, mix, cut = load_models(SET)
    if epoch != LOCAL_EPOCH or spec["codes"] != codes.tolist() or selection["codes"] != codes.tolist() or cut != BASE_CUT:
        raise ValueError("Frozen menu or local model changed")
    with np.load(GALLERY, allow_pickle=False) as gallery:
        if gallery["codes"].tolist() != codes.tolist():
            raise ValueError("Food codes differ across frozen inputs")
        support = donor_counts(gallery["grams"], gallery["people"])
    return codes, visual, whole_head, regional_head, mix, support, selection["selected"]["config"]


def feature_scores(features, heads):
    from replay_dfood_augmented_menu import masses_for

    codes, visual, whole_head, regional_head, mix, _, _ = heads
    with torch.inference_mode():
        original = mix * whole_head.probabilities(*features).numpy() + (1 - mix) * regional_head(*features).sigmoid().numpy()
        region = visual(*features[:2]).numpy()
    weight_codes, grams = masses_for(features[-1])
    if not np.array_equal(weight_codes, codes):
        raise ValueError("Weight columns changed")
    return original, region, grams


def predict(output):
    from replay_dfood_augmented_menu import cached_views

    torch.set_num_threads(2)
    heads = frozen_models(output)
    codes, _, _, _, _, support, config = heads
    train_rows, development, _, _, _, _, tensors, _ = data()
    calibration, regions, masks, whole = cached_views()
    cohorts = {"development": (development, tuple(x[len(train_rows):] for x in tensors[:3])),
               "calibration": (calibration, (regions, masks, whole))}
    comparable = read(SET / "both_locked.json")
    artifacts = (DEV_FEATURE, DEV_WORK, CAL_FEATURE, CAL_WORK, GALLERY, SET / "both_locked.json")
    records = []
    for role, (rows, features) in cohorts.items():
        previous = SET / role / "predictions.json"
        artifacts += (previous,)
        if digest(previous) != comparable[role]:
            raise ValueError(f"Changed original {role} baseline receipt")
        original, region, weights = feature_scores(features, heads)
        for i, (row, historic) in enumerate(zip(rows, read(previous), strict=True)):
            located = row.get("plate_bbox", True) is not None
            if (row["photo"] != historic["photo"] or row["group"] != historic["person"]
                    or row["meal"] != historic["meal"] or digest(ROOT / row["path"]) != row["image_sha256"]):
                raise ValueError(f"Unverified historical RGB row: {row['photo']}")
            menus = paired_menus(codes, original[i], region[i], weights[i], support, config) if located else {"baseline": [], "rescue": []}
            if menu_identity(menus["baseline"]) != menu_identity(historic["suggestions"]["set_prediction"]):
                raise ValueError(f"Original menu mismatch for {row['photo']}")
            records.append({"role": role, "photo": row["photo"], "person": row["group"], "located": located,
                            "image_path": row["path"], "proposals": menus})
    put(output / "prediction_receipt.json", {"sha256": {str(p.relative_to(ROOT)): digest(p) for p in artifacts}})
    put(output / "predictions.json", records)
    save_lock(output, "prediction_lock.json", ("training_lock.json", "prediction_receipt.json", "predictions.json"))
    print("Both historical RGB cohorts sealed before scoring", flush=True)


def score(output):
    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    check_frozen_output(output, "prediction_lock.json", ("training_lock.json", "prediction_receipt.json", "predictions.json"))
    for path, value in read(output / "prediction_receipt.json")["sha256"].items():
        if digest(ROOT / path) != value:
            raise ValueError(f"Changed RGB cohort source: {path}")
    rows = read(output / "predictions.json")
    ids = {r["photo"] for r in rows}
    if len(ids) != len(rows) or Counter(r["role"] for r in rows) != Counter({r: e[0] for r, e in COHORTS.items()}):
        raise ValueError("Two complete historical cohorts are required")
    by_photo = {r["id"]: r for r in allowed_table_rows(ids)}
    diet = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    selection = read(output / "selection.json")
    result = {"training_gate": selection["training_gate"], "config": selection["selected"]["config"], "cohorts": {}}
    details = []
    for role, (meals, people, portions) in COHORTS.items():
        matches = [row for row in rows if row["role"] == role]
        arrays = {"baseline": [], "rescue": []}
        rescues = Counter()
        for row in matches:
            source = by_photo[row["photo"]]
            truth = {r["food_id"]: r["grams"] for r in source["portions"]}
            if len(truth) != len(source["portions"]) or source["patient_group"] != row["person"]:
                raise ValueError("Unexpected duplicate food or patient in weighed reference")
            base, added = (row["proposals"][key] for key in arrays)
            if not len(base) <= len(added) <= len(base) + 1 or added[:len(base)] != base:
                raise ValueError("Rescue unexpectedly modified the original menu")
            if len(added) > len(base):
                rescues["correct" if added[-1]["food_id"] in truth else "incorrect"] += 1
            errors = {key: menu_errors(value, truth, diet, row["person"]) | {"located": row["located"]}
                      for key, value in row["proposals"].items()}
            for key, error in errors.items():
                arrays[key].append(error)
            details.append({**row, "actual_dishes": truth, "errors": errors})
        baseline, rescue = (totals(array) for array in arrays.values())
        old = read(SET / role / "metrics.json")["metrics"]["set_prediction"]
        if (len(matches), len({r["person"] for r in matches}), baseline["portions"]) != (meals, people, portions):
            raise ValueError(f"Historical cohort counts changed for {role}")
        if any(not np.isclose(baseline[key], value, atol=1.e-9, rtol=1.e-12) for key, value in old.items()):
            raise ValueError(f"Historical baseline metrics did not reproduce for {role}")
        checks = assess(baseline, rescue, "all_dish_error_g_per_true_portion", "meal_total_mae_kcal", "missed")
        result["cohorts"][role] = {"baseline": baseline, "rescue": rescue, "additions": dict(rescues), "gate": checks,
                                    "paired_95": compare(arrays["baseline"], arrays["rescue"])}
        print(role, dict(rescues), checks, flush=True)
    result["eligible"] = result["training_gate"] and all(all(r["gate"].values()) for r in result["cohorts"].values())
    put(output / "metrics.json", result)
    put(output / "per_meal.json", details)
    put(output / "reference_receipt.json", {"source_table_sha256": digest(CHECKED_TABLE)})
    save_lock(output, "score_lock.json", ("prediction_lock.json", "metrics.json", "per_meal.json", "reference_receipt.json"))
    print("Release eligible:", result["eligible"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"train": train, "predict": predict, "score": score}[args.action](args.output.resolve())


if __name__ == "__main__":
    main()
