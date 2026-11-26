"""Test photo-feature differences against earlier real same-dish portions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "runs/dfood_rice_personal_time_v1"
FEATURES = ROOT / "runs/chinese_portion_study_v1/features"
OUTPUT = ROOT / "runs/dfood_reference_photo_delta_v1"
MENU = ROOT / "data/chinese_portion_menu.json"
ROLES = ("train", "development")
MODELS = ("menu", "menu_and_photo")
BASELINES = ("same_dish", "history", "historical_blend")
PENALTIES = (0.1, 1.0, 10.0)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value, *, lines=False):
    with path.open("x", encoding="utf-8") as handle:
        if lines:
            for row in value:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_cohorts():
    receipt = read(HISTORY / "cohort_receipt.json")
    food_ids = {row["id"] for row in read(MENU)["foods"]}
    hashes = receipt["source_metadata_hashes"]
    for path, expected in hashes.items():
        if not path.endswith(".npz") and digest(ROOT / path) != expected:
            raise ValueError(f"Source record changed: {path}")
    cohorts = {}
    for role in ROLES:
        name = f"cohort_{role}.jsonl"
        path = HISTORY / name
        if digest(path) != receipt["role_artifact_hashes"][name]:
            raise ValueError(f"Cohort changed: {role}")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        keys = {(r["person"], r["meal"], r["food_id"]) for r in records}
        if len(keys) != len(records) or not all(
            r["food_id"] in food_ids and np.isfinite(r["grams"]) and r["grams"] > 0
            and r["meal"] == f'{r["person"]}-m{r["ordinal"]:03d}'
            for r in records
        ):
            raise ValueError(f"Invalid train/development meal-dish records: {role}")
        cohorts[role] = records
    for key in ("id", "component", "meal", "person"):
        if {r[key] for r in cohorts["train"]} & {r[key] for r in cohorts["development"]}:
            raise ValueError(f"Cross-role source reuse: {key}")
    return cohorts


def protocol(cohorts):
    paths = [Path(__file__), HISTORY / "cohort_receipt.json", HISTORY / "fit.json", MENU,
             FEATURES.parent / "feature_protocol.json"]
    cache = {}
    for role, rows in cohorts.items():
        for identifier in sorted({r["id"] for r in rows}):
            path = FEATURES / f"{identifier}.npz"
            cache[identifier] = digest(path) if path.is_file() else None
    return {
        "question": "Does the change in DINOv2 plate-image features from a same-person earlier weighed meal reduce named-dish gram error beyond the known menu and personal history?",
        "scope": "DFood-TJ research replay on pre-audited participant-disjoint train and development cohorts. No calibration or held-out role labels or predictions are read. Known target name and complete menu lists are user-input surrogates, only the earlier serving is weighed.",
        "source_cohort": "One representative per physical meal after dropping unresolved or cross-role foreground components and retaining one row per measured dish per meal. Keep original roles, and use the earliest real same-person same-dish portion as the sole fixed reference.",
        "source_guard": "Verify hashes, exclude either image of any cross-role SHA-256 or <=5-bit dHash match, and exclude similarly duplicated query/reference pairs within role. An unavailable first reference is never replaced with a later reference.",
        "baselines": "Training same-dish median (>=8 meals and >=3 people); prior person's measured grams; fixed prior train-only blend from the published replay; fitted nonvisual menu/portion-history correction.",
        "features": "Target log(query grams / earlier grams). Nonvisual inputs are the difference in binary sets of named dishes and log(earlier grams / independent population median). Photo arm adds differences in L2-normalized DINOv2-S CLS from cached ellipse-masked full plates. No plate total, query weights, other-dish weights, date, identifiers or meal ordinals enter either regressor. Only pair construction uses chronology or identifiers.",
        "fit": "Five fixed participant folds within train. Fit participant-balanced, centered and scaled ridge and select penalty by out-of-person participant-balanced gram MAE jointly across folds. Within fitting rows the population median excludes the row's participant. Clip correction ratio to [0.5, 2]. Refit once on all training participants then score development.",
        "penalties": list(PENALTIES),
        "report": "Common paired coverage; per-portion, per-meal and per-participant MAE, signed error, P90; same set of dishes subgroup; participant-cluster paired bootstrap (4000 resamples, seed 20261125) of participant-equal MAE difference. Positive signal requires >=30 target meals, >=8 people and >=5% lower ordinary and participant MAE versus every control with positive gains on the bootstrap lower bound versus the menu control. This criterion does not authorize opening a previous holdout or deployment.",
        "input_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
        "photo_feature_sha256": cache,
    }


def load_inputs(cohorts, source_plan):
    food_indices = {food["id"]: i for i, food in enumerate(read(MENU)["foods"])}
    menus = {}
    features = {}
    identities = {}
    for role, records in cohorts.items():
        for row in records:
            menu = menus.setdefault(row["id"], np.zeros(len(food_indices), dtype=np.float64))
            menu[food_indices[row["food_id"]]] = 1
        identities[role] = {}
        for identifier in sorted({r["id"] for r in records}):
            path = FEATURES / f"{identifier}.npz"
            if source_plan["photo_feature_sha256"][identifier] is None:
                continue
            with np.load(path, allow_pickle=False) as cached:
                identities[role][identifier] = str(cached["source_sha"]), int(str(cached["dhash"]), 16)
                if "dino" not in cached:
                    continue
                tokens = cached["dino"]
                if tokens.shape != (17, 384) or not np.isfinite(tokens).all():
                    raise ValueError(f"Invalid DINO features: {identifier}")
                embedding = tokens[0].astype(np.float64)
                norm = np.linalg.norm(embedding)
                if norm <= 0:
                    raise ValueError(f"Empty DINO embedding: {identifier}")
                features[identifier] = embedding / norm
    blocked = set()
    cross_hits = []
    for train_id, (train_sha, train_hash) in identities["train"].items():
        for dev_id, (dev_sha, dev_hash) in identities["development"].items():
            minimum = (train_hash ^ dev_hash).bit_count()
            if train_sha == dev_sha or minimum <= 5:
                blocked.update((train_id, dev_id))
                cross_hits.append({"train": train_id, "development": dev_id, "dhash_distance": minimum,
                                   "same_bytes": train_sha == dev_sha})
    all_identities = identities["train"] | identities["development"]
    return menus, features, all_identities, blocked, cross_hits


def pair_queries(rows, inputs):
    menus, features, identities, blocked, _ = inputs
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["person"], row["food_id"]].append(row)
    counts = Counter(source_dishes=len(rows), source_meals=len({r["meal"] for r in rows}),
                     source_people=len({r["person"] for r in rows}))
    paired = []
    for history in grouped.values():
        first, *queries = sorted(history, key=lambda row: row["ordinal"])
        counts["first_references_no_earlier_portion"] += 1
        for query in queries:
            a, b = first["id"], query["id"]
            if a in blocked or b in blocked:
                counts["cross_role_image_match"] += 1
                continue
            if a not in features or b not in features:
                counts["missing_photo_feature"] += 1
                continue
            sha_a, hash_a = identities[a]
            sha_b, hash_b = identities[b]
            if sha_a == sha_b or (hash_a ^ hash_b).bit_count() <= 5:
                counts["same_or_near_duplicate_reference"] += 1
                continue
            paired.append((first, query, menus[b] - menus[a], features[b] - features[a]))
    if len(rows) != len(paired) + sum(value for key, value in counts.items() if not key.startswith("source")):
        raise ValueError("Pair counts do not cover the source cohort")
    counts["valid_visual_pairs_before_dish_support"] = len(paired)
    return paired, dict(counts)


def dish_medians(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["food_id"]].append(row)
    return {food: median(r["grams"] for r in group) for food, group in grouped.items()
            if len(group) >= 8 and len({r["person"] for r in group}) >= 3}


def design(pairs, populations):
    designs = {method: [] for method in MODELS}
    metadata = []
    for first, query, menu, photo in pairs:
        population = populations[query["person"]].get(query["food_id"])
        if population is None:
            continue
        prior = first["grams"]
        nonvisual = np.r_[np.log(prior / population), menu]
        designs["menu"].append(nonvisual)
        designs["menu_and_photo"].append(np.r_[nonvisual, photo])
        metadata.append({
            "photo": query["id"], "person": query["person"], "meal": query["meal"], "food_id": query["food_id"],
            "actual_g": query["grams"], "same_dish": population, "history": prior,
            "earlier_photo": first["id"], "earlier_meal": first["meal"], "same_named_menu": bool(not menu.any()),
        })
    return {name: np.asarray(features) for name, features in designs.items()}, metadata


def participant_weights(metadata):
    counts = Counter(row["person"] for row in metadata)
    weights = np.asarray([1 / counts[row["person"]] for row in metadata])
    return weights / weights.sum()


def train_predict(train, fit_rows, evaluation, evaluation_rows, penalty):
    weights = participant_weights(fit_rows)
    response = np.log([r["actual_g"] / r["history"] for r in fit_rows])
    center = weights @ train
    scale = np.sqrt(weights @ (train - center) ** 2)
    stable = scale >= 1e-4
    x = (train[:, stable] - center[stable]) / scale[stable]
    X = x * np.sqrt(weights[:, None])
    y_mean = weights @ response
    covariance = X.T @ X + penalty * np.eye(X.shape[1])
    coefficients = np.linalg.solve(covariance, x.T @ (weights * (response - y_mean)))
    adjusted = (evaluation[:, stable] - center[stable]) / scale[stable] @ coefficients + y_mean
    return np.exp(np.clip(adjusted, -np.log(2), np.log(2))) * np.asarray([r["history"] for r in evaluation_rows])


def training_populations(rows):
    participants = {r["person"] for r in rows}
    return {p: dish_medians([r for r in rows if r["person"] != p]) for p in participants}


def cross_validation(rows, pairs):
    participants = sorted({r["person"] for r in rows},
                          key=lambda person: sha256(f"20261125/{person}".encode()).digest())
    indexed = {person: i % 5 for i, person in enumerate(participants)}
    cv = {method: {penalty: [] for penalty in PENALTIES} for method in MODELS}
    for fold in range(5):
        eligible = [r for r in rows if indexed[r["person"]] != fold]
        fit_pairs = [pair for pair in pairs if indexed[pair[1]["person"]] != fold]
        eval_pairs = [pair for pair in pairs if indexed[pair[1]["person"]] == fold]
        population = dish_medians(eligible)
        fit, fit_meta = design(fit_pairs, training_populations(eligible))
        targets, target_meta = design(eval_pairs, dict.fromkeys(participants[fold::5], population))
        for method in MODELS:
            for penalty in PENALTIES:
                predictions = train_predict(fit[method], fit_meta, targets[method], target_meta, penalty)
                cv[method][penalty].extend(dict(row, estimate=float(pred))
                                           for row, pred in zip(target_meta, predictions, strict=True))
    return {method: {str(penalty): summarize(records, ("estimate",)) for penalty, records in candidates.items()}
            for method, candidates in cv.items()}


def grouped_means(values, groups):
    return np.asarray([values[groups == group].mean() for group in np.unique(groups)])


def summarize(rows, methods):
    people = np.asarray([r["person"] for r in rows])
    meals = np.asarray([r["meal"] for r in rows])
    out = {"dishes": len(rows), "meals": len(set(meals)), "people": len(set(people)), "metrics": {}}
    if not rows:
        return out
    actual = np.asarray([r["actual_g"] for r in rows])
    for method in methods:
        signed = np.asarray([r[method] for r in rows]) - actual
        error = np.abs(signed)
        out["metrics"][method] = {
            "mae_g": float(error.mean()),
            "meal_mae_g": float(grouped_means(error, meals).mean()),
            "participant_mae_g": float(grouped_means(error, people).mean()),
            "p90_abs_error_g": float(np.quantile(error, .9)),
            "bias_g": float(signed.mean()),
        }
    return out


def bootstrap_gain(rows):
    people = np.asarray([r["person"] for r in rows])
    differences = np.asarray([abs(r["menu"] - r["actual_g"]) - abs(r["menu_and_photo"] - r["actual_g"]) for r in rows])
    grouped = grouped_means(differences, people)
    gains = np.random.default_rng(20261125).choice(grouped, size=(4000, len(grouped)), replace=True).mean(axis=1)
    return {"direction": "positive values favor photo features", "participant_equal_gain_g": float(grouped.mean()),
            "bootstrap_95_g": np.quantile(gains, [.025, .975]).tolist()}


def evaluate(cohorts, frozen, output):
    inputs = load_inputs(cohorts, frozen)
    train, dev = cohorts["train"], cohorts["development"]
    train_pairs, train_counts = pair_queries(train, inputs)
    dev_pairs, dev_counts = pair_queries(dev, inputs)
    cv = cross_validation(train, train_pairs)
    selected = {method: min(candidates, key=lambda p: candidates[p]["metrics"]["estimate"]["participant_mae_g"])
                for method, candidates in cv.items()}
    fit, fit_rows = design(train_pairs, training_populations(train))
    global_medians = dish_medians(train)
    testing, dev_rows = design(dev_pairs, dict.fromkeys({r["person"] for r in dev}, global_medians))
    blend = read(HISTORY / "fit.json")["broader"]["k_fits"]["1"]["alpha"]
    for row in dev_rows:
        row["historical_blend"] = blend * row["history"] + (1 - blend) * row["same_dish"]
    for method in MODELS:
        predictions = train_predict(fit[method], fit_rows, testing[method], dev_rows, float(selected[method]))
        for row, prediction in zip(dev_rows, predictions, strict=True):
            row[method] = float(prediction)
    methods = BASELINES + MODELS
    summary = summarize(dev_rows, methods)
    bootstrap = bootstrap_gain(dev_rows)
    performance = summary["metrics"]
    model = performance["menu_and_photo"]
    pass_gate = summary["meals"] >= 30 and summary["people"] >= 8 and bootstrap["bootstrap_95_g"][0] > 0
    pass_gate &= all(model[k] <= .95 * performance[baseline][k]
                     for baseline in BASELINES + ("menu",) for k in ("mae_g", "participant_mae_g"))
    result = {
        "protocol_sha256": digest(output / "protocol.json"),
        "train_coverage": dict(train_counts, insufficient_independent_dish_reference=len(train_pairs) - len(fit_rows),
                               fitted_pairs=len(fit_rows)),
        "development_coverage": dict(dev_counts, insufficient_independent_dish_reference=len(dev_pairs) - len(dev_rows),
                                     scored_pairs=len(dev_rows)),
        "cross_role_image_matches": inputs[-1],
        "historical_blend_alpha": blend,
        "training_group_cross_validation": cv, "selected_penalties": selected,
        "development": summary,
        "development_identical_named_menu": summarize([r for r in dev_rows if r["same_named_menu"]], methods),
        "development_changed_named_menu": summarize([r for r in dev_rows if not r["same_named_menu"]], methods),
        "development_by_food": {food: summarize([r for r in dev_rows if r["food_id"] == food], methods)
                                for food in sorted({r["food_id"] for r in dev_rows})},
        "gain_over_menu": bootstrap, "development_gate_passed": bool(pass_gate),
        "calibration_opened": False, "held_out_opened": False, "deployed": False,
    }
    write_new(output / "development_predictions.jsonl", dev_rows, lines=True)
    result["development_predictions_sha256"] = digest(output / "development_predictions.jsonl")
    write_new(output / "result.json", result)
    print(json.dumps({"development": summary, "gain_over_menu": bootstrap, "gate": bool(pass_gate)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cohorts = load_cohorts()
    current = protocol(cohorts)
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        write_new(args.output / "protocol.json", current)
        print(f"Frozen protocol: {args.output / 'protocol.json'}")
        return
    if current != read(args.output / "protocol.json"):
        raise ValueError("Frozen protocol or its source inputs changed")
    if (args.output / "result.json").exists() or (args.output / "development_predictions.jsonl").exists():
        raise ValueError("Choose a new run directory instead of replacing saved results")
    evaluate(cohorts, current, args.output)


if __name__ == "__main__":
    main()
