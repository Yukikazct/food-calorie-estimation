"""Train single-photo rice mass with an explicit same-serving viewpoint penalty."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from study_dfood_rgb_rice_localization import COMPONENTS, HISTORY, PLATES, ROOT, digest, read, save, stable, summary
from study_personal_weighed_history import MEALS, PARTICIPANTS, PHOTOS, SPLITS, allowed_photos


OUT = ROOT / "runs/dfood_view_consistency_mass_v1"
ROLES = ("train", "development")
MIN_ASPECT_DELTA = .12
ALPHAS = (.1, 1., 10.)
PAIRED_PENALTIES = (.1, 1., 10.)


def cohort():
    receipt = read(HISTORY / "cohort_receipt.json")
    for path in (COMPONENTS, MEALS, PARTICIPANTS, SPLITS):
        if digest(path) != receipt["source_metadata_hashes"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Pinned source changed: {path.name}")
    if digest(PHOTOS) != receipt["photo_file_sha256_from_source_audit"]:
        raise ValueError("Source photo-label inventory changed")
    meals = read(MEALS)
    role_ids = {key: role for role, items in read(SPLITS).items() for key in items}
    role_people = {person: role for role, people in read(PARTICIPANTS)["participants"].items() for person in people}
    safe = {}
    for component, ids in read(COMPONENTS).items():
        roles = {role_people.get((meals.get(key) or "").split("-")[0]) for key in ids}
        if len(roles) == 1 and next(iter(roles)) in ROLES:
            safe.update({key: component for key in ids})
    cohort = {}
    for role in ROLES:
        path = HISTORY / f"cohort_{role}.jsonl"
        if digest(path) != receipt["role_artifact_hashes"][path.name]:
            raise ValueError(f"Source role changed: {role}")
        by_meal = defaultdict(list)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["food_id"] in (0, 15):
                by_meal[row["meal"]].append(row)
        cohort[role] = [values[0] for values in by_meal.values() if len(values) == 1]
    wanted_meals = {r["meal"] for candidates in cohort.values() for r in candidates}
    candidates = {key for key, meal in meals.items() if meal in wanted_meals and key in safe
                  and role_ids.get(key) == role_people[meal.split("-")[0]] and (PLATES / f"{key}.npz").is_file()}
    signatures = defaultdict(list)
    for row in allowed_photos(candidates):
        key = row["id"]
        value = tuple(sorted((p["food_id"], p["grams"]) for p in row["portions"]))
        if len(value) != len(dict(value)) or not math.isclose(sum(w for _, w in value), row["grams"], abs_tol=.001):
            raise ValueError(f"Source signed menu is incomplete: {key}")
        signatures[meals[key]].append((key, value))
    features = {}
    for key in sorted(candidates):
        with np.load(PLATES / f"{key}.npz", allow_pickle=False) as f:
            if "dino" not in f:
                continue
            vector = f["dino"].astype(np.float64)[0]
            left, top, right, bottom = f["plate"]
            width, height = f["size"]
            x, y = (right - left), (bottom - top)
            aspect = math.log(x * width / (y * height))
            values = np.r_[vector / np.linalg.norm(vector), aspect, math.log(x * y)]
            if not np.isfinite(values).all():
                raise ValueError("Unexpected plate embedding")
            features[key] = {"vector": values, "aspect": aspect, "sha": str(f["source_sha"]),
                             "hash": int(str(f["dhash"]), 16), "component": safe[key]}
    pair_rows = {}
    counts = {}
    for role, selected in cohort.items():
        owned = {r["component"]: r["meal"] for r in selected}
        primary = [r for r in selected if r["id"] in features]
        counts[role] = {"source_meals": len(selected), "with_primary_feature": len(primary)}
        pair_rows[role] = []
        for row in sorted(primary, key=lambda r: stable("same-plate/" + r["id"])):
            base = features[row["id"]]
            by_photo = dict(signatures[row["meal"]])
            signature = by_photo[row["id"]]
            if dict(signature)[row["food_id"]] != row["grams"]:
                raise ValueError("Weighed target disagrees with canonical meal")
            matches = []
            for key, other_signature in signatures[row["meal"]]:
                alt = features.get(key)
                if alt is None or signature != other_signature or base["sha"] == alt["sha"]:
                    continue
                if (alt["hash"] ^ base["hash"]).bit_count() <= 5 or abs(base["aspect"] - alt["aspect"]) < MIN_ASPECT_DELTA:
                    continue
                owner = owned.get(alt["component"])
                if owner is None or owner == row["meal"]:
                    matches.append(key)
            match = min(matches, key=lambda key: stable(row["id"] + "/" + key), default=None)
            if match is not None:
                owned[features[match]["component"]] = row["meal"]
            pair_rows[role].append({**row, "alternate": match, "grams_signature": list(signature)})
        counts[role]["paired_meals"] = sum(r["alternate"] is not None for r in pair_rows[role])
        counts[role]["paired_people"] = len({r["person"] for r in pair_rows[role] if r["alternate"] is not None})
    used = [{identifier for row in pair_rows[role] for identifier in (row["id"], row["alternate"])
             if identifier is not None} for role in ROLES]
    if ({r["person"] for r in pair_rows["train"]} & {r["person"] for r in pair_rows["development"]}
        or {features[key]["component"] for key in used[0]} & {features[key]["component"] for key in used[1]}
        or any(features[a]["sha"] == features[b]["sha"] or (features[a]["hash"] ^ features[b]["hash"]).bit_count() <= 5
               for a in used[0] for b in used[1])):
        raise ValueError("Participant, component or near-duplicate source crosses roles")
    return pair_rows, features, counts


def protocol(rows):
    paths = [Path(__file__), Path(__file__).with_name("study_personal_weighed_history.py"), COMPONENTS, MEALS,
             PARTICIPANTS, PHOTOS, SPLITS, PLATES.parent / "feature_protocol.json", HISTORY / "cohort_receipt.json"]
    ids = sorted({key for part in rows.values() for r in part for key in (r["id"], r["alternate"]) if key})
    return {
        "question": "Does a same-portion photo-pair penalty reduce viewpoint sensitivity without reducing the ability to predict real mass changes?",
        "source": "Pre-audited DFood-TJ rice and mixed-grain rice train and development participants only. Select the earlier canonical representative per participant and meal; secondary photo must be identical in physical meal and complete dish/gram vector. Retain one alternative by stable hash, only if different image/hash and abs(log plate aspect ratio A - B) >=0.12. Aspect changes proxy viewing geometry without angle metadata. Reserve foreground components by physical meal and verify participants, components, hashes and near hashes do not cross train/development.",
        "feature": "Use existing frozen DINOv2-S CLS, detected plate log aspect and image-relative log area; no known total grams or past measured portion is provided in inference. Confirmed rice type supplies an anchor median and training-only feature center. Train one single-image ridge model per condition with the same main-photo rows and standardization.",
        "control": "Use regular ridge against log gram residual from train same-dish median. Experimental training adds group-balanced squared same-meal prediction difference using main vs alternate feature deltas. Alternate photo is never used as a second supervised sample; development main prediction needs only one photo.",
        "selection": "Five fixed participant splits within train. Select shared ridge alpha from baseline equal-participant main-photo MAE; choose positive paired penalty on the same train-only score. No development metrics select models or candidates.",
        "ridge_strengths": list(ALPHAS), "paired_strengths": list(PAIRED_PENALTIES),
        "relative_aspect_change_min": MIN_ASPECT_DELTA,
        "change_pairs": "In development use earlier source-order real same-person same-rice meal against each later meal. Report nonzero changes and >=20g absolute changes. Each side is independently inferred from one photograph; differences are computed only for evaluation. Different meals can change presentation, which this archive cannot fully separate from mass change.",
        "scope": "Previously analyzed development role. No calibration or final/test targets are read, no deployment.",
        "input_hashes": {p.resolve().relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "feature_hashes": {identifier: digest(PLATES / (identifier + ".npz")) for identifier in ids},
        "frozen_pair_ids": {role: [[r["id"], r["alternate"]] for r in part] for role, part in rows.items()},
    }


def weighted(rows):
    counts = Counter(r["person"] for r in rows)
    values = np.asarray([1 / counts[r["person"]] for r in rows])
    return values / values.sum()


def inputs(train, features):
    typical = {}
    center = {}
    for food in (0, 15):
        rows = [r for r in train if r["food_id"] == food]
        typical[food] = median(r["grams"] for r in rows)
        center[food] = np.median([features[r["id"]]["vector"] for r in rows], axis=0)
    x = np.asarray([features[r["id"]]["vector"] - center[r["food_id"]] for r in train])
    w = weighted(train)
    scale = np.maximum(np.sqrt(w @ x**2), 0.01)
    x /= scale
    y = np.log([r["grams"] / typical[r["food_id"]] for r in train])
    paired = [r for r in train if r["alternate"] is not None]
    z = np.asarray([(features[r["id"]]["vector"] - features[r["alternate"]]["vector"]) / scale for r in paired])
    covariance = x.T @ (w[:, None] * x)
    shrink = z.T @ (weighted(paired)[:, None] * z)
    return typical, center, scale, covariance, shrink, x.T @ (w * y)


def model(parts, alpha, regularization):
    _, _, _, covariance, shrink, signal = parts
    return np.linalg.solve(covariance + alpha * np.eye(len(signal)) + regularization * shrink, signal)


def forecast(row, key, parts, beta, features):
    typical, center, scale = parts[:3]
    food = row["food_id"]
    x = (features[key]["vector"] - center[food]) / scale
    return float(typical[food] * np.exp(np.clip(x @ beta, -math.log(3), math.log(3))))


def cross_validation(train, features):
    people = sorted({r["person"] for r in train}, key=lambda key: stable("view-cv/" + key))
    cells = {(alpha, paired): [] for alpha in ALPHAS for paired in (0., *PAIRED_PENALTIES)}
    for fold in range(5):
        held = set(people[fold::5])
        fit = [r for r in train if r["person"] not in held]
        val = [r for r in train if r["person"] in held]
        parts = inputs(fit, features)
        for (alpha, paired), out in cells.items():
            beta = model(parts, alpha, paired)
            out.extend({"group": r["person"], "meal": r["meal"], "grams": r["grams"],
                        "prediction": forecast(r, r["id"], parts, beta, features)} for r in val)
    scores = {key: summary(value, "prediction") for key, value in cells.items()}
    alpha = min(ALPHAS, key=lambda a: scores[a, 0.]["participant_mae_g"])
    strength = min(PAIRED_PENALTIES, key=lambda p: scores[alpha, p]["participant_mae_g"])
    return alpha, strength, {str(key): value for key, value in scores.items()}


def changes(rows, methods):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["group"], row["food_id"]].append(row)
    cases = []
    for track in tracks.values():
        reference, *others = sorted(track, key=lambda r: r["ordinal"])
        for row in others:
            change = row["grams"] - reference["grams"]
            if not change:
                continue
            cases.append({"meal": row["meal"], "group": row["group"], "grams": change, "photo": row["photo"],
                          "earlier_photo": reference["photo"], **{a: row[a] - reference[a] for a in methods}})
    return cases


def evaluate(rows, features, counts, destination):
    train, dev = (rows[role] for role in ROLES)
    alpha, strength, cv = cross_validation(train, features)
    parts = inputs(train, features)
    regressors = {"ridge": model(parts, alpha, 0), "view_penalty": model(parts, alpha, strength)}
    methods = ("dish_median", *regressors)
    forecasts, zero = [], []
    for row in dev:
        base = {"photo": row["id"], "group": row["person"], "meal": row["meal"],
                "food_id": row["food_id"], "grams": row["grams"], "ordinal": row["ordinal"]}
        predicted = {arm: forecast(row, row["id"], parts, beta, features) for arm, beta in regressors.items()}
        forecasts.append({**base, **predicted, "dish_median": parts[0][row["food_id"]]})
        if photo := row["alternate"]:
            deltas = {arm: forecast(row, photo, parts, beta, features) - predicted[arm] for arm, beta in regressors.items()}
            zero.append({**base, **deltas, "grams": 0., "dish_median": 0., "alternate": photo,
                         "grams_signature": row["grams_signature"]})
    change = changes(forecasts, methods)
    meaningful = [r for r in change if abs(r["grams"]) >= 20]
    def metrics(cases):
        return {a: summary(cases, a) for a in methods}
    result = {
        "coverage": counts, "ridge_alpha": alpha, "view_strength": strength, "train_cv": cv,
        "single_photo": metrics(forecasts), "same_exact_meal_zero_change": metrics(zero),
        "nonzero_weight_change": metrics(change), "nonzero_weight_change_ge20g": metrics(meaningful),
        "direction_accuracy_ge20g": {a: mean((r[a] > 0) == (r["grams"] > 0) if r[a] != 0 else 0. for r in meaningful)
                                      for a in methods},
        "protocol_sha256": digest(destination / "protocol.json"),
        "holdout_opened": False, "deployed": False,
    }
    save(destination / "predictions.json", {"single_photo": forecasts, "zero_change": zero, "changed": change})
    result["predictions_sha256"] = digest(destination / "predictions.json")
    save(destination / "result.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "train_cv"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    rows, features, counts = cohort()
    current = protocol(rows)
    if args.stage == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "protocol.json", current)
    elif read(args.output / "protocol.json") != current:
        raise ValueError("Pair identities, feature digests or protocol changed")
    else:
        evaluate(rows, features, counts, args.output)
