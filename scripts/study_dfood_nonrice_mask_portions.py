"""Fit fair weighed-dish comparisons from frozen menu-conditioned DFood mask proposals."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from study_dfood_reference_photo_delta import (
    FEATURES, HISTORY, ROOT, digest, load_cohorts, read, write_new,
)
from study_weighed_meal_allocation import fit as fit_menu

OUT = ROOT / "runs/dfood_nonrice_mask_portions_v1"
CANDIDATES = ROOT / "runs/dfood_nonrice_auto_roi_v1/broad_candidates.jsonl"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
MENU_LOCK = ROOT / "runs/weighed_meal_allocation_v2/lock.json"
ROI_REVIEW = ROOT / "runs/dfood_nonrice_source_audit_v1/two_review_verified_nonrice.json"
FAMILIES = ("independent_area", "assigned_area", "assigned_area_shape")
AREA_FIELDS = ("log_area",)
SHAPE_FIELDS = (*AREA_FIELDS, "log_width", "log_height", "extent")
PENALTIES = (.10, .5, 2.)
CONTROLS = ("dish_median", "menu_prior")
RICE = {0, 15}
MAX_SCORE_DROP = .035
MAX_CORRECTION = math.log(1.6)


def sources(cohorts):
    phases = {}
    repeated = set()
    signatures = {}
    for role, rows in cohorts.items():
        by_photo = defaultdict(list)
        for row in rows:
            by_photo[row["id"]].append(row)
        result = {}
        for key, dishes in sorted(by_photo.items()):
            if not 3 <= len(dishes) <= 5:
                continue
            cached = FEATURES / f"{key}.npz"
            if not cached.is_file():
                continue
            with np.load(cached, allow_pickle=False) as info:
                geometry = info["plate"]
                if geometry.shape != (4,):
                    continue
                photo_hash = str(info["source_sha"])
                sign = int(str(info["dhash"]), 16)
            if digest(PHOTOS / f"{key}.png") != photo_hash:
                raise ValueError("A weighed source RGB photo changed")
            first = dishes[0]
            result[key] = {"photo": key, "role": role, "person": first["person"], "meal": first["meal"],
                           "photo_sha256": photo_hash, "cache_sha256": digest(cached),
                           "food_ids": sorted(r["food_id"] for r in dishes)}
            signatures[key] = role, photo_hash, sign
        phases[role] = result
    train, dev = phases["train"], phases["development"]
    for key in train:
        _, a, near_a = signatures[key]
        for other in dev:
            _, b, near_b = signatures[other]
            if a == b or (near_a ^ near_b).bit_count() <= 5:
                repeated.update((key, other))
    return phases, repeated


def plan(cohorts):
    phases, repeats = sources(cohorts)
    dependencies = [
        Path(__file__), Path(__file__).with_name("study_dfood_reference_photo_delta.py"),
        Path(__file__).with_name("study_weighed_meal_allocation.py"),
        HISTORY / "cohort_receipt.json", HISTORY / "cohort_train.jsonl", HISTORY / "cohort_development.jsonl",
        MENU_LOCK, ROI_REVIEW,
    ]
    return {
        "question": "In multi-dish DFood-TJ meals, do class-matched automatic mask areas "
                    "improve measured non-rice portions compared with same-dish and menu-only priors?",
        "scope": "Pre-audited participant-separated DFood train and reused development photographs. "
                 "At least three named dishes per tray. Source menu identities are supplied as inputs; "
                 "this is not a recognition-accuracy claim. No grams, true mask, scale, physical plate "
                 "dimension or history supplied at inference. No calibration or held-out labels decoded.",
        "proposal": "Freeze FastSAM and ChineseCLIP automated masks/scores without grams or "
                    "defining a true target position. Independent top matching is the baseline assignment. "
                    "One-to-one assignment maximizes scores relative to each independently selected "
                    "best score. Accept an alternate within .035 of the best automatic score, "
                    "keep optional dummy unmatched slots, and never reuse a proposal ID.",
        "calibration": "Compare trained same-dish median and protected menu-only prior with each "
                       "geometric adjustment of the menu prior. Fit log residuals using a positive "
                       "area coefficient; with shape, optionally add projected normalized extents "
                       "and foreground extent. Fit shared feature slopes from true scale weights "
                       "known only during training. Center by dish and balance participants. "
                       "Missing/unsupported geometry falls back to the same menu prior.",
        "weight_support": "Median/menu prior where at least eight training portions and three "
                          "participants can be estimated under the original protected menu recipe. "
                          "Fit visual features where at least three train regions and two "
                          "participants of the target dish support their center.",
        "selection": "Five fixed participant groups in train only. Choose penalty for each arm "
                     "and final candidate by participant-macro MAE then item MAE. Refit only train "
                     "items. Report coverage and errors on all supported names, selected visual "
                     "support, and separately per-food. Perform a post-freeze diagnostic of IoU "
                     "where a dual-reviewed mask is available. Never use these masks in prediction or fit.",
        "gate": "Require at least 40 development meals, 8 people, 65% visual coverage and "
                "at least 5% lower both ordinary and participant MAE compared to both controls, "
                "with upper paired participant interval below zero versus both. Development result "
                "does not authorize deployment or final test access.",
        "roi_matching_max_score_drop": MAX_SCORE_DROP,
        "penalties": list(PENALTIES), "max_ratio": 1.6,
        "blocked_cross_role_example_ids": sorted(repeats),
        "admitted_photos": phases,
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in dependencies},
    }


def candidate_rows(path, setup):
    expected = {key: row for photos in setup["admitted_photos"].values() for key, row in photos.items()}
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["photo"]
        if key in output or key not in expected:
            raise ValueError("Unexpected or repeated proposal photo")
        source = expected[key]
        if (row["role"], row["group"], row["meal"], row["image_sha256"]) != (
                source["role"], source["person"], source["meal"], source["photo_sha256"]):
            raise ValueError("The region did not come from the expected participant photograph")
        plate = row["plate_bbox_xyxy"]
        if plate is not None and not (len(plate) == 4 and plate[0] < plate[2] and plate[1] < plate[3]):
            raise ValueError("Invalid detected plate bbox")
        known = {str(key) for key in source["food_ids"]}
        if (not set(row["best_by_food"]).issubset(known)
                or any(not set(candidate["scores"]).issubset(known) for candidate in row["candidates"])):
            raise ValueError("A proposal has an unapproved additional dish prompt")
        output[key] = row
    if set(output) != set(expected):
        raise ValueError(f"Incomplete proposal cohort: {len(output)}/{len(expected)}")
    return output


def one_to_one(choices, proposals):
    names = sorted(key for key, p in choices.items() if p in proposals)
    if not names:
        return {}, {}
    ids = list(proposals)
    score = np.full((len(names), len(ids) + len(names)), -1., dtype=float)
    for i, name in enumerate(names):
        best = proposals[choices[name]]["scores"][name]
        for j, prop in enumerate(ids):
            raw = proposals[prop]["scores"].get(name)
            if raw is None:
                continue
            gap = best - raw
            if gap <= MAX_SCORE_DROP:
                score[i, j] = 1. - max(0., gap)
        score[i, len(ids) + i] = 0.
    matches = {}
    for i, j in zip(*linear_sum_assignment(score, maximize=True), strict=True):
        if j < len(ids) and score[i, j] > 0:
            matches[names[i]] = ids[j]
    return {name: choices[name] for name in names}, matches


def shape(candidate, plate):
    if candidate is None or plate is None:
        return None
    left, top, right, bottom = candidate["bbox_xyxy"]
    lp, tp, rp, bp = plate
    width = (right - left) / (rp - lp)
    height = (bottom - top) / (bp - tp)
    rel_area = candidate["area_frac"]
    extent = candidate["area_px"] / ((right - left) * (bottom - top))
    vector = np.asarray([rel_area, width, height, extent], dtype=float)
    if not (np.isfinite(vector).all() and (vector > 0.).all() and rel_area <= 1. and extent <= 1.15):
        raise ValueError("Candidate foreground geometry does not match its containing plate")
    return np.log(vector).tolist()


def features(receipts, setup):
    lookup = {}
    for photo, row in receipts.items():
        if photo in setup["blocked_cross_role_example_ids"]:
            continue
        proposals = {prop["candidate_id"]: prop for prop in row["candidates"]}
        if len(proposals) != len(row["candidates"]):
            raise ValueError("Repeated proposal inside one photo")
        independent, assigned = one_to_one(row["best_by_food"], proposals)
        lookup[photo] = {
            "independent": {name: shape(proposals[key], row["plate_bbox_xyxy"]) for name, key in independent.items()},
            "assigned": {name: shape(proposals[key], row["plate_bbox_xyxy"]) for name, key in assigned.items()},
            "independent_ids": independent, "assigned_ids": assigned,
        }
    return lookup


def grouped_meals(rows):
    meals = {}
    for row in rows:
        item = meals.setdefault(row["id"], {"id": row["id"], "meal": row["meal"],
                                           "person": row["person"], "grams": {}})
        item["grams"][f"dfood_{row['food_id']:03d}"] = row["grams"]
    return list(meals.values())


def tabulate(records, candidates, menu):
    table = []
    for meal in records:
        photo = meal["id"]
        if photo not in candidates:
            continue
        for food, actual in meal["grams"].items():
            code = str(int(food.rsplit("_", 1)[-1]))
            if int(code) in RICE or food not in menu["foods"]:
                continue
            control = menu["foods"][food]
            offset = control["intercept"] + sum(control["coefficients"].get(key, 0.) for key in meal["grams"] if key != food)
            typical = control["median"]
            prior = float(np.clip(offset, .4 * typical, 2.5 * typical))
            visual = candidates[photo]
            table.append({"photo": photo, "meal": meal["meal"], "person": meal["person"], "food_id": int(code),
                          "grams": actual, "dish_median": typical, "menu_prior": prior,
                          "independent": visual["independent"].get(code),
                          "assigned": visual["assigned"].get(code),
                          "independent_id": visual["independent_ids"].get(code),
                          "assigned_id": visual["assigned_ids"].get(code)})
    return table


def view_of(arm):
    return ("independent" if arm == "independent_area" else "assigned",
            len(SHAPE_FIELDS) if arm == "assigned_area_shape" else len(AREA_FIELDS))


def train_adjustment(data, arm, penalty):
    view, width = view_of(arm)
    groups = defaultdict(list)
    for row in data:
        if row[view] is not None:
            groups[row["food_id"]].append(row)
    centers = {food: np.median([r[view][:width] for r in values], axis=0) for food, values in groups.items()
               if len(values) >= 3 and len({r["person"] for r in values}) >= 2}
    active = [row for row in data if row["food_id"] in centers and row[view] is not None]
    if not active:
        return centers, np.ones(width), np.zeros(width)
    level = np.asarray([np.asarray(row[view][:width]) - centers[row["food_id"]] for row in active])
    participants = Counter(row["person"] for row in active)
    weights = np.asarray([1 / participants[row["person"]] for row in active], dtype=float)
    weights /= weights.sum()
    scale = np.maximum(np.sqrt(weights @ (level ** 2)), .05)
    x = np.clip(level / scale, -3., 3.)
    y = np.log([row["grams"] / row["menu_prior"] for row in active])
    beta = np.zeros(width)
    for _ in range(8):
        error = np.abs(y - x @ beta)
        w = weights * np.minimum(1., .25 / np.maximum(1e-7, error))
        matrix = x.T @ (w[:, None] * x) + penalty * np.eye(width)
        score = x.T @ (w * y)
        beta = np.linalg.solve(matrix, score)
        if beta[0] < 0.:
            beta[0] = 0.
            if width > 1:
                beta[1:] = np.linalg.solve(matrix[1:, 1:], score[1:])
    return centers, scale, beta


def predict(rows, models):
    result = []
    for row in rows:
        prepared = dict(row, covered={})
        for arm, (centers, scale, beta) in models.items():
            view, width = view_of(arm)
            food = row["food_id"]
            use = row[view] is not None and food in centers
            prepared["covered"][arm] = use
            error = 0. if not use else float(np.clip(
                (np.asarray(row[view][:width]) - centers[food]) / scale, -3., 3.
            ) @ beta)
            prepared[arm] = row["menu_prior"] * math.exp(float(np.clip(error, -MAX_CORRECTION, MAX_CORRECTION)))
        result.append(prepared)
    return result


def metric(rows, arm):
    by_person = defaultdict(list)
    for row in rows:
        by_person[row["person"]].append(abs(row[arm] - row["grams"]))
    errors = [e for values in by_person.values() for e in values]
    return {"portions": len(errors), "people": len(by_person), "meals": len({row["meal"] for row in rows}),
            "mae": float(np.mean(errors)), "person_mae": float(np.mean([np.mean(v) for v in by_person.values()])),
            "p90": float(np.quantile(errors, .9))}


def paired_interval(rows, candidate, control):
    groups = defaultdict(list)
    for row in rows:
        groups[row["person"]].append(abs(row[candidate] - row["grams"]) - abs(row[control] - row["grams"]))
    sizes = np.array([len(groups[key]) for key in sorted(groups)])
    sums = np.array([sum(groups[key]) for key in sorted(groups)])
    picked = np.random.default_rng(20261125).integers(0, len(groups), (5000, len(groups)))
    return np.quantile(sums[picked].sum(axis=1) / sizes[picked].sum(axis=1), [.025, .975]).tolist()


def develop(data, setup, proposals, output):
    area = features(candidate_rows(proposals, setup), setup)
    know = read(MENU_LOCK)["selected"]
    train, dev = (grouped_meals(data[role]) for role in ("train", "development"))
    people = sorted({row["person"] for row in train})
    cv = {arm: {p: [] for p in PENALTIES} for arm in FAMILIES}
    for fold in range(5):
        held = set(people[fold::5])
        fitting = [row for row in train if row["person"] not in held]
        testing = [row for row in train if row["person"] in held]
        baseline = fit_menu(fitting, know)
        fit_data, check = (tabulate(rows, area, baseline) for rows in (fitting, testing))
        for p in PENALTIES:
            fits = {arm: train_adjustment(fit_data, arm, p) for arm in FAMILIES}
            prediction = predict(check, fits)
            for arm in FAMILIES:
                cv[arm][p].extend(prediction)
    stats = {arm: {p: metric(v, arm) for p, v in paths.items()} for arm, paths in cv.items()}
    def ordering(arm, p):
        return (stats[arm][p]["person_mae"], stats[arm][p]["mae"], p)
    choose = {arm: min(PENALTIES, key=lambda p: ordering(arm, p)) for arm in FAMILIES}
    primary = min(FAMILIES, key=lambda arm: (ordering(arm, choose[arm]), arm))
    menu = fit_menu(train, know)
    fit_data, check = (tabulate(phase, area, menu) for phase in (train, dev))
    models = {arm: train_adjustment(fit_data, arm, choose[arm]) for arm in FAMILIES}
    targets = predict(check, models)
    visual = [row for row in targets if row["covered"][primary]]
    indicators = {arm: metric(targets, arm) for arm in (*CONTROLS, *FAMILIES)}
    deltas = {arm: paired_interval(targets, primary, arm) for arm in CONTROLS}
    result = {
        "chosen": primary, "penalty": choose, "training_cv": stats, "training_supported": len(fit_data),
        "automatic_photo_count": len(area), "supported_dev_portions": len(targets),
        "covered_dev_portions": len(visual), "metrics": indicators,
        "covered_metrics": {arm: metric(visual, arm) for arm in (*CONTROLS, *FAMILIES)} if visual else {},
        "per_food": {key: {arm: metric([r for r in targets if r["food_id"] == key], arm)
                          for arm in (*CONTROLS, *FAMILIES)} for key in sorted({r["food_id"] for r in targets})},
        "paired_delta_95": deltas,
        "passed": len(visual) >= .65 * len(targets) and len({r["person"] for r in visual}) >= 8
        and len({r["meal"] for r in visual}) >= 40
        and all(deltas[arm][1] < 0. and all(indicators[primary][k] <= .95 * indicators[arm][k]
                for k in ("mae", "person_mae")) for arm in CONTROLS),
        "final_scored": False, "deployed": False,
        "candidate_receipt_sha256": digest(proposals), "protocol_sha256": digest(output / "protocol.json"),
    }
    write_new(output / "predictions.json", targets)
    write_new(output / "result.json", result | {"predictions_sha256": digest(output / "predictions.json")})
    print(primary, "scope/covered", len(targets), len(visual), "gate", result["passed"])
    print({arm: [round(values["mae"], 2), round(values["person_mae"], 2)] for arm, values in indicators.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "develop"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--proposals", type=Path, default=CANDIDATES)
    args = parser.parse_args()
    cohorts = load_cohorts()
    spec = plan(cohorts)
    if args.phase == "freeze":
        args.output.mkdir(parents=True, exist_ok=False)
        write_new(args.output / "protocol.json", spec)
    else:
        if spec != read(args.output / "protocol.json") or (args.output / "result.json").exists():
            raise ValueError("The named portion benchmark changed or was already evaluated")
        develop(cohorts, spec, args.proposals, args.output)
