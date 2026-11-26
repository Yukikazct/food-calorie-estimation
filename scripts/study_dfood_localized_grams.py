"""Test whether text-conditioned spatial patches improve weighed DFood-TJ portions."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from refit_dfood_meal_allocation import clean_rows, contract
from study_weighed_meal_allocation import ROOT, digest_file, fit
from foodcal.meal_allocation import MAX_RATIO, MIN_RATIO, conditional_masses, rounded_ticks


CACHE = ROOT / "runs/chinese_portion_study_v1"
TEXT = CACHE / "menu/text.npy"
MENU = ROOT / "data/processed/chinese_portions_v2/menu.json"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
AUDIT = ROOT / "runs/dfood_plate_fragment_audit_v1/component_audit.json"
PENALTIES = (1., 10., 100.)
MODES = ("global", "localized")
GRID = np.asarray([(x, y) for y in (-.75, -.25, .25, .75) for x in (-.75, -.25, .25, .75)])
VISIBLE = np.sum(GRID ** 2, axis=1) <= 1.


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def normalize(embeddings):
    return embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)


def centers(foods, model):
    result = []
    for food in foods:
        spec = model["foods"][food]
        middle = spec["intercept"] + sum(spec["coefficients"].get(other, 0.) for other in foods if food != other)
        result.append(np.clip(middle, .4 * spec["median"], 2.5 * spec["median"]))
    return np.asarray(result)


def visual_rows(rows):
    text = normalize(np.load(TEXT, allow_pickle=False).astype(np.float64))
    named = json.loads(MENU.read_text(encoding="utf-8"))
    code_to_index = {f"dfood_{row['id']:03d}": i for i, row in enumerate(named)}
    if len(code_to_index) != len(text) or text.shape[1] != 512:
        raise ValueError("Prompt index differs from frozen text embeddings")
    outcomes, content_hashes, pictures = {}, set(), {}
    for row in rows:
        photo_id, names = row["id"], sorted(row["grams"])
        if len(names) != 4:
            continue
        path = CACHE / "features" / f"{photo_id}.npz"
        original = PHOTOS / f"{photo_id}.png"
        if not path.is_file() or not original.is_file():
            continue
        raw_sha = digest_file(original)
        with np.load(path, allow_pickle=False) as features:
            if str(features["source_sha"]) != raw_sha:
                raise ValueError(f"Cached embedding is for different pixels: {photo_id}")
            data, box = features["clip"].astype(np.float64), features["plate"].astype(np.float64)
        if data.shape != (17, 512) or box.shape != (4,):
            continue
        if not np.isfinite(data).all() or not np.isfinite(box).all():
            raise ValueError(f"Broken plate features: {photo_id}")
        if raw_sha in content_hashes:
            raise ValueError("An exact photo appears more than once within a role")
        content_hashes.add(raw_sha)
        pictures[photo_id] = {"original_sha256":raw_sha, "features_sha256":digest_file(path)}
        similarities = normalize(data) @ text[[code_to_index[name] for name in names]].T
        whole, location = similarities[0], similarities[1:][VISIBLE]
        comparative = location - np.mean(location, axis=1, keepdims=True)
        assignment = np.exp(25. * comparative)
        assignment /= assignment.sum(axis=1, keepdims=True)
        norm = assignment / assignment.sum(axis=0, keepdims=True)
        xy = GRID[VISIBLE]
        displacement = (norm.T @ xy) ** 2
        spread = norm.T @ np.sum(xy ** 2, axis=1) - displacement.sum(axis=1)
        width, height = box[2:] - box[:2]
        if min(width, height) <= 0:
            raise ValueError(f"Flat plate box: {photo_id}")
        for index, food in enumerate(names):
            rest = np.delete(location, index, axis=1).max(axis=1)
            global_features = [whole[index], whole[index] - np.delete(whole, index).mean(),
                               np.log(width * height), abs(np.log(width / height))]
            patch_features = [comparative[:, index].max(), comparative[:, index].std(),
                              assignment[:, index].mean(), assignment[:, index].max(),
                              float(np.mean(location[:, index] > rest)), spread[index],
                              float(norm[:, index] @ location[:, index]),
                              float(-np.sum(norm[:, index] * np.log(norm[:, index])))]
            outcomes[photo_id, food] = np.asarray(global_features + patch_features)
    return outcomes, content_hashes, pictures


def table(rows, features, prior):
    output = []
    for row in rows:
        foods = sorted(row["grams"])
        if len(foods) != 4 or any(food not in prior["foods"] or (row["id"], food) not in features for food in foods):
            continue
        for food, center in zip(foods, centers(foods, prior), strict=True):
            output.append({"photo":row["id"], "meal":row["meal"], "person":row["person"], "food":food,
                           "grams":row["grams"][food], "menu":float(center), "median":prior["foods"][food]["median"],
                           "feature":features[row["id"], food]})
    return output


def train_head(rows, mode, penalty):
    width = 4 if mode == "global" else 12
    arrays = np.stack([row["feature"][:width] for row in rows])
    foods = np.array([row["food"] for row in rows])
    context = {food:arrays[foods == food].mean(axis=0) for food in sorted(set(foods))}
    centered = arrays - np.stack([context[food] for food in foods])
    scale = np.maximum(centered.std(axis=0), 1e-5)
    design = np.column_stack([np.ones(len(rows)), np.clip(centered / scale, -4., 4.)])
    target = np.log([row["grams"] / row["menu"] for row in rows])
    count = Counter(row["person"] for row in rows)
    weight = np.array([1. / count[row["person"]] for row in rows])
    weight *= len(weight) / weight.sum()
    coefficients = np.zeros(design.shape[1])
    regularization = np.diag([0.] + [penalty] * width)
    for _ in range(6):
        error = np.abs(target - design @ coefficients)
        weights = weight * np.minimum(1., .20 / np.maximum(error, 1e-8))
        weighted = design * weights[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + regularization, weighted.T @ target)
    return {"width":width, "context":context, "scale":scale, "coefficients":coefficients}


def apply_head(rows, head):
    values = {}
    for row in rows:
        food = row["food"]
        if food not in head["context"]:
            raise ValueError("Role has a food absent from the training visual table")
        features = row["feature"][:head["width"]] - head["context"][food]
        features = np.clip(features / head["scale"], -4., 4.)
        delta = float(np.r_[1., features] @ head["coefficients"])
        values[row["photo"], food] = row["menu"] * float(np.exp(np.clip(delta, -.60, .60)))
    return values


def score(rows, method, predictions=None):
    errors = defaultdict(list)
    all_errors = []
    for row in rows:
        weight = predictions[row["photo"], row["food"]] if predictions is not None else row[method]
        error = abs(weight - row["grams"])
        errors[row["person"]].append(error)
        all_errors.append(error)
    return {"mae_g":mean(all_errors), "participant_mae_g":mean(map(mean, errors.values())),
            "p90_g":float(np.quantile(all_errors, .90)), "parts":len(all_errors),
            "meals":len({row["meal"] for row in rows}), "people":len(errors)}


def select(rows, features, arm):
    participants = sorted({row["person"] for row in rows})
    trial = {mode:{penalty:[] for penalty in PENALTIES} for mode in MODES}
    for fold in range(5):
        validation = set(participants[fold::5])
        fitting = [row for row in rows if row["person"] not in validation]
        evaluation = [row for row in rows if row["person"] in validation]
        prior = fit(fitting, arm)
        train_table, validation_table = (table(roles, features, prior) for roles in (fitting, evaluation))
        supported = {row["food"] for row in train_table}
        validation_table = [row for row in validation_table if row["food"] in supported]
        for mode in MODES:
            for penalty in PENALTIES:
                head = train_head(train_table, mode, penalty)
                trial[mode][penalty].append(score(validation_table, mode, apply_head(validation_table, head)))
    chosen = {mode:min(PENALTIES, key=lambda p:mean(record["participant_mae_g"] for record in trial[mode][p]))
              for mode in MODES}
    return chosen, trial


def measured_comparison(rows, model, estimates):
    observations = defaultdict(list)
    for row in rows:
        foods = sorted(row["grams"])
        if len(foods) != 4 or any((row["id"], food) not in estimates["localized"] for food in foods):
            continue
        for known_count in range(3):
            for supplied in combinations(foods, known_count):
                unknown = [food for food in foods if food not in supplied]
                target_ticks = sum(round(row["grams"][food] * 100) for food in unknown)
                residual = target_ticks / 100
                prior = model["foods"]
                if not MIN_RATIO <= residual / sum(prior[food]["median"] for food in unknown) <= MAX_RATIO:
                    continue
                forecasts = {"weighed_menu":conditional_masses(foods, unknown, residual, prior, model["arm"])}
                for mode in MODES:
                    updated = {food:{**prior[food], "intercept":estimates[mode][row["id"], food], "coefficients":{}} for food in unknown}
                    forecasts[mode] = conditional_masses(foods, unknown, residual, updated, model["arm"])
                ticks = {mode:rounded_ticks(grams, target_ticks) for mode, grams in forecasts.items()}
                for index, food in enumerate(unknown):
                    observations[known_count].append({"photo":row["id"], "meal":row["meal"], "person":row["person"],
                        "food":food, "known":supplied, "grams":row["grams"][food],
                        **{mode:values[index] / 100 for mode, values in ticks.items()}})
    totals = {count:{key:score(observations[count], key) for key in ("weighed_menu", *MODES)}
              for count in range(3)}
    return totals, observations


def develop(output):
    source, arm = contract()
    train, _ = clean_rows("train", source)
    dev, _ = clean_rows("development", source)
    if {row["person"] for row in train} & {row["person"] for row in dev}:
        raise ValueError("Participant crosses fitting and development roles")
    train_features, train_hashes, train_pictures = visual_rows(train)
    dev_features, dev_hashes, dev_pictures = visual_rows(dev)
    if train_hashes & dev_hashes:
        raise ValueError("Exact photo reused across fitting and development")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", {
        "question":"Do name-conditioned Chinese-CLIP local tiles improve confirmed-dish weights beyond the unchanged menu prior and whole-plate feature control?",
        "scope":"Original single RGB photo; four provided verified dish identities. Primary arm uses no total or disclosed grams. Secondary arm explicitly supplies ideal net weight and zero, one or two disclosed weighed dishes.",
        "visual":"Whole-plate cosine similarity and bbox scale/aspect, or same features plus 12 spatial Chinese-CLIP patches, weighted around competing confirmed dish names; positions unverified, not segmentation.",
        "fit":"Huber regression on log gram residual over the protected menu prior, centered within the confirmed dish. Train only, five participant-disjoint train folds select ridge. Development is historical, stage limited to development.",
        "primary_gate":"At least 40 common development meals / 5 people and 5% smaller ordinary and participant-equal MAE versus every fixed control. No final-role selection.",
        "penalties":PENALTIES, "inputs":{str(path.relative_to(ROOT)):digest_file(path) for path in (TEXT,MENU,AUDIT,Path(__file__).resolve())},
        "train_photos":train_pictures, "development_photos":dev_pictures,
    })
    prior = fit(train, arm)
    fit_table = table(train, train_features, prior)
    dev_table = table(dev, dev_features, prior)
    supported = {row["food"] for row in fit_table}
    partial = {row["photo"] for row in dev_table if row["food"] not in supported}
    dev_table = [row for row in dev_table if row["photo"] not in partial]
    decision, trials = select(train, train_features, arm)
    predictions = {mode:apply_head(dev_table, train_head(fit_table, mode, decision[mode])) for mode in MODES}
    scores = {key:score(dev_table, key, predictions.get(key)) for key in ("median", "menu", *MODES)}
    fits, weighed = measured_comparison(dev, prior, predictions)
    local = scores["localized"]
    passed = local["meals"] >= 40 and local["people"] >= 5 and all(
        local[metric] <= .95 * scores[key][metric]
        for metric in ("mae_g", "participant_mae_g") for key in ("median", "menu", "global"))
    result = {"development_photo_only":scores, "development_known_net":fits, "primary_gate_passed":passed,
              "role_counts":{"training_portions":len(fit_table), "all_four_dish_development_meals":sum(len(row["grams"]) == 4 for row in dev)},
              "selected_ridge_by_training_cv":decision,"training_only_cv":trials,"final_scored":False}
    output_rows = [{**{key:value for key,value in row.items() if key != "feature"},
                    **{mode:predictions[mode][row["photo"],row["food"]] for mode in MODES}} for row in dev_table]
    write(output / "predictions.json", output_rows)
    write(output / "known_net_predictions.json", weighed)
    write(output / "development.json", result)
    print(json.dumps({key:value for key,value in result.items() if key != "training_only_cv"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    develop(parser.parse_args().output)
