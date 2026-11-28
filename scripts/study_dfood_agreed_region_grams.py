"""Check per-dish region geometry residuals while freezing the reported DFood menu."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, menu_identity, totals
from replay_dfood_photo_to_meal import read_inputs
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import CAL_FEATURE, CAL_WORK, DEV_WORK, GALLERY, MENU, SET, digest, put, read


OUT = ROOT / "runs/dfood_agreed_region_grams_v1"
TRAIN = ROOT / "runs/dfood_dish_reporting_v1/training"
HISTORY = ROOT / "runs/dfood_dish_reporting_v1/evaluation"
FEATURE = ROOT / "runs/dfood_full_menu_regions_v1"
SINGLE = ROOT / "runs/dfood_single_dish_views_v1"
MIN_PEOPLE = 5
MIN_PHOTOS_PER_CLASS = 8
MAX_ADJUST_FRACTION = .15
HUBER_GRAMS = 12.
MATCHED = "matched_mae_g"
INCLUSIVE = "all_dish_error_g_per_true_portion"
ENERGY = "meal_total_mae_kcal"


@dataclass(frozen=True)
class Rule:
    margin: float
    penalty: float
    geometry: bool


RULES = tuple(Rule(*key) for key in product((-.02, .01), (4., 16.), (False, True)))


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def read_training():
    source = TRAIN / "fold_predictions.jsonl"
    check_hash(source, read(TRAIN / "selection_lock.json")["fold_predictions_sha256"])
    out = {row["photo"]: row for row in map(json.loads, source.read_text().splitlines())}
    if len(out) != 418:
        raise ValueError("Expected the original 418 training trays")
    return out


def automatic(photos):
    from study_dfood_region_menu_fusion import geometry

    features = geometry("automatic", photos)
    return {photo: (data["vectors"].astype(np.float32), data["area_frac"].astype(float))
            for photo, data in features.items()}


def native_and_single(codes):
    from study_dfood_region_menu_fusion import geometry, review_records
    from study_dfood_singleton_supervision import single_data

    reviewed = review_records()
    positions = {code: i for i, code in enumerate(codes)}
    files = geometry("native", [r[0] for r in reviewed])
    values = []
    for photo, person, dish, instance in reviewed:
        rows = files[photo]
        found = np.flatnonzero(rows["ids"] == instance)
        if found.size == 1 and dish in positions:
            values.append((person, positions[dish], rows["vectors"][found[0]].astype(float)))
    persons, labels, vecs = zip(*values)
    paired, singles, single_codes = single_data(codes)
    known = single_codes.numpy() >= 0
    return ((np.array(persons), np.array(labels), np.stack(vecs)),
            (np.array([r["group"] for r in paired])[known], single_codes.numpy()[known], singles.numpy()[known]))


def train_prototypes(sources, allowed, classes):
    out = []
    for people, labels, vectors in sources:
        included = np.isin(people, sorted(allowed))
        means = np.zeros((classes, vectors.shape[-1]), dtype=np.float32)
        usable = np.zeros(classes, dtype=bool)
        for j in np.unique(labels[included]):
            which = included & (labels == j)
            member_ids = np.unique(people[which])
            if len(member_ids) < 2:
                continue
            averages = np.stack([vectors[which & (people == person)].mean(axis=0) for person in member_ids])
            value = averages.mean(axis=0)
            norm = np.linalg.norm(value)
            if norm > 0:
                means[j] = value / norm
                usable[j] = True
        out.append((means, usable))
    return out


def match_regions(rgb_features, prototypes, dishes):
    vectors, areas = rgb_features
    if not len(vectors) or not len(dishes):
        return {}
    evidence = []
    for means, valid in prototypes:
        value = vectors @ means.T
        value[:, ~valid] = -1.
        evidence.append((value, value.argmax(axis=0), valid))
    parties = defaultdict(list)
    for j in dishes:
        (first, region_a, valid_a), (second, region_b, valid_b) = evidence
        region = region_a[j]
        if not (valid_a[j] and valid_b[j] and region == region_b[j] and areas[region] > 0):
            continue
        strengths = first[region], second[region]
        if min(strength[j] for strength in strengths) < .40:
            continue
        excess = min(float(s[j] - np.max(np.delete(s, j))) for s in strengths)
        # With multiple claims to a region, only the strongest joint match may change grams.
        parties[region].append((excess, -j, j))
    return {
        j: {"region": int(region), "margin": excess,
            "cues": [float(np.log(areas[region])), float(np.log(areas[region] / areas.sum()))]}
        for region, contenders in parties.items()
        for excess, _, j in [max(contenders)]
    }


def same_dish_weights(vectors, grams, people, allowed, row):
    # Each inner fitting target also receives a leave-one-person-out whole-plate baseline.
    fitting = allowed[people[allowed] != people[row]]
    rank = fitting[np.argsort(-(vectors[fitting] @ vectors[row]), kind="stable")]
    result = {}
    for j in np.flatnonzero(grams[row] > 0):
        options = rank[grams[rank, j] > 0]
        _, first = np.unique(people[options], return_index=True)
        if len(first):
            result[j] = float(np.median(grams[options[np.sort(first)[:9]], j]))
    return result


def fit_rule(examples, rule):
    out = {}
    for j, samples in examples.items():
        use = [row for row in samples if row["margin"] >= rule.margin]
        people = Counter(row["person"] for row in use)
        if len(use) < MIN_PHOTOS_PER_CLASS or len(people) < MIN_PEOPLE:
            continue
        cues = np.array([row["cues"] for row in use])
        center = np.median(cues, axis=0)
        scale = np.maximum(np.quantile(np.abs(cues - center), .75, axis=0), .20)
        model_input = np.ones((len(use), 1))
        if rule.geometry:
            model_input = np.column_stack((model_input, np.clip((cues - center) / scale, -3., 3.)))
        target = np.array([row["residual_g"] for row in use])
        weights = np.array([1. / people[row["person"]] for row in use])
        penalty = np.eye(model_input.shape[1]) * rule.penalty
        guess = np.zeros(model_input.shape[1])
        for _ in range(12):
            error = np.abs(target - model_input @ guess)
            smooth = weights * np.minimum(1., HUBER_GRAMS / np.maximum(error, 1e-8))
            W = model_input.T * smooth
            guess = np.linalg.solve(W @ model_input + penalty, W @ target)
        out[int(j)] = {"center": center.tolist(), "scale": scale.tolist(), "coef": guess.tolist(),
                       "photos": len(use), "people": len(people)}
    return out


def gram_adjustment(proposals, evidence, codes_to_columns, model, rule):
    adjusted = []
    for row in proposals:
        j = codes_to_columns[row["food_id"]]
        visual = evidence.get(j)
        if j not in model or visual is None or visual["margin"] < rule.margin:
            adjusted.append(row)
            continue
        fitted = model[j]
        coef = np.array(fitted["coef"])
        cue = np.clip((np.array(visual["cues"]) - fitted["center"]) / fitted["scale"], -3., 3.)
        residual = float(coef[0] + cue @ coef[1:]) if rule.geometry else float(coef[0])
        g = row["estimated_g"]
        cap = g * MAX_ADJUST_FRACTION
        adjusted.append(row | {"estimated_g": round(g + float(np.clip(residual, -cap, cap)), 1),
                               "roi": visual["region"], "residual_g": residual})
    return adjusted


def fit_examples(train, grams, whole, sources, rgb, people, allowed, classes):
    cache = {person: train_prototypes(sources, set(people[allowed]) - {person}, classes)
             for person in np.unique(people[allowed])}
    result = defaultdict(list)
    for i in allowed:
        person = people[i]
        prior = same_dish_weights(whole, grams, people, allowed, i)
        evidence = match_regions(rgb[train[i]["photo"]], cache[person], list(prior))
        for j, observation in evidence.items():
            result[j].append(observation | {"person": person, "residual_g": float(grams[i, j] - prior[j])})
    return result


def gates(old, new):
    return {"lower_matched_grams": new[MATCHED] < old[MATCHED],
            "nonworse_inclusive_grams": new[INCLUSIVE] <= old[INCLUSIVE],
            "nonworse_meal_energy": new[ENERGY] <= old[ENERGY]}


def nutrients():
    return {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}


def select(out):
    saved = read_training()
    train, _, codes, grams, whole, folds = read_inputs()
    ids = {code: j for j, code in enumerate(codes)}
    people = np.array([r["group"] for r in train])
    if len(folds) != 4 or len(set(people)) != 55 or len(people) != 418:
        raise ValueError("Training role changed")
    photos = [r["photo"] for r in train]
    rgb = automatic(photos)
    sources = native_and_single(codes)
    density = nutrients()
    out.mkdir(parents=True, exist_ok=False)
    dependencies = (Path(__file__), MENU, GALLERY, SET / "model.json",
                    TRAIN / "selection_lock.json", FEATURE / "automatic_receipt.json",
                    FEATURE / "native_receipt.json", SINGLE / "crop_receipt.json", CAL_FEATURE, CAL_WORK, DEV_WORK)
    put(out / "protocol.json", {
        "scope": "Use only four fitting-person-disjoint training folds to select at one time. Historical 89 and 69 "
                 "benchmark meals are scored after hash-locking grams predictions. No final or commercial meals.",
        "method": "Preserve the reported menu and current same-dish nine-person grams estimate. "
                  "Independently construct per-dish DINOv2 cosine prototypes from reviewed native regions "
                  "and weighed singleton photos, without query-person examples. Both sources must select "
                  "the same automatic RGB mask. Train per-dish Huber residual regressors around the original "
                  "estimate independently per fold, exclusively on real weighed fitting portions. Within outer "
                  "fitting data, get each example's nine-person baseline and prototypes with its own person withheld. "
                  "Relative and absolute log region area compete against an intercept-only offset at the same "
                  "levels of shrinkage. Unsupported or inconsistent regions retain the original grams.",
        "selection": "Among candidates with lower matched grams and nonworse inclusive grams and meal energy, "
                     "prefer lower matched grams, lower inclusive grams, lower meal energy, then higher shrinkage, "
                     "higher margin and simpler control. Otherwise freeze a nonidentity diagnostic only. "
                     "Report the best distinct geometry-specific arm even if intercept-only wins, "
                     "and never promote a diagnostic after opening the evaluation labels.",
        "grid": [asdict(rule) for rule in RULES],
        "digests": {str(path.relative_to(ROOT)): digest(path) for path in dependencies},
    })
    scores = {rule: [] for rule in (None, *RULES)}
    for fold, exclude in enumerate(folds, 1):
        allowed = np.array([i for i, row in enumerate(train) if row["validation_group"] not in exclude])
        held = np.array([i for i, row in enumerate(train) if row["validation_group"] in exclude])
        if set(people[allowed]) & set(people[held]):
            raise ValueError("An outer fold shares a participant between fit and query")
        examples = fit_examples(train, grams, whole, sources, rgb, people, allowed, len(codes))
        fits = {rule: fit_rule(examples, rule) for rule in RULES}
        prototypes = train_prototypes(sources, set(people[allowed]), len(codes))
        for i in held:
            previous = saved[photos[i]]
            if previous["fold"] != fold or previous["participant"] != people[i] or not np.array_equal(
                previous["truth_g"], grams[i],
            ):
                raise ValueError("Frozen training record differs")
            baseline = [{"food_id": codes[j], "estimated_g": previous["estimates_g"][j]}
                        for j in np.argsort(-np.array(previous["scores"]), kind="stable")
                        if previous["scores"][j] >= .50 and previous["estimates_g"][j] > 0]
            visual = match_regions(rgb[photos[i]], prototypes, [ids[r["food_id"]] for r in baseline])
            actual = {codes[j]: float(grams[i, j]) for j in np.flatnonzero(grams[i] > 0)}
            for rule in scores:
                predicted = gram_adjustment(baseline, visual, ids, fits[rule], rule) if rule else baseline
                scores[rule].append(menu_errors(predicted, actual, density, people[i]) | {"located": True})
        print("Scored original participant fold", fold, flush=True)
    summary = {rule: totals(rows) for rule, rows in scores.items()}
    if abs(summary[None][INCLUSIVE] - 113970 / 1626) > 1e-9:
        raise ValueError("Frozen training baseline did not reproduce")

    def ordering(rule):
        metric = summary[rule]
        return (metric[MATCHED], metric[INCLUSIVE], metric[ENERGY], -rule.penalty, -rule.margin, rule.geometry)

    distinct = [r for r in RULES if any(summary[r][key] != summary[None][key] for key in (MATCHED, INCLUSIVE, ENERGY))]
    eligible = [r for r in distinct if all(gates(summary[None], summary[r]).values())]
    geometry = [r for r in distinct if r.geometry]
    selected = min(eligible, key=ordering) if eligible else None
    diagnostic = min(distinct, key=ordering) if distinct else None
    visual = min(geometry, key=ordering) if geometry else None
    options = {"selected": selected, "diagnostic": diagnostic, "geometry": visual}
    examples = fit_examples(train, grams, whole, sources, rgb, people, np.arange(len(train)), len(codes))
    put(out / "selection.json", {
        "choices": {key: asdict(rule) if rule else None for key, rule in options.items()},
        "fitted_models": {key: fit_rule(examples, rule) if rule else {} for key, rule in options.items()},
        "codes": codes, "baseline": summary[None],
        "grid": [{"rule": asdict(rule), **summary[rule]} for rule in sorted(RULES, key=ordering)],
    })
    put(out / "selection_lock.json", {f"{name}_sha256": digest(out / f"{name}.json")
                                    for name in ("protocol", "selection")})
    print("Selected:", options, flush=True)


def calibration_geometry(cached, output):
    import cv2
    from extract_dfood_nonrice_auto_rois import plate_source, regions
    from extract_dfood_region_identity_features import possible_lcd
    from foodcal.context_mass import letterbox_tensor
    from prepare_named_rgb_mass import DINO
    from study_dfood_adapted_mask_portions import OPTIONS, WEIGHTS
    from study_flic_portion_depth import masked_crop
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModel

    os.environ.setdefault("YOLO_CONFIG_DIR", str(output))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    detector = YOLO(str(WEIGHTS))
    encoder = AutoModel.from_pretrained(DINO, local_files_only=True).eval()
    views = read(CAL_WORK)
    if [row["photo"] for row in views] != list(cached["photos"]):
        raise ValueError("Calibration worklist changed order")
    all_regions = {}
    for start in range(0, len(views), 4):
        batch = views[start:start + 4]
        plates = [plate_source(row) if row["plate_bbox"] is not None else None for row in batch]
        detections = iter(detector.predict([v[0] for v in plates if v is not None], device="cpu", **OPTIONS))
        for i, (row, plate) in enumerate(zip(batch, plates, strict=True), start):
            check_hash(ROOT / row["path"], row["image_sha256"])
            old = cached["regions"][i][cached["mask"][i]].astype(np.float32)
            areas, inputs = [], []
            if plate is not None:
                image, ellipse, bbox, _ = plate
                screen = possible_lcd(image)
                for mask in regions(next(detections), ellipse, bbox)[1]:
                    clean = mask & ~screen
                    if clean.sum() < 32 or clean.sum() < .95 * mask.sum():
                        continue
                    ys, xs = np.nonzero(clean)
                    bounds = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
                    inputs.append(letterbox_tensor(masked_crop(image, clean, bounds)))
                    areas.append(float(mask.sum() / ellipse.sum()))
            with torch.inference_mode():
                vectors = []
                for j in range(0, len(inputs), 12):
                    tokens = encoder(pixel_values=torch.stack(inputs[j:j+12])).last_hidden_state[:, 0]
                    vectors.append(normalize(tokens, dim=-1).half().float().numpy())
            values = np.concatenate(vectors) if vectors else np.empty((0, 384), dtype=np.float32)
            if not np.array_equal(old, values):
                raise ValueError(f"Calibration region extraction differs on {row['photo']}")
            all_regions[row["photo"]] = old, np.array(areas)
        if start % 16 == 0:
            print("Reproduced historical region geometry from source PNGs:", start + len(batch), flush=True)
    return all_regions


def checked(out):
    for name, expected in read(out / "selection_lock.json").items():
        check_hash(out / f"{name.removesuffix('_sha256')}.json", expected)
    for name, expected in read(out / "protocol.json")["digests"].items():
        check_hash(ROOT / name, expected)
    return read(out / "selection.json")


def predict(out):
    selection = checked(out)
    history = HISTORY / "predictions.json"
    check_hash(history, read(HISTORY / "prediction_lock.json")["predictions_sha256"])
    old = read(history)
    train, _, codes, _, _, _ = read_inputs()
    if codes != selection["codes"]:
        raise ValueError("Dish code order changed")
    mapping = {code: j for j, code in enumerate(codes)}
    people = {r["group"] for r in train}
    prototypes = train_prototypes(native_and_single(codes), people, len(codes))
    rgb = automatic([r["photo"] for r in read(DEV_WORK)])
    with np.load(CAL_FEATURE, allow_pickle=False) as archive:
        rgb.update(calibration_geometry(archive, out))
    rules = {key: Rule(**settings) for key, settings in selection["choices"].items() if settings}
    models = {key: {int(j): model for j, model in models.items()} for key, models in selection["fitted_models"].items()}
    result = []
    for row in old:
        photo = row["photo"]
        if row["person"] in people:
            raise ValueError("Historical role contains a training person")
        check_hash(ROOT / row["image_path"], row["image_sha256"])
        baseline = row["proposals"]["baseline"]
        region = match_regions(rgb[photo], prototypes, [mapping[dish["food_id"]] for dish in baseline])
        arms = {key: gram_adjustment(baseline, region, mapping, models[key], rule) for key, rule in rules.items()}
        if any([r["food_id"] for r in value] != [r["food_id"] for r in baseline] for value in arms.values()):
            raise ValueError("A gram adjustment changed the reported menu")
        result.append({key: row[key] for key in ("photo", "role", "person", "located", "image_sha256")}
                      | {"baseline": baseline, **arms})
    put(out / "predictions.json", result)
    put(out / "prediction_lock.json", {"selection_sha256": digest(out / "selection.json"),
                                      "predictions_sha256": digest(out / "predictions.json"),
                                      "historical_prediction_sha256": digest(history)})


def score(out):
    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    selection = checked(out)
    lock = read(out / "prediction_lock.json")
    check_hash(out / "selection.json", lock["selection_sha256"])
    check_hash(out / "predictions.json", lock["predictions_sha256"])
    density = nutrients()
    rows = read(out / "predictions.json")
    truth = {r["id"]: r for r in allowed_table_rows({r["photo"] for r in rows})}
    arms = ["baseline"] + [key for key, rule in selection["choices"].items() if rule]
    by_role = {}
    for role, (meals, people, portions) in COHORTS.items():
        scoped = [r for r in rows if r["role"] == role]
        matrix = defaultdict(list)
        changed = {arm: Counter() for arm in arms}
        for row in scoped:
            source = truth[row["photo"]]
            if source["patient_group"] != row["person"]:
                raise ValueError("Historical weighing belongs to a different participant")
            actual = {r["food_id"]: r["grams"] for r in source["portions"]}
            for arm in arms:
                baseline = menu_identity(row["baseline"])
                for (key, old), (_, pred) in zip(baseline, menu_identity(row[arm]), strict=True):
                    if old != pred:
                        changed[arm]["adjusted"] += 1
                        changed[arm]["matched_adjusted"] += int(key in actual)
                matrix[arm].append(menu_errors(row[arm], actual, density, row["person"]) | {"located": row["located"]})
        output = {name: totals(group) for name, group in matrix.items()}
        old = output["baseline"]
        if (len(scoped), len({r["person"] for r in scoped}), old["portions"]) != (meals, people, portions):
            raise ValueError("Historical cohort size changed")
        by_role[role] = {
            "totals": output, "changed_portions": changed,
            "gate": {name: gates(old, output[name]) for name in arms[1:]},
            "interval": {name: compare(matrix["baseline"], matrix[name]) for name in arms[1:]},
        }
    eligible = "selected" in arms and all(all(r["gate"]["selected"].values()) for r in by_role.values())
    final = {"choices": selection["choices"], "cohorts": by_role, "eligible": eligible}
    put(out / "metrics.json", final)
    put(out / "score_lock.json", {"prediction_lock_sha256": digest(out / "prediction_lock.json"),
                                "metrics_sha256": digest(out / "metrics.json"),
                                "weighed_source_sha256": digest(CHECKED_TABLE)})
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.phase](args.output)
