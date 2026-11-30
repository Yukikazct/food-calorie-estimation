"""Compare one confirmation question per discordant DFood meal, using frozen forecasts."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from score_dfood_energy_loss import RESAMPLES, ROOT, SEED, candidate_map, digest, read, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo, quantities


DATASET = ROOT / "data/processed/dfood_energy_public_676"
SCREEN = ROOT / "runs/dfood_public_plate_crop_v1"
BASE = ROOT / "runs/dfood_energy_public_676/evaluation"
HELDOUT = ROOT / "runs/dfood_public_plate_holdout_v1"
OUTPUT = ROOT / "runs/dfood_view_disagreement_review_v1"
ROLES = {"development": (89, 14), "calibration": (69, 10)}
POLICIES = ("reference_kcal", "model_rank")
ANSWERS = {"oracle": (1., 1.), "sensitivity_80_specificity_90": (.8, .9)}
REVIEW_COUNTS = ("questions", "recovered_misses", "removed_false_positives", "false_additions", "false_removals")


def locked_rows(source):
    predictions = source / "predictions.json"
    lock = source / "prediction_lock.json"
    scoring = read(source / "score_lock.json")
    if (digest(predictions) != read(lock)["predictions_sha256"]
            or digest(lock) != scoring["prediction_lock_sha256"]):
        raise ValueError(f"Source forecasts differ from their sealed receipt: {source}")
    rows = read(predictions)
    for field in ("photo", "meal", "image_sha256"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Repeated {field} in {source}")
    return rows


def check_screen(rows):
    roles = Counter(row["role"] for row in rows)
    for role, (count, groups) in ROLES.items():
        if roles[role] != count or len({row["person"] for row in rows if row["role"] == role}) != groups:
            raise ValueError(f"Expected the sealed {role} study cohort")
    if set(roles) != set(ROLES):
        raise ValueError("The screening study must only use development and calibration photos")


def partition(row):
    original, crop = (candidate_map(row["proposals"][arm]) for arm in ("baseline", "plate_crop"))
    if any(original[code] != crop[code] for code in original.keys() & crop):
        raise ValueError(f"Mass estimates differ in the sealed predictions for {row['photo']}")
    return original, crop


def nominate(row, density):
    original, crop = partition(row)
    alternatives = []
    for direction, view, alternate in (("full_only", original, crop), ("crop_only", crop, original)):
        for rank, (code, grams) in enumerate(view.items(), start=1):
            if code not in alternate:
                alternatives.append({
                    "food_id": code, "estimated_g": grams, "view": direction,
                    "rank": rank, "estimated_kcal": grams * density[code],
                })
    if not alternatives:
        return dict.fromkeys(POLICIES)
    return {
        "reference_kcal": min(alternatives, key=lambda item: (-item["estimated_kcal"], item["food_id"])),
        "model_rank": min(alternatives, key=lambda item: (item["rank"], item["food_id"])),
    }


def freeze(output):
    predictions = locked_rows(SCREEN)
    check_screen(predictions)
    menu = DATASET / "menu.json"
    base_lock = BASE / "score_lock.json"
    paths = (Path(__file__), menu, base_lock, SCREEN / "predictions.json", SCREEN / "prediction_lock.json",
             SCREEN / "score_lock.json", ROOT / "scripts/score_dfood_energy_loss.py",
             ROOT / "scripts/score_dfood_set_prediction_heldout.py")
    density = {r["id"]: r["kcal_per_100g"] / 100. for r in read(menu)}
    output.mkdir(exist_ok=False, parents=True)
    write_new(output / "protocol.json", {
        "scope": "Only the sealed 89/69 development/calibration forecasts are used for candidate selection and review scoring. "
                 "The established 100 is described solely by the original automatic proposals; no review rules evaluated on it.",
        "selection": "At most one question per meal, only over the symmetric difference of views. "
                     "Both policies ask on the same meals. Break rank or energy ties by the smaller food ID.",
        "policies": {"reference_kcal": "Largest estimated grams times fixed recipe kcal/g.",
                     "model_rank": "Best rank within the supporting view's published proposal list."},
        "answers": {name: {"sensitivity": yes, "specificity": no} for name, (yes, no) in ANSWERS.items()},
        "action": "Use ellipse as the original list. Yes adds a full-only dish at shared-gallery grams. "
                  "No removes a crop-only dish. Skipping preserves the original list. No corrections to grams.",
        "decision": "Advance kcal ranking only if at 80/90 its point meal kcal MAE is lower and inclusive grams "
                    "per actual portion do not rise relative to model rank, separately in the two roles.",
        "bootstrap": {"draws": RESAMPLES, "seed": SEED, "paired_unit": "participant"},
        "files_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
        "reference_sha256": read(base_lock)["truth_sha256"],
    })
    questions = [{"photo": row["photo"], "person": row["person"], "role": row["role"],
                  "questions": nominate(row, density)} for row in predictions]
    write_new(output / "questions.json", questions)
    write_new(output / "question_lock.json", {"protocol_sha256": digest(output / "protocol.json"),
                                              "questions_sha256": digest(output / "questions.json")})
    print(f"Froze {len(questions)} question decisions before loading weighed answers", flush=True)


def locked_protocol(output):
    path = output / "protocol.json"
    lock = read(output / "question_lock.json")
    protocol = read(path)
    if (digest(path) != lock["protocol_sha256"]
            or digest(output / "questions.json") != lock["questions_sha256"]
            or any(digest(ROOT / name) != sha for name, sha in protocol["files_sha256"].items())):
        raise ValueError("Frozen question protocol, inputs, or decisions changed")
    return protocol


def per_question(crop, question, actual, density, original, scenario):
    actions = dict.fromkeys(REVIEW_COUNTS, 0.)
    if question is None:
        return original | actions
    sensitivity, specificity = scenario
    code = question["food_id"]
    exists = code in actual
    add = question["view"] == "full_only"
    if add == (code in crop):
        raise ValueError("Discordant question and original crop list disagree")
    if add:
        edited = crop | {code: question["estimated_g"]}
        probability = sensitivity if exists else 1 - specificity
        changes = "recovered_misses" if exists else "false_additions"
    else:
        edited = {key: grams for key, grams in crop.items() if key != code}
        probability = 1 - sensitivity if exists else specificity
        changes = "false_removals" if exists else "removed_false_positives"
    result = evaluate_photo(actual, [{"food_id": key, "estimated_g": value} for key, value in edited.items()], density)
    actions.update(questions=1., **{changes: probability})
    return {key: (1 - probability) * original[key] + probability * result[key] for key in COLUMNS} | actions


def summarize(rows):
    people = sorted({row["person"] for row in rows})
    by_person = {person: i for i, person in enumerate(people)}
    accumulators = defaultdict(lambda: np.zeros((len(people), len(COLUMNS) + len(REVIEW_COUNTS))))
    fields = (*COLUMNS, *REVIEW_COUNTS)
    for row in rows:
        accumulators[row["policy"]][by_person[row["person"]]] += [row[key] for key in fields]
    indices = np.random.default_rng(SEED).integers(0, len(people), size=(RESAMPLES, len(people)))
    means, draws = {}, {}
    for key, grouped in accumulators.items():
        totals = grouped.sum(axis=0)
        means[key] = {label: float(value) for label, value in zip(fields, totals, strict=True)}
        ratios = quantities(totals[:len(COLUMNS)])
        means[key].update({label: float(value) for label, value in ratios.items() if np.isfinite(value)})
        draws[key] = quantities(grouped[indices].sum(axis=1)[:, :len(COLUMNS)])
    comparisons = {}
    targets = [("reference_kcal", "model_rank"), ("reference_kcal", "no_question"), ("model_rank", "no_question")]
    for policy, control in targets:
        metric_diffs = {}
        for metric in ("meal_mae_kcal", "inclusive_g"):
            difference = draws[policy][metric] - draws[control][metric]
            metric_diffs[metric] = {"difference": means[policy][metric] - means[control][metric],
                                    "ci95": np.percentile(difference, [2.5, 97.5]).tolist()}
        comparisons[f"{policy}_minus_{control}"] = metric_diffs
    return {"participants": len(people), "metrics": means, "paired_cluster_bootstrap": comparisons}


def score(output):
    protocol = locked_protocol(output)
    predictions = locked_rows(SCREEN)
    reference = DATASET / "evaluation_truth.json"
    if digest(reference) != protocol["reference_sha256"]:
        raise ValueError("The reference differs from the earlier 89/69 scoring receipt")
    records = read(output / "questions.json")
    measured, density, _ = weighed_references({"truth": str(reference)}, predictions, read(DATASET / "menu.json"))
    rows = []
    for record, prediction in zip(records, predictions, strict=True):
        identity = {key: prediction[key] for key in ("role", "person", "photo")}
        if any(record[key] != ident for key, ident in identity.items()) or record["questions"] != nominate(prediction, density):
            raise ValueError("Prespecified questions no longer reproduce")
        _, crop = partition(prediction)
        actual = measured[identity["photo"]]
        original = evaluate_photo(actual, prediction["proposals"]["plate_crop"], density)
        for scenario, ability in ANSWERS.items():
            for policy in ("no_question", *POLICIES):
                question = record["questions"].get(policy)
                question_fields = {key: question[key] if question else None for key in ("view", "food_id", "estimated_kcal")}
                rows.append(identity | {"scenario": scenario, "policy": policy, **question_fields,
                                        "actual_presence_if_asked": question["food_id"] in actual if question else None}
                            | per_question(crop, question, actual, density, original, ability))
    cohorts = {role: {mode: summarize([row for row in rows if row["role"] == role and row["scenario"] == mode])
                      for mode in ANSWERS} for role in ROLES}
    robust = [cohorts[role]["sensitivity_80_specificity_90"]["paired_cluster_bootstrap"]
              ["reference_kcal_minus_model_rank"] for role in ROLES]
    eligible = all(row["meal_mae_kcal"]["difference"] < 0 and row["inclusive_g"]["difference"] <= 0 for row in robust)
    write_new(output / "review_metrics.json", {"cohorts": cohorts, "eligible_for_further_kcal_rank_testing": eligible})
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Scored both fixed question policies on the 89/69 cohorts")


def diagnose(output):
    locked_protocol(output)
    predictions = locked_rows(HELDOUT)
    protocol = read(HELDOUT / "protocol.json")
    reference = DATASET / "heldout_truth.json"
    if (protocol["geometry"] != "ellipse" or digest(HELDOUT / "protocol.json")
            != read(HELDOUT / "prediction_lock.json")["protocol_sha256"]
            or digest(reference) != protocol["weight_reference_sha256"]
            or len(predictions) != 100 or {row["role"] for row in predictions} != {"heldout"}):
        raise ValueError("The descriptive diagnosis requires the original sealed ellipse holdout")
    measured, density, _ = weighed_references({"truth": str(reference)}, predictions, read(DATASET / "menu.json"))
    if (len({row["person"] for row in predictions}) != protocol["holdout_counts"]["participants"]
            or sum(map(len, measured.values())) != protocol["holdout_counts"]["measured_portions"]):
        raise ValueError("Sealed holdout denominator changed")
    buckets = defaultdict(Counter)
    per_dish = defaultdict(Counter)
    discordant_meals = 0
    for row in predictions:
        full, crop = partition(row)
        actual = measured[row["photo"]]
        discordant_meals += full.keys() != crop.keys()
        for view, subset in (("both", full.keys() & crop.keys()), ("full_only", full.keys() - crop.keys()),
                             ("crop_only", crop.keys() - full.keys()), ("missed_by_both", actual.keys() - (full.keys() | crop.keys()))):
            for code in subset:
                g = actual.get(code, 0.)
                impact = abs(crop.get(code, 0.) - g) - abs(full.get(code, 0.) - g)
                fact = "present" if code in actual else "absent"
                bucket = buckets[view]
                bucket[fact] += 1
                bucket["reference_grams"] += g
                bucket["reference_kcal"] += g * density[code]
                bucket["crop_minus_full_abs_g"] += impact
                bucket["crop_minus_full_abs_kcal"] += impact * density[code]
                per_dish[code][f"{view}_{fact}"] += 1
                per_dish[code]["crop_minus_full_abs_g"] += impact
    names = {row["id"]: row["name"] for row in read(DATASET / "menu.json")}
    ranked = [{"food_id": code, "name": names[code], **counts} for code, counts in sorted(
        per_dish.items(), key=lambda item: (item[1]["crop_minus_full_abs_g"], item[0]))]
    write_new(output / "sealed_holdout_diagnosis.json", {
        "scope": "Original full versus ellipse predictions only. Neither question policy was applied.",
        "source_sha256": {"predictions": digest(HELDOUT / "predictions.json"),
                          "reference": digest(reference)},
        "meals": len(predictions), "discordant_meals": discordant_meals, "buckets": buckets, "dishes": ranked,
    })
    print(f"Diagnosed the original proposals of {len(predictions)} holdout meals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "score", "diagnose"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"freeze": freeze, "score": score, "diagnose": diagnose}[args.step](args.output.resolve())
