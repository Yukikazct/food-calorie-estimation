"""Assess smaller independent same-dish galleries on known-dish DFood queries."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageOps

from foodcal.named_portion import GALLERY, GALLERY_SHA, NamedPortionReference
from prepare_dfood_single_dish_views import allowed_table_rows
from study_dfood_candidate_ranges import CAL_WORK, DEV_WORK, ROOT, TRAIN, digest, put, read


OUT = ROOT / "runs/dfood_named_support_v1"
PREVIOUS_RGB = ROOT / "runs/dfood_candidate_ranges_v1/rgb"
FLOORS = (5, 7, 9)
ARMS = ("nearest", "participant_median")
BOOTSTRAP_SEED = 20261128


def inputs():
    source = read(TRAIN / "train.json")
    protocol = read(TRAIN / "protocol.json")
    if digest(GALLERY) != GALLERY_SHA or digest(TRAIN / "train.json") != protocol["train_sha256"]:
        raise ValueError("Released gallery or original train rows changed")
    with np.load(GALLERY, allow_pickle=False) as packed:
        if (packed["source_train_sha256"].item() != protocol["train_sha256"] or
                list(packed["photos"]) != [r["photo"] for r in source] or
                list(packed["groups"]) != [r["group"] for r in source]):
            raise ValueError("Serving gallery and fold source identities differ")
        codes, weights, people, vectors = (packed[k] for k in ("codes", "grams", "groups", "vectors"))
    if (len(source), len(set(people)), len(protocol["folds"])) != (418, 55, 4):
        raise ValueError("Unexpected DFood training sample or fold count")
    return source, protocol["folds"], codes, weights, people, vectors.astype(np.float32)


def candidate_band(values):
    return {"point": float(np.median(values)), "observed_min_g": float(min(values)),
            "observed_max_g": float(max(values))}


class DonorReferences:
    def __init__(self, codes, weights, people, allowed_rows):
        self.codes = codes
        self.weights = weights
        self.people = people
        self.allowed = np.asarray(allowed_rows, dtype=bool)
        self.static = []
        for column in weights.T:
            observed = defaultdict(list)
            for index in np.flatnonzero(self.allowed & (column > 0)):
                observed[people[index]].append(float(column[index]))
            person_medians = [float(np.median(values)) for values in observed.values()]
            support = len(person_medians)
            self.static.append({
                "support": support,
                "participant_median": candidate_band(person_medians) if support >= min(FLOORS) else None,
            })

    def for_photo(self, similarity, columns=None):
        rank = None if similarity is None else np.argsort(-similarity, kind="stable")
        if rank is not None:
            rank = rank[self.allowed[rank]]
        result = {}
        for j in (range(len(self.codes)) if columns is None else columns):
            reference = self.static[j]
            nearest = None
            if rank is not None and reference["support"] >= min(FLOORS):
                found = rank[self.weights[rank, j] > 0]
                _, first = np.unique(self.people[found], return_index=True)
                subset = self.weights[found[np.sort(first)[:9]], j]
                if len(subset) != min(9, reference["support"]):
                    raise ValueError("Selected same-dish count differs from fitting participant support")
                nearest = candidate_band(subset)
            result[str(int(self.codes[j]))] = {**reference, "nearest": nearest}
        return result


def performance(rows, floor, *, extension_only=False):
    reported = []
    support_counts = Counter()
    for row in rows:
        support = row["support"]
        if extension_only and not floor <= support < 9:
            continue
        if support < floor:
            support_counts["insufficient_people"] += 1
        elif row["nearest"] is None:
            support_counts["photo_not_located"] += 1
        else:
            support_counts["estimated"] += 1
            reported.append(row)
    results = {"queries": sum(support_counts.values()), "with_estimate": len(reported),
               "without_estimate_insufficient_people": support_counts["insufficient_people"],
               "without_estimate_photo_not_located": support_counts["photo_not_located"],
               "people_with_estimate": len({r["person"] for r in reported}),
               "supported_dishes": sorted({r["food_id"] for r in reported})}
    for arm in ARMS:
        errors, widths, covered = [], [], []
        by_person = defaultdict(list)
        for row in reported:
            band = row[arm]
            actual = row["actual_grams"]
            error = abs(band["point"] - actual)
            errors.append(error)
            widths.append(band["observed_max_g"] - band["observed_min_g"])
            covered.append(band["observed_min_g"] <= actual <= band["observed_max_g"])
            by_person[row["person"]].append(error)
        results[arm] = ({
            "mae_g": mean(errors), "participant_balanced_mae_g": mean(mean(v) for v in by_person.values()),
            "mean_observed_width_g": mean(widths), "observed_range_contains_actual": sum(covered),
        } if errors else None)
    return results, reported


def paired_intervals(rows):
    by_person = defaultdict(list)
    for r in rows:
        y = r["actual_grams"]
        delta = abs(r["nearest"]["point"] - y) - abs(r["participant_median"]["point"] - y)
        by_person[r["person"]].append(delta)
    people = np.array([mean(v) for _, v in sorted(by_person.items())])
    if len(people) < 2:
        return None
    groups = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(people), size=(4000, len(people)))
    return np.quantile(people[groups].mean(axis=1), [.025, .975]).tolist()


def train(out):
    source, folds, codes, weights, people, vectors = inputs()
    out.mkdir(parents=True, exist_ok=False)
    sources = (GALLERY, TRAIN / "train.json", TRAIN / "protocol.json", DEV_WORK, CAL_WORK,
               PREVIOUS_RGB / "verification.json", ROOT / "foodcal/named_portion.py")
    put(out / "protocol.json", {
        "scope": "Known dish name provided at scoring only; query every possibly available dish before "
                 "reading historical 89 development and 69 calibration answers. Four original participant-held "
                 "training folds for selection. No final-role records, dish detection or online changes.",
        "methods": "Try minimum five/seven/nine distinct recipe donors. Photo-nearest uses the closest same-recipe "
                   "photo from each fitting donor, at most nine; static comparator takes each donor's same-recipe "
                   "median across their fitting plates and then the median across all such participants. Both "
                   "observed ranges consist of min/max of the sampled values, not predictive intervals.",
        "selection": "On dishes newly admitted below nine in training only, among nonempty alternatives choose "
                     "the lowest floor with participant-balanced MAE no greater than the static comparator. "
                     "If none meet that criterion, keep nine. Report every floor descriptively on both unseen "
                     "roles. Enabling lower support still requires future safety/product validation.",
        "script_hash": digest(Path(__file__)), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "floor_candidates": FLOORS,
    })
    examples = []
    predicted = set()
    for i, fold in enumerate(folds):
        test = np.array([r["validation_group"] in fold for r in source])
        if set(people[test]) & set(people[~test]):
            raise ValueError("Training fold leaks a held donor")
        reference = DonorReferences(codes, weights, people, ~test)
        for index in np.flatnonzero(test):
            row = source[index]
            if row["photo"] in predicted:
                raise ValueError("Training photo occurs in two held folds")
            predicted.add(row["photo"])
            known = np.flatnonzero(weights[index] > 0)
            candidates = reference.for_photo(vectors @ vectors[index], known)
            examples.extend({
                "photo": row["photo"], "person": row["group"], "fold": i, "food_id": int(codes[j]),
                "actual_grams": float(weights[index, j]), **candidates[str(int(codes[j]))],
            } for j in known)
        print(f"Fold {i + 1}: {int(test.sum())} queried training photos, {len(set(people[test]))} held people", flush=True)
    if len(predicted) != len(source):
        raise ValueError("Incomplete held-fold predictions")
    report = {}
    for floor in FLOORS:
        perf, _ = performance(examples, floor)
        ext, paired = performance(examples, floor, extension_only=True)
        ext["paired_person_95_g"] = paired_intervals(paired)
        report[floor] = {"all": perf, "new_below_nine": ext}
    qualifies = [floor for floor in (5, 7) if report[floor]["new_below_nine"]["with_estimate"]
                 and report[floor]["new_below_nine"]["nearest"]["participant_balanced_mae_g"]
                 <= report[floor]["new_below_nine"]["participant_median"]["participant_balanced_mae_g"]]
    all_reference = DonorReferences(codes, weights, people, np.ones(len(people), dtype=bool))
    supports = {floor: sum(r["support"] >= floor for r in all_reference.static) for floor in FLOORS}
    put(out / "train_fold_queries.json", examples)
    put(out / "selection.json", {"selected_floor": min(qualifies, default=9), "recipe_coverage": supports, "training": report,
                                 "protocol_sha256": digest(out / "protocol.json"),
                                 "training_queries_sha256": digest(out / "train_fold_queries.json")})
    print("Frozen diagnostic threshold:", min(qualifies, default=9))


def predict(out):
    import cv2
    import torch

    protocol = read(out / "protocol.json")
    selection = read(out / "selection.json")
    if (digest(Path(__file__)) != protocol["script_hash"] or digest(out / "protocol.json") != selection["protocol_sha256"]
            or digest(out / "train_fold_queries.json") != selection["training_queries_sha256"]
            or any(digest(ROOT / path) != h for path, h in protocol["source_hashes"].items())):
        raise ValueError("Selected experiment or a source changed")
    source, _, codes, weights, people, vectors = inputs()
    existing = PREVIOUS_RGB / "responses.jsonl"
    if digest(existing) != read(PREVIOUS_RGB / "verification.json")["responses_sha256"]:
        raise ValueError("Earlier production RGB benchmark not frozen")
    matched = {row["photo"]: row for row in map(json.loads, existing.read_text().splitlines())}
    reference = DonorReferences(codes, weights, people, np.ones(len(people), dtype=bool))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    engine = NamedPortionReference(device="cpu")
    if not engine.info()["ready"] or not np.array_equal(engine.vectors, vectors):
        raise ValueError("Serving reference engine differs from benchmark")
    prior_ids = {r["photo"] for r in source}
    photos = [row | {"role": role} for role, p in (("development", DEV_WORK), ("calibration", CAL_WORK)) for row in read(p)]
    if len(photos) != 158 or len({r["photo"] for r in photos}) != 158:
        raise ValueError("Historical cohort changed")
    output = []
    for index, row in enumerate(photos, start=1):
        path = ROOT / row["path"]
        if row["group"] in people or row["photo"] in prior_ids or digest(path) != row["image_sha256"]:
            raise ValueError("Query image identity changed or crosses train")
        with Image.open(path) as raw:
            query = engine._photo_similarity(ImageOps.exif_transpose(raw).convert("RGB"))
        items = reference.for_photo(query)
        production = {
            key: [band[k] for k in ("point", "observed_min_g", "observed_max_g")]
            for key, r in items.items() if r["support"] >= 9 and (band := r["nearest"]) is not None
        }
        previous = matched[row["photo"]]
        if (previous["sha256"] != row["image_sha256"] or previous["role"] != row["role"]
                or previous["ranges"] != production):
            raise ValueError(f"Actual RGB did not reproduce the released nine-donor query for {row['photo']}")
        output.append({
            "photo": row["photo"], "person": row["group"], "role": row["role"], "sha256": row["image_sha256"],
            "located": query is not None, "items": items,
        })
        if index % 25 == 0 or index == len(photos):
            print(f"{index}/{len(photos)} historical RGB images compared to previous serving records", flush=True)
    put(out / "predictions.json", output)
    put(out / "prediction_lock.json", {"predictions_sha256": digest(out / "predictions.json"),
                                       "selection_sha256": digest(out / "selection.json"), "all_recipe_predictions": True})


def score(out):
    lock = read(out / "prediction_lock.json")
    if not lock["all_recipe_predictions"] or any(
        digest(out / f"{name}.json") != lock[f"{name}_sha256"] for name in ("predictions", "selection")
    ):
        raise ValueError("All hypothetical recipe responses must be locked before labels")
    saved = read(out / "predictions.json")
    labels = {r["id"]: r for r in allowed_table_rows({row["photo"] for row in saved})}
    details = []
    for row in saved:
        truth = labels[row["photo"]]
        if truth["patient_group"] != row["person"]:
            raise ValueError("Official measured row and query participant differ")
        details.extend({
            "photo": row["photo"], "person": row["person"], "role": row["role"], "food_id": item["food_id"],
            "actual_grams": item["grams"],
            **row["items"].get(str(item["food_id"]), {"support": 0, "nearest": None, "participant_median": None}),
        } for item in truth["portions"])
    report = {"selection": read(out / "selection.json")["selected_floor"], "cohorts": {}}
    for role, meals, portions in (("development", 89, 360), ("calibration", 69, 271)):
        subset = [r for r in details if r["role"] == role]
        if (len({r["photo"] for r in subset}), len(subset)) != (meals, portions):
            raise ValueError("Frozen historical source denominator changed")
        chapter = {}
        for floor in FLOORS:
            values, _ = performance(subset, floor)
            extension, paired = performance(subset, floor, extension_only=True)
            extension["paired_person_95_g"] = paired_intervals(paired)
            chapter[floor] = {"all": values, "new_below_nine": extension}
        report["cohorts"][role] = chapter
    put(out / "measured_queries.json", details)
    put(out / "metrics.json", report)
    put(out / "score_lock.json", {name: digest(out / name)
                                  for name in ("prediction_lock.json", "measured_queries.json", "metrics.json")})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"train": train, "predict": predict, "score": score}[args.phase](args.output)
