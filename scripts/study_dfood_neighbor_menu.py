"""Check whether plate-neighbor agreement can recover a single omitted dish."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_dfood_dish_reporting import COHORTS, menu_errors, menu_identity, totals
from replay_dfood_photo_to_meal import read_inputs
from score_dfood_photo_menus import compare
from study_dfood_candidate_ranges import CAL_FEATURE, CAL_WORK, DEV_FEATURE, DEV_WORK, GALLERY, MENU, SET, digest, put, read


OUT = ROOT / "runs/dfood_neighbor_menu_v1"
PARENT = ROOT / "runs/dfood_dish_reporting_v1"
TRAIN = PARENT / "training"
HISTORICAL = PARENT / "evaluation"
MIN_ORIGINAL = 0.50
NEIGHBORS = 7
MIN_REFERENCE_PEOPLE = 9
LIMIT_UNREPORTED = 8
EXCESS_VOTE = 0.20
GRAMS = "all_dish_error_g_per_true_portion"
ENERGY = "meal_total_mae_kcal"


@dataclass(frozen=True)
class Rule:
    min_score: float
    min_votes: int
    share_a_reported_dish: bool


RULES = tuple(Rule(*key) for key in product((.12, .22, .32), (3, 4), (False, True)))


class Gallery:
    def __init__(self, vectors, people, grams):
        self.vectors = vectors
        self.people = people
        self.present = grams > 0
        self.support = np.array([len(set(people[column])) for column in self.present.T])
        visits = Counter(people)
        balance = np.array([1 / (len(visits) * visits[person]) for person in people])
        self.prevalence = balance @ self.present

    def votes(self, descriptor, known, share_a_reported_dish):
        rank = np.argsort(-(self.vectors @ descriptor), kind="stable")
        if share_a_reported_dish:
            rank = rank[self.present[rank][:, known].any(axis=1)]
        _, first = np.unique(self.people[rank], return_index=True)
        chosen = rank[np.sort(first)[:NEIGHBORS]]
        return self.present[chosen].sum(axis=0) if len(chosen) == NEIGHBORS else None


def shortlist(codes, weights, scores, gallery, descriptor):
    rank = np.argsort(-scores, kind="stable")
    known = rank[(scores[rank] >= MIN_ORIGINAL) & (weights[rank] > 0)]
    baseline = [{"food_id": int(codes[i]), "estimated_g": float(weights[i]), "score": float(scores[i])}
                for i in known]
    if not baseline:
        return baseline, [], {}
    missing = rank[(scores[rank] < MIN_ORIGINAL) & (weights[rank] > 0)][:LIMIT_UNREPORTED]
    candidates = [{
        "food_id": int(codes[i]), "estimated_g": float(weights[i]), "score": float(scores[i]),
        "reference_people": int(gallery.support[i]), "gallery_frequency": float(gallery.prevalence[i]),
    } for i in missing]
    evidence = {}
    for shared in (False, True):
        votes = gallery.votes(descriptor, known, shared)
        if votes is not None:
            evidence[shared] = votes[missing].tolist()
    return baseline, candidates, evidence


def recover(candidates, evidence, rule):
    matching_votes = evidence.get(rule.share_a_reported_dish)
    if not candidates or matching_votes is None:
        return None
    scored = []
    for candidate, votes in zip(candidates, matching_votes, strict=True):
        excess = votes / NEIGHBORS - candidate["gallery_frequency"]
        if (candidate["score"] >= rule.min_score and votes >= rule.min_votes
                and excess >= EXCESS_VOTE and candidate["reference_people"] >= MIN_REFERENCE_PEOPLE):
            scored.append((candidate["score"] * excess, candidate["score"], -candidate["food_id"], candidate, votes))
    if not scored:
        return None
    _, _, _, chosen, votes = max(scored, key=lambda entry: entry[:3])
    return {**chosen, "neighborhood_votes": votes, "neighborhood_size": NEIGHBORS}


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def measured_densities():
    return {row["id"]: row["kcal_per_100g"] / 100 for row in read(MENU)}


def check(baseline, candidate):
    return {
        "fewer_misses": candidate["missed"] < baseline["missed"],
        "grams_not_worse": candidate[GRAMS] <= baseline[GRAMS],
        "energy_not_worse": candidate[ENERGY] <= baseline[ENERGY],
    }


def select(out):
    source = TRAIN / "fold_predictions.jsonl"
    lock = read(TRAIN / "selection_lock.json")
    require_hash(source, lock["fold_predictions_sha256"])
    require_hash(TRAIN / "selection.json", lock["selection_sha256"])
    evidence = {row["photo"]: row for row in map(json.loads, source.read_text().splitlines())}
    train, _, codes, weights, vectors, folds = read_inputs()
    codes = np.array(codes)
    weights, vectors = weights[:len(train)], vectors[:len(train)]
    people = np.array([row["group"] for row in train])
    if (len(evidence), len(train), len(set(people)), len(folds)) != (418, 418, 55, 4):
        raise ValueError("Expected the original four training folds")
    densities = measured_densities()
    out.mkdir(parents=True, exist_ok=False)
    put(out / "protocol.json", {
        "scope": "Frozen candidate scores and weight estimates. Four training-only participant-held folds. "
                 "After selection, score the 89 development and 69 historical calibration trays; "
                 "no final-role or commercial data in selection or this comparison.",
        "hypothesis": "The consensus of visually similar trays from other people contributes stronger complementary "
                      "evidence for one missing supported dish than a weaker original score alone.",
        "features": "Frozen whole tray DINOv2 descriptors. Rank by dot product. Use seven distinct fitting participants "
                    "with optional requirement of sharing one original dish. Preserve every current candidate, "
                    "abstain on empty menus, and append at most one of the first eight unreported scores. Require "
                    "nine distinct same-dish gram donors and neighbor voting share at least 0.20 above a "
                    "person-balanced dish frequency. Prefer largest model score times excess vote, then strongest score, "
                    "then lowest dish ID.",
        "selection": "Fewer missed dishes with no increase in both inclusive grams and meal kcal; select lower grams "
                     "then lower meal kcal, fewer extras, higher min score, higher min votes and filtered peers. "
                     "If none qualifies, prefer a nonidentity diagnostic by the same ordering. "
                     "A diagnostic cannot be promoted. Every other split remains untouched.",
        "rules": [asdict(rule) for rule in RULES],
        "digests": {str(path.relative_to(ROOT)): digest(path) for path in
                    (Path(__file__), GALLERY, MENU, SET / "model.json", TRAIN / "selection_lock.json",
                     source, DEV_FEATURE, DEV_WORK, CAL_FEATURE, CAL_WORK)},
    })
    results = {rule: [] for rule in (None, *RULES)}
    for fold, exclusions in enumerate(folds, start=1):
        fitting = np.array([row["validation_group"] not in exclusions for row in train])
        if set(people[fitting]) & set(people[~fitting]):
            raise ValueError("Different sides of a fold share a participant")
        gallery = Gallery(vectors[fitting], people[fitting], weights[fitting])
        for i in np.flatnonzero(~fitting):
            row = train[i]
            record = evidence[row["photo"]]
            if (record["fold"] != fold or record["participant"] != row["group"]
                    or not np.array_equal(weights[i], record["truth_g"])):
                raise ValueError("Original fold predictions do not match the training tray")
            baseline, candidates, votes = shortlist(
                codes, np.array(record["estimates_g"]), np.array(record["scores"]), gallery, vectors[i],
            )
            actual = {int(code): float(g) for code, g in zip(codes, weights[i], strict=True) if g > 0}
            for rule in results:
                extra = recover(candidates, votes, rule) if rule is not None else None
                proposed = [*baseline, extra] if extra is not None else baseline
                results[rule].append(menu_errors(proposed, actual, densities, row["group"]) | {"located": True})
    results = {rule: totals(rows) for rule, rows in results.items()}
    baseline = results[None]
    if (baseline["meals"], baseline["portions"], baseline["matched"], baseline["missed"], baseline["extra"]) != (
        418, 1626, 1037, 589, 155,
    ) or abs(baseline[GRAMS] - 113970 / 1626) > 1e-9:
        raise ValueError("Frozen training baseline did not reproduce")
    qualified = [rule for rule in RULES if all(check(baseline, results[rule]).values())]

    def rank(rule):
        result = results[rule]
        return (result[GRAMS], result[ENERGY], result["extra"],
                -rule.min_score, -rule.min_votes, -rule.share_a_reported_dish)

    nonidentity = [rule for rule in RULES if results[rule]["proposed"] > baseline["proposed"]]
    chosen = min(qualified, key=rank) if qualified else None
    diagnostic = min(nonidentity, key=rank) if nonidentity else None
    put(out / "selection.json", {
        "selected": asdict(chosen) if chosen else None,
        "diagnostic": asdict(diagnostic) if diagnostic else None,
        "baseline": baseline,
        "grid": [{"rule": asdict(rule), **results[rule]} for rule in sorted(RULES, key=rank)],
    })
    put(out / "selection_lock.json", {f"{name}_sha256": digest(out / f"{name}.json")
                                    for name in ("protocol", "selection")})
    print("Selected on training:", chosen, "Diagnostic:", diagnostic)


def sealed_selection(out):
    for name, expected in read(out / "selection_lock.json").items():
        require_hash(out / f"{name.removesuffix('_sha256')}.json", expected)
    for path, expected in read(out / "protocol.json")["digests"].items():
        require_hash(ROOT / path, expected)
    return read(out / "selection.json")


def predict(out):
    import torch
    from replay_dfood_augmented_menu import cached_views
    from study_dfood_region_bags import data
    from study_dfood_set_prediction import estimate

    choice = sealed_selection(out)
    rule = choice["selected"] or choice["diagnostic"]
    rule = Rule(**rule) if rule is not None else None
    old_path = HISTORICAL / "predictions.json"
    require_hash(old_path, read(HISTORICAL / "prediction_lock.json")["predictions_sha256"])
    old = {(r["role"], r["photo"]): r for r in read(old_path)}
    if len(old) != sum(counts[0] for counts in COHORTS.values()):
        raise ValueError("The historical cohorts must have 158 distinct meals")
    torch.set_num_threads(2)
    train, dev, _, _, _, _, tensors, _ = data()
    calibration, areas, mask, whole = cached_views()
    cohorts = {"development": (dev, tuple(v[len(train):] for v in tensors[:3])),
               "calibration": (calibration, (areas, mask, whole))}
    with np.load(GALLERY, allow_pickle=False) as peer:
        gallery_codes = peer["codes"]
        gallery = Gallery(peer["vec"].astype(np.float32), peer["people"], peer["grams"])
    output = []
    for role, (rows, features) in cohorts.items():
        codes, weights, _, scores, threshold = estimate(SET, *features)
        if not np.array_equal(codes, gallery_codes) or threshold != MIN_ORIGINAL:
            raise ValueError("Model class order or baseline threshold changed")
        for i, row in enumerate(rows):
            previous = old[(role, row["photo"])]
            if previous["person"] != row["group"] or row["group"] in gallery.people:
                raise ValueError("Historical RGB identity changed or is in the training gallery")
            require_hash(ROOT / previous["image_path"], previous["image_sha256"])
            baseline, candidates, evidence = shortlist(
                codes, weights[i], scores[i], gallery, features[2][i].numpy(),
            ) if previous["located"] else ([], [], {})
            if menu_identity(baseline) != menu_identity(previous["proposals"]["baseline"]):
                raise ValueError("Bad menu reconstruction")
            extra = recover(candidates, evidence, rule) if rule is not None else None
            output.append({key: previous[key] for key in ("role", "photo", "person", "image_sha256", "located")}
                          | {"baseline": baseline, "extra": extra})
    if len(output) != len(old):
        raise ValueError("Some frozen meals were not replayed")
    put(out / "predictions.json", output)
    put(out / "prediction_lock.json", {
        "selection_sha256": digest(out / "selection.json"), "predictions_sha256": digest(out / "predictions.json"),
        "historical_prediction_sha256": digest(old_path),
    })


def score(out):
    from prepare_dfood_single_dish_views import CHECKED_TABLE, allowed_table_rows

    choice = sealed_selection(out)
    lock = read(out / "prediction_lock.json")
    require_hash(out / "selection.json", lock["selection_sha256"])
    require_hash(out / "predictions.json", lock["predictions_sha256"])
    rows = read(out / "predictions.json")
    truth = {r["id"]: r for r in allowed_table_rows({r["photo"] for r in rows})}
    densities = measured_densities()
    report = {"hypothesis": choice["selected"], "diagnostic": choice["diagnostic"], "cohorts": {}}
    per_meal = []
    for role, (n, people, portions) in COHORTS.items():
        baseline, challenger = [], []
        for row in (r for r in rows if r["role"] == role):
            source = truth[row["photo"]]
            if source["patient_group"] != row["person"]:
                raise ValueError("Weighed participant differs from the prediction")
            actual = {r["food_id"]: r["grams"] for r in source["portions"]}
            proposed = row["baseline"]
            extra = row["extra"]
            outcome = "abstained" if extra is None else ("correct" if extra["food_id"] in actual else "incorrect")
            before = menu_errors(proposed, actual, densities, row["person"]) | {"located": row["located"]}
            after = menu_errors([*proposed, extra] if extra is not None else proposed, actual, densities, row["person"]) | {
                "located": row["located"],
            }
            baseline.append(before)
            challenger.append(after)
            per_meal.append({**row, "outcome": outcome,
                             "delta_g": after["all_grams"] - before["all_grams"],
                             "delta_energy": after["meal_error_kcal"] - before["meal_error_kcal"]})
        before, after = totals(baseline), totals(challenger)
        if (len(baseline), len({row["person"] for row in baseline}), before["portions"]) != (n, people, portions):
            raise ValueError("Frozen cohort counts differ")
        report["cohorts"][role] = {
            "baseline": before, "challenger": after, "gate": check(before, after),
            "paired_95": compare(baseline, challenger),
            "additions": dict(Counter(row["outcome"] for row in per_meal if row["role"] == role)),
        }
    report["eligible"] = choice["selected"] is not None and all(
        all(cohort["gate"].values()) for cohort in report["cohorts"].values()
    )
    put(out / "metrics.json", report)
    put(out / "per_meal.json", per_meal)
    put(out / "score_lock.json", {f"{name}_sha256": digest(out / f"{name}.json")
                                for name in ("prediction_lock", "metrics", "per_meal")}
        | {"weighed_source_sha256": digest(CHECKED_TABLE)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"select": select, "predict": predict, "score": score}[args.phase](args.output)
