"""Replay a participant's first one or two weighed same-dish portions against later meals."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/dfood_rice_personal_time_v1"
PROTOCOL_SHA = "c907521c59b6398a3c57c8ad846c38cbaf345d3fdb630c05a36f1f8fd80aebe7"
PHOTOS = ROOT / "data/processed/chinese_portions_v2/photos.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
PARTICIPANTS = SPLITS.parent / "split_audit.json"
COMPONENTS = ROOT / "runs/dfood_plate_fragment_audit_v1/source_components.json"
COMPONENT_AUDIT = COMPONENTS.parent / "component_audit.json"
RICE_MANIFEST = ROOT / "runs/dfood_weighed_masks_v1/global_component_filtered/accepted.jsonl"
RICE_FEATURES = ROOT / "runs/dfood_rice_masked_rgb_components_v1"
ROLES = ("train", "development")
KS = (1, 2)
BROAD_ARMS = ("population_g", "personal_g", "estimate_g")
RICE_ARMS = (*BROAD_ARMS, "area_exponent_one_g", "nearest_reference_g")
ROLE_ID = re.compile(rb'^\{"id": "(P[A-F0-9]+)",')
PHOTO_ID = re.compile(r'^    "id": "(\d{6})",\n$')


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def write_new(path, obj, *, lines=False):
    if lines:
        serialized = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in obj)
    else:
        serialized = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(serialized)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def index_components():
    components = load_json(COMPONENTS)
    source_index = {}
    for component, members in components.items():
        for image in members:
            if image in source_index:
                raise ValueError(f"Photo occurs in more than one connected component: {image}")
            source_index[image] = component
    audit = load_json(COMPONENT_AUDIT)
    if not audit["component_disjoint"] or audit["preview"] or not audit["higher_resolution_evidence"]:
        raise ValueError("Unverified foreground component graph")
    return components, source_index


def allowed_photos(wanted):
    """Decode only selected records from the pinned pretty-printed weighed source."""
    seen = set()
    with PHOTOS.open() as source:
        for line in source:
            if line != "  {\n":
                continue
            identifier = next(source)
            match = PHOTO_ID.fullmatch(identifier)
            if match is None:
                raise ValueError("Unexpected source photo layout")
            key = match[1]
            if key not in wanted:
                continue
            record = [line, identifier]
            for field in source:
                if field.rstrip("\n") in {"  },", "  }"}:
                    record.append("}")
                    break
                record.append(field)
            photo = json.loads("".join(record))
            if key in seen or photo["id"] != key:
                raise ValueError(f"Repeated or invalid source photo {key}")
            seen.add(key)
            yield photo
    if seen != wanted:
        raise ValueError(f"Missing {len(wanted - seen)} approved photo records")


def event(person, meal):
    match = re.fullmatch(r"(g\d+)-m(\d+)", meal)
    if not match or match[1] != person:
        raise ValueError(f"Invalid anonymized participant/meal mapping: {person} {meal}")
    return int(match[2])


def verify_disjoint(by_role):
    for field in ("person", "meal", "id", "component"):
        first = {row[field] for row in by_role["train"]}
        second = {row[field] for row in by_role["development"]}
        if first & second:
            raise ValueError(f"{field} overlaps between research fitting and development")
    for role, rows in by_role.items():
        keys = {(row["person"], row["meal"], row["food_id"]) for row in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate meal-dish records in {role}")
        if any(row["ordinal"] != event(row["person"], row["meal"]) for row in rows):
            raise ValueError(f"Unverified chronological ordinal in {role}")


def build_broader_cohort():
    splits = load_json(SPLITS)
    role_for_id = {key: role for role, ids in splits.items() for key in ids}
    if len(role_for_id) != sum(map(len, splits.values())):
        raise ValueError("Existing photo splits overlap")
    people = load_json(PARTICIPANTS)["participants"]
    role_for_person = {p: role for role, group in people.items() for p in group}
    if len(role_for_person) != sum(map(len, people.values())):
        raise ValueError("Existing participant splits overlap")
    meals = load_json(MEALS)
    components, source_index = index_components()
    selected = {}
    coverage = {role: Counter(source_role_photos=len(splits[role])) for role in ROLES}
    for role in ROLES:
        coverage[role]["outside_verified_foreground_corpus"] = sum(key not in source_index for key in splits[role])
    for component, members in components.items():
        candidates = defaultdict(list)
        member_roles = set()
        unknown_role = False
        for key in members:
            meal = meals.get(key)
            role = role_for_id.get(key)
            if meal:
                participant_role = role_for_person.get(meal.split("-")[0])
                if role and participant_role != role:
                    raise ValueError("Participant split disagrees with source photo split")
                role = participant_role
            if role:
                member_roles.add(role)
            else:
                unknown_role = True
            if key in role_for_id and role in ROLES:
                candidates[role].append(key)
        for role, members_in_role in candidates.items():
            tally = coverage[role]
            if member_roles - {role} or unknown_role:
                tally["reserved_cross_role_or_unassigned_component_photos"] += len(members_in_role)
                continue
            valid = [key for key in members_in_role if meals.get(key)]
            tally["invalid_date_photos"] += len(members_in_role) - len(valid)
            if valid:
                key = min(valid)
                selected[key] = (role, component)
                tally["same_component_redundant_photos"] += len(valid) - 1
                tally["selected_component_representatives"] += 1
    plates = {role: defaultdict(list) for role in ROLES}
    for photo in allowed_photos(set(selected)):
        key = photo["id"]
        role, component = selected[key]
        meal = meals[key]
        person = photo["patient_group"]
        ordinal = event(person, meal)
        if role_for_person[person] != role:
            raise ValueError("Photo group crossed source role")
        entries = {entry["food_id"]: entry["grams"] for entry in photo["portions"]}
        if len(entries) != len(photo["portions"]) or not all(np.isfinite(w) and w > 0 for w in entries.values()):
            raise ValueError(f"Invalid official portions in {key}")
        if abs(sum(entries.values()) - photo["grams"]) > .001:
            raise ValueError(f"Portions disagree with source total in {key}")
        plates[role][meal].append((key, component, person, ordinal, entries))
    rows = {}
    for role, meal_plates in plates.items():
        result = []
        for meal, captures in sorted(meal_plates.items()):
            key, component, person, ordinal, entries = min(captures, key=lambda rec: (-len(rec[4]), rec[0]))
            for food, grams in sorted(entries.items()):
                result.append({"id": key, "component": component, "person": person, "meal": meal,
                               "ordinal": ordinal, "food_id": food, "grams": grams})
        rows[role] = result
        coverage[role].update({"selected_meals": len(meal_plates), "meal_dishes": len(result),
                               "additional_captures_same_meal": sum(len(c) - 1 for c in meal_plates.values()),
                               "people": len({r["person"] for r in result}), "foods": len({r["food_id"] for r in result})})
        tally = coverage[role]
        accounted = sum(tally[key] for key in (
            "outside_verified_foreground_corpus", "reserved_cross_role_or_unassigned_component_photos",
            "invalid_date_photos", "same_component_redundant_photos", "selected_component_representatives"))
        if accounted != tally["source_role_photos"]:
            raise ValueError("Coverage accounting does not cover every role photo")
    verify_disjoint(rows)
    return rows, coverage


def build_rice_cohort():
    sources = {}
    for role in ROLES:
        with np.load(RICE_FEATURES / f"{role}_features.npz") as data:
            for key, geom, vector in zip(data["ids"], data["geometry"], data["embedding"], strict=True):
                if key in sources:
                    raise ValueError("Overlapping rice feature IDs")
                sources[str(key)] = (role, float(geom[0]), vector.astype(float).tolist())
    _, component_for = index_components()
    result = {role: [] for role in ROLES}
    with RICE_MANIFEST.open("rb") as source:
        for line in source:
            prefix = ROLE_ID.match(line)
            if prefix is None:
                raise ValueError("Unexpected manifest layout")
            key = prefix[1].decode()
            if key not in sources:
                continue
            row = json.loads(line)
            role, log_area, embedding = sources[key]
            if role != row["role"] or row["food_id"] not in (0, 15):
                raise ValueError("Dish or role inconsistent with frozen feature source")
            result[role].append({"id": key, "photo": row["nutr"], "component": component_for[row["nutr"]],
                                 "person": row["group"], "meal": row["meal"], "ordinal": event(row["group"], row["meal"]),
                                 "food_id": row["food_id"], "grams": row["grams"], "log_area": log_area, "embedding": embedding})
    if sum(map(len, result.values())) != len(sources):
        raise ValueError("Role-specific feature files and source do not match")
    verify_disjoint(result)
    return result


def build(dest):
    broader, coverage = build_broader_cohort()
    rice = build_rice_cohort()
    for role in ROLES:
        write_new(dest / f"cohort_{role}.jsonl", broader[role], lines=True)
        write_new(dest / f"rice_{role}.jsonl", rice[role], lines=True)
    paths = [SPLITS, PARTICIPANTS, MEALS, COMPONENTS, COMPONENT_AUDIT,
             RICE_FEATURES / "train_features.npz", RICE_FEATURES / "development_features.npz"]
    write_new(dest / "cohort_receipt.json", {
        "protocol_sha256": PROTOCOL_SHA, "photo_file_sha256_from_source_audit": load_json(MEALS.parent / "source.json")["photos_sha256"],
        "rice_manifest_sha256_from_source_audit": load_json(RICE_MANIFEST.parent / "overlap_audit.json")["manifest_sha256"],
        "source_metadata_hashes": {p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths},
        "role_artifact_hashes": {p.name: file_digest(p) for p in sorted(dest.glob("*.jsonl"))},
        "broader": coverage, "rice_valid_geometry": {s: len(v) for s, v in rice.items()},
        "source_labels_decoded": ["train", "development"],
    })


def supported_priors(rows, *, min_meals, min_people):
    by_food = defaultdict(list)
    for row in rows:
        by_food[row["food_id"]].append(row)
    result = {}
    for food, group in by_food.items():
        people = len({row["person"] for row in group})
        if len(group) >= min_meals and people >= min_people:
            result[food] = {"median_g": median(row["grams"] for row in group), "meals": len(group), "people": people}
    return result


def series(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["person"], row["food_id"]].append(row)
    for group in grouped.values():
        group.sort(key=lambda row: row["ordinal"])
        if len({r["ordinal"] for r in group}) != len(group):
            raise ValueError("More than one capture of the same food at a recorded meal")
    return grouped


def fixed_history(rows, k, priors):
    for (_, food), meals in sorted(series(rows).items()):
        if food not in priors or len(meals) <= k:
            continue
        refs = meals[:k]
        for row in meals[k:]:
            if max(r["ordinal"] for r in refs) >= row["ordinal"]:
                raise ValueError("A reference weight is not from a strictly earlier meal")
            if any(r["component"] == row["component"] for r in refs):
                raise ValueError("Source foreground is shared by a reference and query")
            yield row, refs


def predictions(rows, k, priors, *, alpha=None, slope=None):
    results = []
    for row, refs in fixed_history(rows, k, priors):
        pop = priors[row["food_id"]]["median_g"]
        personal = mean(r["grams"] for r in refs)
        record = {name: row[name] for name in ("id", "component", "person", "meal", "ordinal", "food_id", "grams")}
        record.update(k=k, ref_ids=[r["id"] for r in refs], ref_meals=[r["meal"] for r in refs],
                      ref_grams=[r["grams"] for r in refs], population_g=pop, personal_g=personal)
        if slope is None:
            record["estimate_g"] = (1 - alpha) * pop + alpha * personal
        else:
            delta = np.array([row["log_area"] - ref["log_area"] for ref in refs])
            measured = np.array(record["ref_grams"])
            record["estimate_g"] = float(np.mean(measured * np.exp(slope * delta)))
            record["area_exponent_one_g"] = float(np.mean(measured * np.exp(delta)))
            query = np.asarray(row["embedding"])
            vectors = np.array([r["embedding"] for r in refs])
            cosine = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
            record["nearest_reference_g"] = float(measured[np.argmax(cosine)])
        results.append(record)
    return results


def fit_history_weight(rows, k):
    """Optimize participant-balanced absolute error with out-of-person population medians."""
    people = sorted({r["person"] for r in rows})
    ratios, weights = [], []
    participants = training_queries = 0
    for person in people:
        others = [r for r in rows if r["person"] != person]
        priors = supported_priors(others, min_meals=8, min_people=3)
        cases = list(fixed_history([r for r in rows if r["person"] == person], k, priors))
        if cases:
            participants += 1
        training_queries += len(cases)
        for row, refs in cases:
            pop = priors[row["food_id"]]["median_g"]
            offset = mean(ref["grams"] for ref in refs) - pop
            if offset:
                ratios.append((row["grams"] - pop) / offset)
                weights.append(abs(offset) / len(cases))
    if not weights:
        return {"alpha": 0., "weighted_pairs": 0, "training_queries": training_queries, "training_people": participants}
    order = np.argsort(ratios, kind="stable")
    weights = np.asarray(weights)[order]
    index = np.searchsorted(np.cumsum(weights), weights.sum() / 2)
    alpha = float(np.clip(np.array(ratios)[order[index]], 0, 1))
    return {"alpha": alpha, "weighted_pairs": len(ratios), "training_queries": training_queries, "training_people": participants}


def fit_rice_slope(rows):
    x, y = [], []
    for group in series(rows).values():
        for earlier, later in combinations(group, 2):
            x.append(later["log_area"] - earlier["log_area"])
            y.append(np.log(later["grams"] / earlier["grams"]))
    x = np.asarray(x)
    return {"slope": float(np.clip((x @ y) / (1. + x @ x), 0., 1.5)), "within_person_train_pairs": len(x)}


def check_inputs(dest):
    receipt = load_json(dest / "cohort_receipt.json")
    if any(file_digest(dest / path) != receipt["role_artifact_hashes"][path] for path in receipt["role_artifact_hashes"]):
        raise ValueError("Role-restricted data changed")


def train(dest):
    check_inputs(dest)
    broad = read_lines(dest / "cohort_train.jsonl")
    rice = read_lines(dest / "rice_train.jsonl")
    fit = {"protocol_sha256": PROTOCOL_SHA, "implementation_sha256": file_digest(Path(__file__)),
           "broader": {"priors": supported_priors(broad, min_meals=8, min_people=3),
                       "k_fits": {k: fit_history_weight(broad, k) for k in KS}},
           "rice": {"priors": supported_priors(rice, min_meals=1, min_people=1), **fit_rice_slope(rice)}}
    write_new(dest / "fit.json", fit)


def counts(rows):
    return {"meal_dishes": len(rows), "meals": len({r["meal"] for r in rows}), "people": len({r["person"] for r in rows}),
            "foods": len({r["food_id"] for r in rows})}


def metrics(rows, arms):
    if not rows:
        return {}
    by_person = defaultdict(list)
    for row in rows:
        by_person[row["person"]].append(row)
    summary = {}
    for arm in arms:
        errors = [abs(r[arm] - r["grams"]) for r in rows]
        summary[arm] = {"mae_g": mean(errors), "median_ae_g": median(errors), "p90_ae_g": float(np.quantile(errors, .9)),
                        "participant_mae_g": mean(mean(abs(r[arm] - r["grams"]) for r in cluster)
                                                   for cluster in by_person.values())}
    return summary


def cluster_intervals(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["person"]].append(row)
    if len(groups) < 2:
        return None
    samples = list(groups.values())
    sampler = np.random.default_rng(20261123)
    resamples = sampler.integers(0, len(samples), size=(2000, len(samples)))
    n = np.array([len(cluster) for cluster in samples])
    intervals = {}
    for baseline in ("population_g", "personal_g"):
        differences = np.array([sum(abs(r["estimate_g"] - r["grams"]) - abs(r[baseline] - r["grams"])
                                    for r in cluster) for cluster in samples])
        ordinary = differences[resamples].sum(axis=1) / n[resamples].sum(axis=1)
        balanced = (differences / n)[resamples].mean(axis=1)
        intervals[baseline] = {"mae_difference_g_95": np.quantile(ordinary, [.025, .975]).tolist(),
                               "participant_mae_difference_g_95": np.quantile(balanced, [.025, .975]).tolist()}
    return intervals


def breakdown(rows, arms, field):
    subsets = defaultdict(list)
    for row in rows:
        subsets[row[field]].append(row)
    return {str(key): {**counts(group), "metrics": metrics(group, arms)} for key, group in sorted(subsets.items())}


def score_scenario(source, scored, priors, k, *, rice):
    arms = RICE_ARMS if rice else BROAD_ARMS
    covered = [r for r in source if r["food_id"] in priors]
    cold = sum(min(k, len(group)) for group in series(covered).values())
    if len(scored) + cold != len(covered):
        raise ValueError("Cold-start and covered query accounting disagree")
    quality = metrics(scored, arms)
    min_meals, min_people = (20, 5) if rice else (30, 8)
    enough = counts(scored)["meals"] >= min_meals and counts(scored)["people"] >= min_people
    lower = bool(quality) and all(quality["estimate_g"][stat] <= .95 * quality[baseline][stat]
                                  for stat in ("mae_g", "participant_mae_g") for baseline in ("population_g", "personal_g"))
    return {"input": counts(source), "covered_food_records": counts(covered), "unsupported_food_records": len(source) - len(covered),
            "cold_start_meal_dishes": cold, "future_queries": counts(scored), "metrics": quality,
            "enough_independent_support": enough, "passes_effect_gate": lower, "passes_development_gate": enough and lower,
            "cluster_bootstrap_candidate_minus_baseline": cluster_intervals(scored),
            "per_food": breakdown(scored, arms, "food_id"), "per_participant": breakdown(scored, arms, "person")}


def score(dest):
    check_inputs(dest)
    fit = load_json(dest / "fit.json")
    if fit["implementation_sha256"] != file_digest(Path(__file__)) or fit["protocol_sha256"] != PROTOCOL_SHA:
        raise ValueError("Implementation or protocol changed after training")
    for scope in ("rice", "broader"):
        model = fit[scope]
        priors = {int(key): value for key, value in model["priors"].items()}
        name = "rice" if scope == "rice" else "cohort"
        source = read_lines(dest / f"{name}_development.jsonl")
        records, by_k = [], {}
        for k in KS:
            settings = {"slope": model["slope"]} if scope == "rice" else {"alpha": model["k_fits"][str(k)]["alpha"]}
            scored = predictions(source, k, priors, **settings)
            by_k[k] = score_scenario(source, scored, priors, k, rice=scope == "rice")
            records.extend(scored)
        write_new(dest / f"{scope}_predictions.jsonl", records, lines=True)
        write_new(dest / f"{scope}_result.json", {"development_only": True, "scenarios": by_k, "fit_sha256": file_digest(dest / "fit.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "train", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if file_digest(args.output / "protocol.json") != PROTOCOL_SHA:
        raise ValueError("The frozen protocol is missing or has changed")
    {"build": build, "train": train, "score": score}[args.stage](args.output)
