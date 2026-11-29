"""Compare six nested unweighted DFood fits on fixed development and calibration photos."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file, save_file
import torch

import run_dfood_energy_public as study
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo


ROOT = study.ROOT
DATA = ROOT / "data/processed/dfood_energy_public_737"
CONTROL_DATA = ROOT / "data/processed/dfood_energy_public_676"
CONTROL_RUN = ROOT / "runs/dfood_energy_public_676"
OUTPUT = ROOT / "runs/dfood_learning_curve_v1"
ROLES = ("development", "calibration")
SIZES = (80, 160, 260, 340, 418, 479)
MAX_MEALS = SIZES[-1]
MODES = ("native", f"fixed{MAX_MEALS}")


def training_and_queries(dataset):
    cohorts = study.load_dataset(dataset)
    queries = [row for role in ROLES for row in cohorts[role]]
    return cohorts["train"], queries


def forecast_identity(row):
    return {key: row[key] for key in ("role", "photo", "meal", "image_sha256")} | {
        "person": row["group"], "image_path": row["path"],
    }


def control_source():
    evaluation = CONTROL_RUN / "evaluation"
    spec = read(CONTROL_RUN / "model.json")
    if (spec["inputs_sha256"] != {str(path): digest(path) for path in study.protocol_files(CONTROL_DATA)}
            or any(digest(CONTROL_RUN / name) != sha for name, sha in spec["assets_sha256"].items())
            or (spec["seed"], spec["threshold"], spec["region_epochs"], spec["set_epochs"])
            != (study.SEED, study.THRESHOLD, study.REGION_EPOCHS, study.SET_EPOCHS)):
        raise ValueError("Original 418-meal model provenance changed")
    protocol = evaluation / "protocol.json"
    lock_path = evaluation / "prediction_lock.json"
    predictions = evaluation / "predictions.json"
    previous = read(lock_path)
    score_lock = evaluation / "score_lock.json"
    if (digest(protocol) != previous["protocol_sha256"] or digest(predictions) != previous["predictions_sha256"]
            or digest(lock_path) != read(score_lock)["prediction_lock_sha256"]
            or read(protocol)["provenance"]["model_sha256"] != digest(CONTROL_RUN / "model.json")):
        raise ValueError("Original 418-meal evaluation lock changed")
    return predictions, score_lock


def freeze(dataset, output):
    train, queries = training_and_queries(dataset)
    reference, old_queries = training_and_queries(CONTROL_DATA)
    if len(train) != MAX_MEALS or len(reference) != 418 or queries != old_queries:
        raise ValueError(f"Expected {MAX_MEALS} nested training rows and the same original evaluation rows in order")
    predictions, score_lock = control_source()
    reference_keys = {row["photo"] for row in reference}
    nested_keys = {row["photo"] for row in train[:418]}
    if len(read(predictions)) != len(queries):
        raise ValueError("The locked 418-meal predictions have the wrong size")

    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "scope": "Six predeclared training prefixes ordered by the official manifest's participant round-robin. "
                 "Same frozen DINOv2 inputs, unweighted RegionBags/SetDishHead ensemble, seed and 0.50 "
                 "threshold. Each prefix is reported with its own same-dish gallery and again with references "
                 f"from all {MAX_MEALS} training meals restricted to the head's trained label IDs. Predictions for "
                 "all arms are sealed before reading the assessment scale records. No model selection and "
                 "no heldout features, forecasts, or scoring. Single seed; report each cohort separately.",
        "sizes": SIZES, "modes": MODES, "seed": study.SEED, "threshold": study.THRESHOLD,
        "training_capacity": {"requested": 500, "eligible": MAX_MEALS,
                              "reason": "Official train-role representatives exhausted with the original 89/69/100 other roles."},
        "train_photo_ids_in_order": [row["photo"] for row in train],
        "queries": [forecast_identity(row) for row in queries],
        "control_418": {
            "same_training_rows_in_order": train[:418] == reference,
            "shared_photos": len(reference_keys & nested_keys),
            "training_photos_only_in_curve": sorted(nested_keys - reference_keys),
            "training_photos_only_in_control": sorted(reference_keys - nested_keys),
        },
        "sha256": {str(path): digest(path) for path in (
            Path(__file__), *study.protocol_files(dataset), CONTROL_DATA / "manifest.json",
            ROOT / "scripts/prepare_dfood_energy_public.py", ROOT / "scripts/score_dfood_energy_loss.py",
            ROOT / "scripts/score_dfood_set_prediction_heldout.py",
            *[study.ENCODER / name for name in study.ENCODER_HASHES], predictions,
            predictions.with_name("prediction_lock.json"), score_lock,
            CONTROL_RUN / "model.json", CONTROL_RUN / "baseline.safetensors", CONTROL_RUN / "region.safetensors",
            CONTROL_RUN / "gallery.npz",
        )},
    })
    print(f"Locked {len(queries)} query identities before fitting. 418-meal overlap: {len(reference_keys & nested_keys)}/418",
          flush=True)


def locked_protocol(output):
    protocol = read(output / "protocol.json")
    if any(digest(Path(path)) != sha for path, sha in protocol["sha256"].items()):
        raise ValueError("An input to the nested learning-curve protocol changed")
    return protocol


def cached_features(output, train, queries):
    path = output / "features.npz"
    receipt_path = output / "features_lock.json"
    names = np.asarray([row["photo"] for row in train + queries])
    protocol_sha = digest(output / "protocol.json")
    if not path.exists():
        # Preserve the original final two-image batch at position 418 in the expanding cache.
        blocks = [study.encode(rows, "cpu") for rows in (train[:418], train[418:], queries)]
        arrays = [torch.cat(parts, dim=0).numpy() for parts in zip(*blocks, strict=True)]
        with path.open("xb") as archive:
            np.savez_compressed(archive, photo=names, regions=arrays[0], mask=arrays[1], whole=arrays[2])
        write_new(receipt_path, {"features_sha256": digest(path), "protocol_sha256": protocol_sha})
    if read(receipt_path) != {"features_sha256": digest(path), "protocol_sha256": protocol_sha}:
        raise ValueError("Frozen feature cache changed")
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["photo"], names):
            raise ValueError("Feature order differs from the locked photo order")
        features = tuple(torch.from_numpy(archive[name]) for name in ("regions", "mask", "whole"))
    return (tuple(x[:len(train)] for x in features), tuple(x[len(train):] for x in features))


def arms():
    return [f"{size}_{mode}" for size in SIZES for mode in MODES]


def proposals(codes, scores, mass):
    return [
        [{"food_id": codes[j], "score": float(values[j]), "estimated_g": float(weights[j])}
         for j in np.argsort(-values, kind="stable") if values[j] >= study.THRESHOLD and weights[j] > 0]
        for values, weights in zip(scores, mass, strict=True)
    ]


def compare_control(projections, files, features, people, grams, queries, control):
    expected = read(CONTROL_RUN / "evaluation/predictions.json")
    old_rows = [forecast_identity(row) for row in queries]
    if old_rows != [{key: row[key] for key in old_rows[0]} for row in expected]:
        raise ValueError("Query identities differ from the original 418-meal predictions")
    expected = [r["proposals"]["baseline"] for r in expected]
    found = projections["418_native"]

    def public_identity(p):
        return [(x["food_id"], x["estimated_g"]) for x in p]

    matches = sum(public_identity(before) == public_identity(after)
                  for before, after in zip(expected, found, strict=True))
    ratings_equal = sum(before == after for before, after in zip(expected, found, strict=True))
    differences = []
    for before, after in zip(expected, found, strict=True):
        prior = {item["food_id"]: item["score"] for item in before}
        differences.extend(abs(prior[item["food_id"]] - item["score"]) for item in after if item["food_id"] in prior)
    checks = {}
    for name, path in files.items():
        current = load_file(str(path))
        old = load_file(str(CONTROL_RUN / f"{name}.safetensors"))
        checks[name] = (current.keys() == old.keys() and
                        all(torch.equal(current[key], old[key]) for key in current))
    with np.load(CONTROL_RUN / "gallery.npz", allow_pickle=False) as gallery:
        gallery_matches = all(np.array_equal(gallery[key], expected) for key, expected in (
            ("vectors", features[-1][:418].numpy()), ("grams", grams[:418]), ("people", people[:418])))
    return control | {"matched_names_and_grams": matches, "matched_full_scored_proposals": ratings_equal,
                      "evaluated_queries": len(queries), "head_tensors_bit_exact": checks,
                      "gallery_vectors_grams_people_exact": gallery_matches,
                      "max_score_delta_on_matching_food_ids": max(differences, default=None)}


def fit_predict(dataset, output):
    protocol = locked_protocol(output)
    train, queries = training_and_queries(dataset)
    if (protocol["train_photo_ids_in_order"] != [row["photo"] for row in train] or
            protocol["queries"] != [forecast_identity(row) for row in queries]):
        raise ValueError("The frozen query or training order changed")
    codes, grams = study.load_training_truth(dataset, train)
    people = np.asarray([row["group"] for row in train])
    menu = {row["id"]: row["kcal_per_100g"] for row in read(dataset / "menu.json")}
    density = np.asarray([menu[code] for code in codes])
    train_features, query_features = cached_features(output, train, queries)
    by_size, training_details, fixed_mass = {}, {}, None
    for size in SIZES:
        included = np.flatnonzero(np.any(grams[:size] > 0, axis=0))
        active_codes = [codes[i] for i in included]
        portion_db = grams[:size, included]
        features = tuple(x[:size] for x in train_features)
        heads, _ = study.fit_heads(features, portion_db, people[:size], np.arange(size), density[included])
        scores, mass = study.infer(heads, query_features, features[-1].numpy(), portion_db, people[:size])
        if size == MAX_MEALS:
            fixed_mass = mass
        by_size[size] = (included, active_codes, scores["baseline"], mass)
        files = {}
        for name in ("region", "baseline"):
            path = output / f"{size}_{name}.safetensors"
            if path.exists():
                raise FileExistsError(f"Use a fresh output when retrying model fitting: {path}")
            save_file(heads[name].state_dict(), str(path))
            files[name] = path
        training_details[size] = {"participants": len(set(people[:size])), "labels": active_codes,
                                  "weighed_portions": int(np.count_nonzero(portion_db)),
                                  "models": {path.name: digest(path) for path in files.values()}}
        print(f"Fitted and predicted {size} meals, {len(active_codes)} labels", flush=True)
    projections = {
        f"{size}_{mode}": proposals(active, scores, native if mode == "native" else fixed_mass[:, indices])
        for size, (indices, active, scores, native) in by_size.items() for mode in MODES
    }
    control = compare_control(
        projections, {name: output / f"418_{name}.safetensors" for name in ("region", "baseline")},
        train_features, people, grams[:, by_size[418][0]], queries, protocol["control_418"],
    )
    write_new(output / "training.json", {"prefixes": training_details, "control_418": control})
    rows = [forecast_identity(row) | {"proposals": {name: results[i] for name, results in projections.items()}}
            for i, row in enumerate(queries)]
    write_new(output / "predictions.json", rows)
    write_new(output / "prediction_lock.json", {
        "protocol_sha256": digest(output / "protocol.json"), "predictions_sha256": digest(output / "predictions.json"),
        "training_sha256": digest(output / "training.json"), "features_lock_sha256": digest(output / "features_lock.json"),
    })
    print(f"Sealed 12 arms; 418-meal prediction control matched {control['matched_names_and_grams']}/{len(queries)}",
          flush=True)


def score(dataset, output):
    protocol = locked_protocol(output)
    fields = {"protocol_sha256": "protocol.json", "predictions_sha256": "predictions.json",
              "training_sha256": "training.json", "features_lock_sha256": "features_lock.json"}
    lock = read(output / "prediction_lock.json")
    if lock != {field: digest(output / name) for field, name in fields.items()}:
        raise ValueError("Predictions or training receipt changed after sealing")
    training = read(output / "training.json")
    if (any(digest(output / name) != sha for prefix in training["prefixes"].values()
            for name, sha in prefix["models"].items())
            or digest(output / "features.npz") != read(output / "features_lock.json")["features_sha256"]):
        raise ValueError("A model or feature cache changed after sealing")
    forecasts = read(output / "predictions.json")
    if [{key: row[key] for key in protocol["queries"][0]} for row in forecasts] != protocol["queries"]:
        raise ValueError("Forecast identities differ from the protocol")
    for row in forecasts:
        if digest(ROOT / row["image_path"]) != row["image_sha256"] or set(row["proposals"]) != set(arms()):
            raise ValueError("Forecasts do not contain all arms for the same frozen photos")
    menu = read(dataset / "menu.json")
    truth, density, sha = weighed_references({"truth": str(dataset / "evaluation_truth.json")}, forecasts, menu)
    if sha != read(CONTROL_RUN / "evaluation/score_lock.json")["truth_sha256"]:
        raise ValueError("The expanded evaluation uses different weighed references")
    scored = {role: [] for role in ROLES}
    for row in forecasts:
        scored[row["role"]].append(row | {
            "errors": {arm: evaluate_photo(truth[row["photo"]], guess, density)
                       for arm, guess in row["proposals"].items()}
        })
    results = {}
    for role, rows in scored.items():
        metrics, comparisons = {}, {}
        pairs = [(f"{n}_native", f"{n}_{MODES[1]}") for n in SIZES]
        pairs += [(f"{a}_{mode}", f"{b}_{mode}") for mode in MODES for a, b in zip(SIZES, SIZES[1:])]
        pairs += [(f"{SIZES[0]}_{mode}", f"{MAX_MEALS}_{mode}") for mode in MODES]
        for first, second in pairs:
            report = summarize_cohort([row | {"errors": {"baseline": row["errors"][first],
                                                          "energy_weighted": row["errors"][second]}} for row in rows])
            metrics[first], metrics[second] = report["metrics"]["baseline"], report["metrics"]["energy_weighted"]
            comparisons[f"{second}_minus_{first}"] = report["paired_weighted_minus_baseline_95"]
        results[role] = {"participants": report["people"], "meals": len(rows), "metrics": metrics,
                         "participant_paired_differences_95": comparisons}
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["role", "photo", "person", "meal", "training_meals", "gallery",
                                                    *COLUMNS])
        writer.writeheader()
        for rows in scored.values():
            for row in rows:
                identity = {field: row[field] for field in ("role", "photo", "person", "meal")}
                for size in SIZES:
                    for mode in MODES:
                        writer.writerow(identity | {"training_meals": size, "gallery": mode}
                                        | row["errors"][f"{size}_{mode}"])
    write_new(output / "metrics.json", {"results": results, "scores_sha256": lock["predictions_sha256"],
                                       "reference_sha256": sha, "control_418": training["control_418"]})
    write_new(output / "score_lock.json", {"metrics_sha256": digest(output / "metrics.json"),
                                          "per_meal_sha256": digest(output / "per_meal.csv"),
                                          "prediction_lock_sha256": digest(output / "prediction_lock.json")})
    print(f"Scored {len(forecasts)} frozen development/calibration photos across 12 arms", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "predict", "score"))
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "predict": fit_predict, "score": score}[args.stage](args.dataset.resolve(), args.output.resolve())
