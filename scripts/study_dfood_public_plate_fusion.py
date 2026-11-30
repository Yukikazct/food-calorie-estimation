"""Check fixed-mass plate/full-image score fusion using public DFood training folds."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from extract_dfood_public_plate_features import load_features, load_receipt
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
from study_dfood_independent_dishes import counts, measure
from study_dfood_public_plate_crop import BASE, DATA, OUTPUT as CROP_STUDY, ROLES, load_heads, locked as locked_crop


ROOT = study.ROOT
OUTPUT = ROOT / "runs/dfood_public_plate_fusion_v1"
ALPHAS = (.50, .75, .90)
THRESHOLD = .50
ARMS = ("crop_only", "fusion")


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def freeze(out):
    cache = locked_crop(CROP_STUDY)
    baseline_path, crop_path = BASE / "model.json", CROP_STUDY / "candidate/model.json"
    baseline, crop = read(baseline_path), read(crop_path)
    inputs = {str(path): digest(path) for path in study.protocol_files(DATA)}
    if (baseline["inputs_sha256"] != inputs or baseline["codes"] != crop["codes"]
            or baseline["threshold"] != THRESHOLD or baseline["train_meals"] != 418
            or crop["train_meals"] != baseline["train_meals"] or crop["features"] != load_receipt(cache)):
        raise ValueError("The original full-RGB and crop models must use the frozen 418-meal cohort")
    for name in ("region.safetensors", "baseline.safetensors", "gallery.npz"):
        require_digest(BASE / name, baseline["assets_sha256"][name])
    for name in ("region.safetensors", "baseline.safetensors"):
        require_digest(crop_path.parent / name, crop["heads_sha256"][name])
    require_digest(CROP_STUDY / "protocol.json", crop["protocol_sha256"])
    crop_score_lock_path = CROP_STUDY / "score_lock.json"
    crop_score_lock = read(crop_score_lock_path)
    crop_prediction_lock_path = CROP_STUDY / "prediction_lock.json"
    require_digest(crop_prediction_lock_path, crop_score_lock["prediction_lock_sha256"])
    prior = read(crop_prediction_lock_path)
    require_digest(crop_path, prior["candidate_sha256"])
    require_digest(CROP_STUDY / "predictions.json", prior["predictions_sha256"])
    full_score_lock = BASE / "evaluation/score_lock.json"
    reference = DATA / "evaluation_truth.json"
    require_digest(reference, read(full_score_lock)["truth_sha256"])
    extras = (
        Path(__file__), ROOT / "scripts/study_dfood_independent_dishes.py",
        ROOT / "scripts/extract_dfood_public_plate_features.py", ROOT / "scripts/score_dfood_energy_loss.py",
        ROOT / "scripts/score_dfood_set_prediction_heldout.py", ROOT / "scripts/study_dfood_public_plate_crop.py",
        baseline_path, crop_path, cache / "receipt.json", cache / "protocol.json", full_score_lock,
        crop_score_lock_path, crop_prediction_lock_path, CROP_STUDY / "predictions.json",
        reference, BASE / "gallery.npz", BASE / "region.safetensors", BASE / "baseline.safetensors",
        crop_path.parent / "region.safetensors", crop_path.parent / "baseline.safetensors",
    )
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "protocol.json", {
        "scope": "Fit two unweighted region/set models per fold using the frozen training images only. "
                 "Use 89 development and 69 calibration cases descriptively only if a fixed alpha qualifies. "
                 "This study does not infer or score the known 100-meal holdout.",
        "folds": "By-volume ordered participant groups, assigned round robin to four fitting folds.",
        "mass": "Both arms use the same full-RGB DINOv2 features for mass lookup in the other three "
                "training folds. Development and calibration use the frozen full 418-meal gallery.",
        "candidate": "Crop score times crop alpha plus full-RGB score times one minus crop alpha.",
        "selection": "Use the same 0.50 reporting threshold in both arms. Qualify only if pooled training "
                     "folds lower meal kcal MAE and neither increase inclusive grams nor missed dishes. "
                     "Rank qualifying alphas by kcal, inclusive grams, misses and prespecified alpha order.",
        "threshold": THRESHOLD, "alphas": ALPHAS, "cache": str(cache),
        "inputs_sha256": inputs | {str(path): digest(path) for path in extras},
    })


def locked(out):
    protocol_path = out / "protocol.json"
    protocol = read(protocol_path)
    for path, expected in protocol["inputs_sha256"].items():
        require_digest(Path(path), expected)
    return protocol, digest(protocol_path)


@torch.inference_mode()
def crop_scores(heads, features):
    return ((heads["region"](*features).sigmoid() + heads["baseline"].probabilities(*features)) * .5).numpy()


def blend(crop, full, alpha):
    return alpha * crop + (1 - alpha) * full


def train_folds(out):
    if (out / "selection.json").exists():
        raise ValueError("The fixed study was already fitted")
    protocol, protocol_sha = locked(out)
    rows = study.load_dataset(DATA)["train"]
    codes, grams = study.load_training_truth(DATA, rows)
    people = np.asarray([row["group"] for row in rows])
    density_by_code = {row["id"]: row["kcal_per_100g"] for row in read(DATA / "menu.json")}
    density = np.asarray([density_by_code[code] for code in codes])
    full, crop = study.encode(rows, "cpu"), load_features(DATA, Path(protocol["cache"]), ("train",))
    if codes != read(BASE / "model.json")["codes"] or len(full[0]) != len(crop[0]):
        raise ValueError("Training input does not match both frozen checkpoints")
    groups = sorted(set(people), key=lambda person: (-int(np.count_nonzero(people == person)), person))
    crop_counts, fusion_counts = np.zeros(4), {alpha: np.zeros(4) for alpha in ALPHAS}
    by_fold = []
    for index in range(4):
        outer_groups = groups[index::4]
        test_mask = np.isin(people, outer_groups)
        fit, query = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
        full_model, _ = study.fit_heads(full, grams, people, fit, density)
        crop_model, _ = study.fit_heads(crop, grams, people, fit, density)
        full_logits, mass = study.infer(full_model, tuple(item[query] for item in full),
                                        full[-1][fit].numpy(), grams[fit], people[fit])
        native = crop_scores(crop_model, tuple(item[query] for item in crop))
        truth = grams[query]
        portions = int(np.count_nonzero(truth))
        reference = counts(native, mass, truth, density, THRESHOLD)
        crop_counts += reference
        alternatives = {}
        for alpha in ALPHAS:
            result = counts(blend(native, full_logits["baseline"], alpha), mass, truth, density, THRESHOLD)
            fusion_counts[alpha] += result
            alternatives[str(alpha)] = measure(result, len(query), portions)
        by_fold.append({"meals": len(query), "portions": portions, "participants": len(outer_groups),
                        "crop_only": measure(reference, len(query), portions), "fusion": alternatives})
        print(f"Finished participant training fold {index + 1}/4", flush=True)
    qualified = [alpha for alpha in ALPHAS if fusion_counts[alpha][0] < crop_counts[0]
                 and all(fusion_counts[alpha][i] <= crop_counts[i] for i in (1, 2))]
    selected = min(qualified, key=lambda alpha: tuple(fusion_counts[alpha][:3])) if qualified else None
    portions = int(np.count_nonzero(grams))
    write_new(out / "selection.json", {
        "protocol_sha256": protocol_sha, "meals": len(rows), "portions": portions,
        "participants": len(groups), "folds": by_fold, "selected_crop_alpha": selected,
        "crop_only": measure(crop_counts, len(rows), portions),
        "fusion": {str(alpha): measure(result, len(rows), portions) | {"eligible": alpha in qualified}
                   for alpha, result in fusion_counts.items()},
    })
    print(f"Selected crop alpha: {selected}", flush=True)
    return selected


def previous_forecasts():
    return {row["photo"]: row for row in read(CROP_STUDY / "predictions.json")}


def predict(out):
    if (out / "prediction_lock.json").exists():
        raise ValueError("Descriptive probabilities were already frozen")
    protocol, protocol_sha = locked(out)
    selection = read(out / "selection.json")
    alpha = selection["selected_crop_alpha"]
    if (alpha not in ALPHAS or selection["protocol_sha256"] != protocol_sha
            or not selection["fusion"][str(alpha)]["eligible"]):
        raise ValueError("Only a prespecified alpha passing in training folds can be described")
    cohorts = study.load_dataset(DATA)
    rows = [row for role in ROLES for row in cohorts[role]]
    base = read(BASE / "model.json")
    codes = base["codes"]
    heads = load_heads(BASE, len(codes))
    heads["energy_weighted"] = heads["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["group"] for row in rows}:
            raise ValueError("A descriptive participant occurs in the weighed reference gallery")
        full, mass = study.infer(heads, study.encode(rows, "cpu"), gallery["vectors"], gallery["grams"],
                                 gallery["people"])
    native = crop_scores(load_heads(CROP_STUDY / "candidate", len(codes)),
                         load_features(DATA, Path(protocol["cache"]), ROLES))
    revised = blend(native, full["baseline"], alpha)
    prior = previous_forecasts()
    forecasts = []
    for i, row in enumerate(rows):
        proposals = {}
        for arm, scores in ((ARMS[0], native[i]), (ARMS[1], revised[i])):
            proposals[arm] = [{"food_id": codes[j], "estimated_g": float(mass[i, j])}
                              for j in np.argsort(-scores, kind="stable") if scores[j] >= THRESHOLD and mass[i, j] > 0]
        original = prior[row["photo"]]
        identity = row["role"], row["group"], row["meal"], row["image_sha256"]
        if (identity != tuple(original[k] for k in ("role", "person", "meal", "image_sha256"))
                or proposals[ARMS[0]] != original["proposals"]["plate_crop"]):
            raise ValueError(f"Original crop-only forecast did not reproduce for {row['photo']}")
        forecasts.append({"photo": row["photo"], "role": row["role"], "person": row["group"], "meal": row["meal"],
                          "image_path": row["path"], "image_sha256": row["image_sha256"], "proposals": proposals})
    write_new(out / "predictions.json", forecasts)
    write_new(out / "prediction_lock.json", {"selection_sha256": digest(out / "selection.json"),
                                            "predictions_sha256": digest(out / "predictions.json")})


def score(out):
    locked(out)
    prediction_lock = read(out / "prediction_lock.json")
    require_digest(out / "predictions.json", prediction_lock["predictions_sha256"])
    require_digest(out / "selection.json", prediction_lock["selection_sha256"])
    forecasts = read(out / "predictions.json")
    if set(row["role"] for row in forecasts) != set(ROLES):
        raise ValueError("Only the original development and calibration roles may be scored")
    truth, density, truth_sha = weighed_references({"truth": str(DATA / "evaluation_truth.json")},
                                                  forecasts, read(DATA / "menu.json"))
    records = []
    for row in forecasts:
        require_digest(ROOT / row["image_path"], row["image_sha256"])
        errors = {arm: evaluate_photo(truth[row["photo"]], row["proposals"][arm], density) for arm in ARMS}
        records.append(row | {"errors": errors})
    summaries = {}
    for role in ROLES:
        ready = [row | {"errors": {"baseline": row["errors"][ARMS[0]], "energy_weighted": row["errors"][ARMS[1]]}}
                 for row in records if row["role"] == role]
        summary = summarize_cohort(ready)
        baseline = summary["metrics"]
        summary["metrics"] = {ARMS[0]: baseline["baseline"], ARMS[1]: baseline["energy_weighted"]}
        summary["paired_fusion_minus_crop_95"] = summary.pop("paired_weighted_minus_baseline_95")
        summary["gate"]["no_extra_misses"] = summary["metrics"][ARMS[1]]["missed"] <= summary["metrics"][ARMS[0]]["missed"]
        summary["eligible"] = all(summary["gate"].values())
        summaries[role] = summary
    identity = ("role", "photo", "person", "meal")
    with (out / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*identity, "arm", *COLUMNS])
        table.writeheader()
        for row in records:
            for arm in ARMS:
                table.writerow({key: row[key] for key in identity} | {"arm": arm} | row["errors"][arm])
    write_new(out / "metrics.json", {"cohorts": summaries, "descriptive_only": True, "truth_sha256": truth_sha})
    write_new(out / "score_lock.json", {"metrics_sha256": digest(out / "metrics.json"),
                                       "per_meal_sha256": digest(out / "per_meal.csv"),
                                       "prediction_lock_sha256": digest(out / "prediction_lock.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    out = args.output.resolve()
    freeze(out)
    if train_folds(out) is not None:
        predict(out)
        score(out)


if __name__ == "__main__":
    main()
