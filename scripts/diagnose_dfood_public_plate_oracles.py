"""Separate crop-dish recognition and matched-weight error on 89/69 sealed public meals."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

import run_dfood_energy_public as study
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
from study_dfood_public_plate_crop import BASE, DATA, OUTPUT as CROP_STUDY, load_heads, locked as locked_crop


ROOT = study.ROOT
OUTPUT = ROOT / "runs/dfood_public_plate_oracles_v1"
EXPECTED = {"development": (89, 14, 343), "calibration": (69, 10, 268)}
ARMS = ("original", "fix_matched_grams", "known_names")


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Sealed input changed: {path}")


def source_state():
    locked_crop(CROP_STUDY)
    score_lock_path = CROP_STUDY / "score_lock.json"
    pred_lock_path = CROP_STUDY / "prediction_lock.json"
    predictions_path = CROP_STUDY / "predictions.json"
    metrics_path = CROP_STUDY / "metrics.json"
    candidate_model = CROP_STUDY / "candidate/model.json"
    score_lock, pred_lock = read(score_lock_path), read(pred_lock_path)
    for path, expected in (
        (pred_lock_path, score_lock["prediction_lock_sha256"]),
        (metrics_path, score_lock["metrics_sha256"]),
        (predictions_path, pred_lock["predictions_sha256"]),
        (candidate_model, pred_lock["candidate_sha256"]),
    ):
        require_digest(path, expected)
    model, metrics, rows = read(BASE / "model.json"), read(metrics_path), read(predictions_path)
    if (model["threshold"] != .5 or model["train_meals"] != 418 or not metrics["eligible"]
            or model["codes"] != read(candidate_model)["codes"]
            or {row["role"] for row in rows} != EXPECTED.keys()
            or len({row["photo"] for row in rows}) != sum(n for n, _, _ in EXPECTED.values())):
        raise ValueError("Unexpected public crop model or screening cases")
    for name in ("gallery.npz", "region.safetensors", "baseline.safetensors"):
        require_digest(BASE / name, model["assets_sha256"][name])
    original_score_lock = BASE / "evaluation/score_lock.json"
    paths = (Path(__file__), ROOT / "scripts/study_dfood_public_plate_crop.py",
             ROOT / "scripts/score_dfood_energy_loss.py", ROOT / "scripts/score_dfood_set_prediction_heldout.py",
             *study.protocol_files(DATA), BASE / "model.json", BASE / "gallery.npz", BASE / "region.safetensors",
             BASE / "baseline.safetensors", original_score_lock, candidate_model, CROP_STUDY / "protocol.json",
             score_lock_path, pred_lock_path, predictions_path, metrics_path)
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    return model, metrics, rows, hashes, read(original_score_lock)["truth_sha256"]


@torch.inference_mode()
def freeze(output):
    model, _, rows, inputs, truth_sha = source_state()
    if output.exists():
        raise FileExistsError(f"Choose a new diagnostic directory: {output}")
    codes = model["codes"]
    paths = [{"photo": row["photo"], "path": row["image_path"], "image_sha256": row["image_sha256"]}
             for row in rows]
    heads = load_heads(BASE, len(codes))
    heads["energy_weighted"] = heads["baseline"]
    with np.load(BASE / "gallery.npz", allow_pickle=False) as gallery:
        if set(gallery["people"]) & {row["person"] for row in rows}:
            raise ValueError("The locked evaluation participants must be absent from the mass gallery")
        _, masses = study.infer(heads, study.encode(paths, "cpu"), gallery["vectors"], gallery["grams"],
                                gallery["people"])
    if masses.shape != (len(rows), len(codes)) or not np.isfinite(masses).all() or (masses < 0).any():
        raise ValueError("Unexpected all-dish gram estimates")
    columns = {code: j for j, code in enumerate(codes)}
    vectors = []
    for row, mass in zip(rows, masses, strict=True):
        for arm in ("baseline", "plate_crop"):
            if any(part["estimated_g"] != float(mass[columns[part["food_id"]]])
                   for part in row["proposals"][arm]):
                raise ValueError(f"Original candidate weight did not reproduce for {row['photo']}/{arm}")
        vectors.append({key: row[key] for key in ("photo", "person", "meal", "role", "image_sha256")}
                       | {"grams": mass.tolist()})
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "scope": "The existing public ellipse development/calibration pair only. Diagnostic counterfactuals "
                 "use true labels or grams after freezing all-dish estimated grams. No method selection.",
        "fixed_mass": "Encode each original full RGB photo using the existing DINOv2 model. Keep the "
                      "frozen full-RGB gallery and nearest distinct-person median for up to nine people.",
        "arms": {
            "original": "Existing locked ellipse forecast.",
            "fix_matched_grams": "Exact grams only for the correctly named dishes. Keep all missed and extra dishes.",
            "known_names": "Use the exact measured menu, not its grams; apply the same pre-sealed estimated grams. "
                           "Dishes outside the vocabulary or without positive reference grams stay missed.",
        },
        "counts": EXPECTED, "inputs_sha256": inputs, "expected_truth_sha256": truth_sha,
    })
    write_new(output / "full_menu_grams.json", {"codes": codes, "meals": vectors})
    write_new(output / "prediction_lock.json", {
        "protocol_sha256": digest(output / "protocol.json"),
        "all_dish_grams_sha256": digest(output / "full_menu_grams.json"),
    })
    print(f"Sealed {len(vectors)} full-menu vectors for {len(codes)} codes; original proposals verified", flush=True)


def proposals_for(original, truth, grams):
    fixed = [part | {"estimated_g": truth.get(part["food_id"], part["estimated_g"])} for part in original]
    known = [{"food_id": code, "estimated_g": grams[code]} for code in sorted(truth)
             if grams.get(code, 0.) > 0]
    unavailable = {"outside_vocabulary": sorted(truth.keys() - grams.keys()),
                   "no_positive_gram_reference": sorted(code for code in truth.keys() & grams.keys()
                                                       if grams[code] <= 0)}
    return dict(zip(ARMS, (original, fixed, known), strict=True)), unavailable


def paired_summary(records, arm):
    pairs = [row | {"errors": {"baseline": row["errors"]["original"], "energy_weighted": row["errors"][arm]}}
             for row in records]
    result = summarize_cohort(pairs)
    return result["metrics"], result["paired_weighted_minus_baseline_95"]


def score(output):
    protocol_path = output / "protocol.json"
    lock = read(output / "prediction_lock.json")
    require_digest(protocol_path, lock["protocol_sha256"])
    require_digest(output / "full_menu_grams.json", lock["all_dish_grams_sha256"])
    protocol = read(protocol_path)
    model, archive, rows, inputs, truth_sha = source_state()
    if protocol["inputs_sha256"] != inputs or protocol["expected_truth_sha256"] != truth_sha:
        raise ValueError("One of the original public evaluation sources changed")
    record = read(output / "full_menu_grams.json")
    if record["codes"] != model["codes"]:
        raise ValueError("Sealed gram estimates use different codes")
    identity = ("photo", "person", "meal", "role", "image_sha256")
    for row, frozen in zip(rows, record["meals"], strict=True):
        if any(row[k] != frozen[k] for k in identity):
            raise ValueError("Sealed all-dish gram estimates changed photo order")
    truth_path = DATA / "evaluation_truth.json"
    require_digest(truth_path, truth_sha)
    truth, density, matched_truth_sha = weighed_references({"truth": str(truth_path)}, rows, read(DATA / "menu.json"))
    if matched_truth_sha != truth_sha:
        raise ValueError("Official reference changed during scoring")

    records = []
    for row, frozen in zip(rows, record["meals"], strict=True):
        actual = truth[row["photo"]]
        masses = dict(zip(record["codes"], frozen["grams"], strict=True))
        proposals, unavailable = proposals_for(row["proposals"]["plate_crop"], actual, masses)
        errors = {arm: evaluate_photo(actual, proposals[arm], density) for arm in ARMS}
        unestimated = {reason: {"portions": len(codes), "reference_kcal": sum(actual[c] * density[c] for c in codes)}
                       for reason, codes in unavailable.items()}
        records.append({key: row[key] for key in identity} | {"errors": errors, "unknown": unestimated})

    cohorts = {}
    for role, (n, people, portions) in EXPECTED.items():
        cases = [row for row in records if row["role"] == role]
        if (len(cases), len({row["person"] for row in cases}), sum(len(truth[row["photo"]]) for row in cases)
                ) != (n, people, portions):
            raise ValueError(f"Confirmed evaluation denominator changed: {role}")
        metrics, deltas = {}, {}
        for arm in ARMS[1:]:
            summary, delta = paired_summary(cases, arm)
            metrics["original"] = summary["baseline"]
            metrics[arm] = summary["energy_weighted"]
            deltas[arm] = delta
        original = archive["cohorts"][role]["metrics"]["plate_crop"]
        if (metrics["original"].keys() != original.keys()
                or any(not np.isclose(metrics["original"][key], value, rtol=0, atol=1e-8)
                       for key, value in original.items())):
            raise ValueError(f"Locked crop baseline metrics did not reproduce: {role}")
        unknown = {reason: {key: sum(row["unknown"][reason][key] for row in cases) for key in fields}
                   for reason, fields in cases[0]["unknown"].items()}
        cohorts[role] = {"people": people, "metrics": metrics, "paired_minus_original_95": deltas,
                         "unestimated_when_names_are_known": unknown}
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*identity, "arm", *COLUMNS])
        table.writeheader()
        for row in records:
            for arm in ARMS:
                table.writerow({key: row[key] for key in identity} | {"arm": arm} | row["errors"][arm])
    write_new(output / "metrics.json", {"cohorts": cohorts, "truth_sha256": truth_sha, "descriptive_only": True})
    write_new(output / "score_lock.json", {"prediction_lock_sha256": digest(output / "prediction_lock.json"),
                                          "metrics_sha256": digest(output / "metrics.json"),
                                          "per_meal_sha256": digest(output / "per_meal.csv")})
    print("Reproduced existing original crop-arm metrics; scored the two diagnostics", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "score": score}[args.step](args.output.resolve())


if __name__ == "__main__":
    main()
