"""Compare DPF single-frame and paired-photo changes on Nutrition5k development captures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.data import file_hash
from foodcal.dpf_mass import DpfMealEstimator, WEIGHTS_SHA256

MANIFEST = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
METADATA = tuple(sorted((ROOT / "data/raw/nutrition5k/metadata").glob("dish_metadata_cafe*.csv")))


def measured_ingredients():
    items = {}
    for path in METADATA:
        with path.open(newline="", encoding="utf-8") as stream:
            for fields in csv.reader(stream):
                if not fields or not fields[0].startswith("dish_") or len(fields) < 13 or (len(fields) - 6) % 7:
                    continue
                try:
                    ingredients = tuple((fields[i], fields[i + 1], float(fields[i + 2]))
                                        for i in range(6, len(fields), 7))
                    items[fields[0]] = float(fields[2]), ingredients
                except ValueError:
                    continue
    return items


def pairs(official_test=False):
    ingredients = measured_ingredients()
    sessions = defaultdict(list)
    roles = ("test",) if official_test else ("train", "val")
    official_split = "test" if official_test else "train"
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["official_split"] == official_split and row["split"] in roles:
                sessions[row["split"], row["group_id"]].append(row)
    train_groups = {group for split, group in sessions if split == "train"}
    if train_groups & {group for split, group in sessions if split == "val"}:
        raise ValueError("Capture sessions cross training and development roles")
    cohorts = {role:[] for role in roles}
    for (split, group), rows in sorted(sessions.items()):
        rows.sort(key=lambda row: row["dish_id"])
        for before, after in zip(rows, rows[1:]):
            first_id, second_id = (row["dish_id"] for row in (before, after))
            seconds = int(second_id.split("_")[1]) - int(first_id.split("_")[1])
            if not 1 <= seconds <= 120 or first_id not in ingredients or second_id not in ingredients:
                continue
            (prior_mass, prior_foods), (later_mass, later_foods) = ingredients[first_id], ingredients[second_id]
            if len(later_foods) != len(prior_foods) + 1 or later_foods[:-1] != prior_foods:
                continue
            food_id, food_name, grams = later_foods[-1]
            if grams <= 0 or abs(later_mass - prior_mass - grams) > 0.02:
                continue
            if any(float(row["total_mass_grams"]) != mass for row, mass in ((before, prior_mass), (after, later_mass))):
                raise ValueError("Manifest and measured metadata disagree")
            cohorts[split].append({"group":group, "time_gap_s":seconds, "before":before, "after":after,
                                   "ingredient_id":food_id, "ingredient":food_name, "grams":grams})
    return cohorts


def metrics(rows, estimate):
    groups = defaultdict(list)
    signed = []
    for row in rows:
        if estimate in row:
            residual = row[estimate] - row["grams"]
            groups[row["group"]].append(abs(residual))
            signed.append(residual)
    return {"pairs":len(signed), "sessions":len(groups),
            "mae_g":mean(map(abs, signed)) if signed else None,
            "session_mean_mae_g":mean(map(mean, groups.values())) if groups else None,
            "mean_signed_error_g":mean(signed) if signed else None}


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def score_pairs(samples, forecast, medians):
    results = []
    for pair in samples:
        prior, final = (forecast[pair[key]["dish_id"]] for key in ("before", "after"))
        row = {"group":pair["group"], "before":pair["before"]["dish_id"], "after":pair["after"]["dish_id"],
               "ingredient":pair["ingredient"], "grams":pair["grams"], "dpf_before_g":prior, "dpf_after_g":final,
               "single_rgb_with_before_scale":max(0, final - float(pair["before"]["total_mass_grams"])),
               "paired_rgb":max(0, final - prior)}
        if pair["ingredient_id"] in medians:
            row["training_food_median"] = medians[pair["ingredient_id"]]
        results.append(row)
    keys = ("single_rgb_with_before_scale", "paired_rgb", "training_food_median")
    scores = {key:metrics(results, key) for key in keys}
    common = [row for row in results if "training_food_median" in row]
    return results, scores, {key:metrics(common, key) for key in keys}


def run(output, device):
    subsets = pairs()
    if not subsets["train"] or not subsets["val"]:
        raise ValueError("Need qualifying training and development pairs")
    output.mkdir(parents=True, exist_ok=False)
    references = defaultdict(lambda: defaultdict(list))
    for row in subsets["train"]:
        references[row["ingredient_id"]][row["group"]].append(row["grams"])
    medians = {food:median(map(median, groups.values())) for food, groups in references.items() if len(groups) >= 2}
    write(output / "protocol.json", {
        "scope":"Exploratory development replay from Nutrition5k official training photographs. The released DPF may have been trained on these captures. No independent accuracy claim.",
        "pairing":"Consecutive available RGB frames within one preexisting capture session, 1–120 s apart. Ordered measured ingredient ID, name and grams must have an exact prefix; one positive ingredient added and mass difference agrees within 0.02 g. Session plus ingredient trajectory is a proxy for matching plate identity.",
        "arms":{
            "single_rgb_with_before_scale":"max(0, DPF(after) − weighed before total)",
            "paired_rgb":"max(0, DPF(after) − DPF(before))",
            "training_food_median":"Median over session medians for the observed ingredient; at least two fitting sessions.",
        },
        "gate":"At least 15 development sessions, and paired RGB ordinary and session-equal MAE both at least 5% lower than single RGB with before-scale; otherwise stop before any separate evaluation.",
        "device":device, "released_weights_sha256":WEIGHTS_SHA256,
        "inputs":{str(path.relative_to(ROOT)):file_hash(path) for path in (MANIFEST, *METADATA, Path(__file__).resolve())},
        "training_medians":medians, "cohorts":subsets,
    })
    model = DpfMealEstimator(device=device)
    forecast = {}
    for pair in subsets["val"]:
        for frame in (pair["before"], pair["after"]):
            key, path = frame["dish_id"], ROOT / frame["image_path"]
            if key in forecast:
                continue
            if file_hash(path) != frame["sha256"]:
                raise ValueError(f"Original RGB changed: {key}")
            with Image.open(path) as image:
                forecast[key] = model.estimate(image)["grams_estimate"]
    results, all_results, common = score_pairs(subsets["val"], forecast, medians)
    base, paired = all_results["single_rgb_with_before_scale"], all_results["paired_rgb"]
    report = {
        "development":all_results, "common_with_food_median":common,
        "development_gate_satisfied":paired["sessions"] >= 15 and all(
            paired[metric] <= 0.95 * base[metric] for metric in ("mae_g", "session_mean_mae_g")),
        "verified_unique_frames":len(forecast), "final_test_scored":False,
    }
    write(output / "predictions.json", results)
    write(output / "result.json", report)
    print(json.dumps(report, indent=2))


def verify_official(output, validation):
    validation_report = validation / "result.json"
    validation_protocol = validation / "protocol.json"
    if not json.loads(validation_report.read_text())["development_gate_satisfied"]:
        raise ValueError("The frozen development gate did not pass")
    plan = json.loads(validation_protocol.read_text())
    if (plan["released_weights_sha256"] != WEIGHTS_SHA256
            or any(plan["inputs"][str(path.relative_to(ROOT))] != file_hash(path) for path in (MANIFEST, *METADATA))
            or plan["cohorts"] != pairs()):
        raise ValueError("The frozen development protocol or inputs changed")
    native = ROOT / "runs/direct_mass_models_v1/external/dpf_native"
    native_predictions = native / "predictions.jsonl"
    journal_sha = file_hash(native_predictions)
    if journal_sha != json.loads((native / "result.json").read_text())["forecast_digest"]:
        raise ValueError("Saved official-test DPF predictions changed")
    samples = pairs(official_test=True)["test"]
    if not samples:
        raise ValueError("No exact increment pair in official test")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", {
        "scope":"Frozen post-development replay of official-test DPF predictions. Same increment task and rule as development. No coefficients, pairing rules or selection are changed after scoring.",
        "development_protocol_sha256":file_hash(validation_protocol),
        "development_result_sha256":file_hash(validation_report),
        "native_predictions_sha256":journal_sha,
        "official_test_pairs":samples,
    })
    original = {row["id"]:row for row in map(json.loads, native_predictions.read_text().splitlines())}
    forecast = {}
    for pair in samples:
        for frame in (pair["before"], pair["after"]):
            key = frame["dish_id"]
            if key in forecast:
                continue
            row = original[key]
            if (row["path"] != frame["image_path"] or row["sha256"] != frame["sha256"]
                    or row["actual"] != float(frame["total_mass_grams"]) or file_hash(ROOT / row["path"]) != row["sha256"]):
                raise ValueError(f"Original official-test prediction does not match the frozen photo: {key}")
            forecast[key] = round(row["dpf"], 1)
    predictions, scores, common = score_pairs(samples, forecast, plan["training_medians"])
    before, paired = scores["single_rgb_with_before_scale"], scores["paired_rgb"]
    report = {"official_test":scores, "common_with_food_median":common, "verified_unique_frames":len(forecast),
              "retains_5_percent_gain":all(paired[key] <= 0.95 * before[key] for key in ("mae_g", "session_mean_mae_g"))}
    write(output / "predictions.json", predictions)
    write(output / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--verify-official-from", type=Path, metavar="DEVELOPMENT_DIR",
                        help="Replay official test only after the specified development run passed")
    args = parser.parse_args()
    if args.verify_official_from:
        verify_official(args.output, args.verify_official_from)
    else:
        run(args.output, args.device)
