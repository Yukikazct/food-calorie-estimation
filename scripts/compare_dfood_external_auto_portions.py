"""Freeze and score automatic FPB/FoodLMM portion estimates on shared DFood RGBs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean
import unicodedata

import numpy as np
from PIL import Image, ImageOps
import torch

from extract_dfood_nonrice_auto_rois import MENU, PHOTOS, ROOT, digest, read, write_new
from foodcal.fpb import FPBFoodWeightEstimator
from study_dfood_reference_photo_delta import HISTORY


OUT = ROOT / "runs/dfood_external_auto_portions_v1"
LOCAL = ROOT / "runs/dfood_region_bags_v1"
ADMISSION = ROOT / "runs/dfood_adapted_mask_portions_v1/protocol.json"
FPB = ROOT / "models/fpb-food-weight"
LOCAL_CLASSES = ROOT / "runs/dfood_region_bag_cli_v1/references.npz"
NUTRITION_TEMPLATES = ROOT / "runs/direct_mass_models_v1/external/foodlmm-src/utils/nutrition5k_dataset.py"


def normal(text):
    return " ".join(re.sub(r"[\-_.]+", " ", unicodedata.normalize("NFKC", text).casefold()).split())


def normalized_menu():
    names = defaultdict(set)
    spec = {int(r["id"]): r for r in read(MENU)["foods"]}
    for key, entry in spec.items():
        for name in (entry["name"], entry.get("name_en")):
            if name:
                names[normal(name)].add(key)
    return {name: next(iter(ids)) for name, ids in names.items() if len(ids) == 1}, spec


def plan(output):
    receipt = read(LOCAL / "prediction_receipt.json")
    if digest(LOCAL / "predictions.json") != receipt["sha256"]:
        raise ValueError("Frozen FoodCal evaluation rows changed")
    labels = read(FPB / "config.json")["id2label"]
    english, menu = normalized_menu()
    with np.load(LOCAL_CLASSES, allow_pickle=False) as directory:
        local_codes = {int(k) for k in directory["codes"]}
    resolved = {label: english[normal(label)] for label in labels.values() if normal(label) in english}
    shared = sorted(set(resolved.values()) & local_codes)
    admit = read(ADMISSION)["admitted_photos"]["development"]
    summaries = read(LOCAL / "predictions.json")
    samples = []
    for internal in summaries:
        photo = internal["photo"]
        match = admit[photo]
        if (match["role"] != "development" or internal["person"] != match["person"] or internal["meal"] != match["meal"]
                or not re.fullmatch(r"\d{6}", photo)):
            raise ValueError("Frozen FoodCal row conflicts with admitted development source")
        source = PHOTOS / f"{photo}.png"
        if digest(source) != match["photo_sha256"]:
            raise ValueError("Raw DFood image changed")
        samples.append({"photo": photo, "person": internal["person"], "meal": internal["meal"],
                        "path": str(source.relative_to(ROOT)), "image_sha256": match["photo_sha256"]})
    if len(samples) != 89 or {r["photo"] for r in samples} != set(admit):
        raise ValueError("Unexpected scope for product-to-public model comparison")
    people = defaultdict(list)
    from hashlib import sha256
    for row in samples:
        people[row["person"]].append(row)
    def rank(row):
        return sha256(("dfood-external-auto-foodlmm-q2-v1/" + row["photo"]).encode()).hexdigest()
    q2 = sorted((min(options, key=rank) for options in people.values()), key=rank)
    cohort = read(HISTORY / "cohort_receipt.json")
    grams_path = HISTORY / "cohort_development.jsonl"
    if digest(grams_path) != cohort["role_artifact_hashes"][grams_path.name]:
        raise ValueError("Reused development truth changed")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "fpb_inputs.json", samples)
    write_new(output / "foodlmm_inputs.json", q2)
    write_new(output / "class_match.json", {"fpb_source_names": resolved, "dfood_open_name_matches": english,
             "shared_dfood_food_ids": shared, "food_labels": {str(i): menu[i]["name"] for i in shared}})
    write_new(output / "protocol.json", {
        "input": "Identical source RGB bytes, no named target, portions, crop or label prompt. "
                 "Each published model retains its own architecture-specific RGB preprocessing. FoodCal rows are its existing frozen same-photo outputs.",
        "cohorts": "FPB runs on all 89 historical DFood-TJ development meals. FoodLMM Q2 subset is one meal per development participant, "
                   "lowest SHA-256 of dfood-external-auto-foodlmm-q2-v1/photo ID. Verified actual input bytes for every meal.",
        "fpb": FPBFoodWeightEstimator(FPB).metadata | {"max_regions": 300},
        "foodlmm": "Use first original Q2 template. English open vocabulary. Original generation markers for each named ingredient, no forced placeholders. "
                   "Original LFS weights with separate audited adaptation to local execution only. No six-way name merging or visual manual rescue during scoring.",
        "exact_matching": "Casefold, Unicode NFKC and replace punctuation separators and repeated spaces. Match only identical author English or Chinese dish names. "
                          "Unresolved FPB classes and FoodLMM outputs are extra dishes. Do not map plain rice to mixed grain, subingredients to mixed recipes, or prepared dishes to broad ingredient families.",
        "score": "Sum predicted grams within each resolved name for a meal. Match amounts by resolved category with no location annotation. "
                 "A dish is reported only with a finite positive gram output. Full error includes matched absolute error, truth for absent dishes, and "
                 "positive predicted grams for all extra dishes, including names outside the vocabulary. Divide by all true dishes. Massless regions are reported separately. "
                 "Also use the intersection of both locked label vocabularies, and rice itself, across all 89 meals including zero-positive photos. "
                 "For individual classes report true positives, false positives, missing and summed grams error over all plates, and MAE per true appearance.",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (
            Path(__file__), LOCAL / "predictions.json", LOCAL / "prediction_receipt.json", ADMISSION, grams_path, MENU, NUTRITION_TEMPLATES,
            LOCAL_CLASSES, FPB / "model.safetensors", FPB / "config.json", FPB / "provenance.json")},
        "artifacts_sha256": {name: digest(output / name) for name in ("fpb_inputs.json", "foodlmm_inputs.json", "class_match.json")},
        "reserve_opened": False,
    })
    print(json.dumps({"fpb_photos": len(samples), "foodlmm_photos": len(q2), "fpb_shared": {menu[i]["name"]:i for i in shared}}, ensure_ascii=False), flush=True)


def checked(output, filename):
    protocol = read(output / "protocol.json")
    path = output / filename
    if digest(path) != protocol["artifacts_sha256"][filename]:
        raise ValueError("Photograph or ontology plan changed")
    return read(path)


def fpb(output, device):
    samples = checked(output, "fpb_inputs.json")
    detector = FPBFoodWeightEstimator(FPB, device)
    torch.set_num_threads(4)
    journal = output / "fpb_predictions.jsonl"
    if journal.exists():
        saved = [json.loads(line) for line in journal.read_text().splitlines()]
        if [r["photo"] for r in saved] != [r["photo"] for r in samples[:len(saved)]]:
            raise ValueError("FPB journal differs from its frozen rows")
    else:
        saved = []
    with journal.open("a") as stream:
        for index, row in enumerate(samples[len(saved):], len(saved) + 1):
            path = ROOT / row["path"]
            if digest(path) != row["image_sha256"]:
                raise ValueError("Changed official photograph")
            with Image.open(path) as image:
                pred = detector.predict(ImageOps.exif_transpose(image).convert("RGB"), max_regions=300)
            stream.write(json.dumps(row | {"regions": pred["regions"], "selection": pred["selection"]}, allow_nan=False) + "\n")
            stream.flush()
            if index % 10 == 0 or index == len(samples):
                print(f"FPB {index}/{len(samples)}", flush=True)
    write_new(output / "fpb_receipt.json", {"sha256": digest(journal), "model": detector.metadata, "photos": len(samples)})


def target_records(selection):
    eligible = {r["photo"]: r for r in selection}
    rows = defaultdict(dict)
    for line in (HISTORY / "cohort_development.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["id"] not in eligible:
            continue
        sample = eligible[r["id"]]
        if r["person"] != sample["person"] or r["meal"] != sample["meal"] or r["grams"] <= 0 or r["food_id"] in rows[r["id"]]:
            raise ValueError("Measured DFood rows disagree")
        rows[r["id"]][r["food_id"]] = r["grams"]
    if set(rows) != set(eligible):
        raise ValueError("Some frozen photos lack true weighed menus")
    return rows


def counts(truth, pred):
    a, b = set(truth), set(pred)
    tp = a & b
    fp = b - a
    fn = a - b
    matched = [abs(truth[k] - pred[k]) for k in tp]
    final = sum(matched) + sum(truth[k] for k in fn) + sum(pred[k] for k in fp)
    return {"truth": len(a), "pred": len(b), "tp": len(tp), "fp": len(fp), "fn": len(fn),
            "exact_meal": a == b, "full_error": final, "matched_errors": matched,
            "missed_g": sum(truth[k] for k in fn), "extra_g": sum(pred[k] for k in fp)}


def summarize(rows):
    totals = {k: sum(row[k] for row in rows) for k in ("truth", "pred", "tp", "fp", "fn", "exact_meal", "full_error", "missed_g", "extra_g")}
    errors = [e for r in rows for e in r["matched_errors"]]
    return totals | {"photos": len(rows), "grams_error_per_true_item": totals["full_error"] / totals["truth"] if totals["truth"] else None,
                     "grams_error_per_photo": mean(r["full_error"] for r in rows), "matched_grams_mae": mean(errors) if errors else None,
                     "true_zero_photos": sum(not r["truth"] for r in rows), "true_zero_photos_with_false_positive": sum(not r["truth"] and r["fp"] > 0 for r in rows)}


def score(output, role):
    samples = checked(output, f"{role}_inputs.json")
    match = checked(output, "class_match.json")
    item_map = match["fpb_source_names" if role == "fpb" else "dfood_open_name_matches"]
    journal = output / f"{role}_predictions.jsonl"
    if digest(journal) != read(output / f"{role}_receipt.json")["sha256"]:
        raise ValueError("External output changed")
    predictions = [json.loads(line) for line in journal.read_text().splitlines()]
    if [r["photo"] for r in predictions] != [r["photo"] for r in samples]:
        raise ValueError("External model must cover the full planned denominator")
    if digest(LOCAL / "predictions.json") != read(LOCAL / "prediction_receipt.json")["sha256"]:
        raise ValueError("Frozen FoodCal rows changed after external prediction")
    ours = {r["photo"]: r["suggestions"]["region_bags"] for r in read(LOCAL / "predictions.json")}
    weights = target_records(samples)
    by_photo, invalid = {}, Counter()
    for item, pred in zip(samples, predictions, strict=True):
        if item["image_sha256"] != pred["image_sha256"]:
            raise ValueError("External model did not consume the frozen photo")
        codes = defaultdict(float)
        for region in pred["regions"]:
            name = region["source_class"]
            grams = region["grams_estimate"]
            if grams is None or not math.isfinite(grams) or grams <= 0:
                invalid["massless_regions"] += 1
                continue
            query = name if role == "fpb" else normal(name)
            code = item_map.get(query, "outside:" + query)
            codes[code] += grams
        local = {r["food_id"]: r["estimated_g"] for r in ours[item["photo"]]}
        by_photo[item["photo"]] = {"external": dict(codes), "local": local}
    shared_ids = set(match["shared_dfood_food_ids"])
    scopes = {"all": None}
    if role == "fpb":
        scopes |= {"shared": shared_ids, **{f"food_{i}": {i} for i in shared_ids}}
    report = {}
    for label, allowed in scopes.items():
        subset = lambda items: items if allowed is None else {key: v for key,v in items.items() if key in allowed}
        report[label] = {method: summarize([counts(subset(weights[item["photo"]]), subset(by_photo[item["photo"]][method]))
                                            for item in samples]) for method in ("external", "local")}
    result = {"model": role, "photographs": len(samples), "people": len({r["person"] for r in samples}),
              "prediction_sha256": digest(journal), "invalid_output": dict(invalid), "global_scope": report,
              "shared_food_ids": sorted(shared_ids), "no_heldout_roles_used": True}
    write_new(output / f"{role}_result.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fpb", "score-fpb", "score-foodlmm"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.output)
    elif args.stage == "fpb":
        fpb(args.output, args.device)
    else:
        score(args.output, args.stage.removeprefix("score-"))
