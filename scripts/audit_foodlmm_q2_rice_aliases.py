"""Check sensitivity to one established dish alias without changing frozen scores."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from audit_foodlmm_q2_answer_formats import SUPPLEMENT
from compare_dfood_external_auto_portions import LOCAL, checked, counts, digest, normal, read, summarize, target_records, write_new


def policy():
    return {"aliases": {"White rice": "Rice", "白米饭": "米饭"},
            "scope": "The English and Chinese established names for plain white rice only. "
                     "Retain brown, mixed, and fried rice and all other names under the original exact match rule.",
            "method": "Preserve the author-form reply bindings and all original grams. Count food IDs with "
                      "the same missing and extra item errors. Score all 13 photos, including rice-negative plates.",
            "predictions_sha256": read(SUPPLEMENT / "foodlmm_receipt.json")["sha256"],
            "scorer_sha256": digest(Path(__file__))}


def results(photos, truth, external, local, rice=None):
    if rice is not None:
        truth, external, local = [{photo: {rice: items[rice]} if rice in items else {} for photo, items in group.items()}
                                  for group in (truth, external, local)]
    fields = {name: [counts(truth[p], model[p]) for p in photos] for name, model in (("external", external), ("local", local))}
    raw = {name: summarize(rows) for name, rows in fields.items()}
    paired_rows = np.array([(ext["full_error"] - loc["full_error"], ext["truth"])
                            for ext, loc in zip(fields["external"], fields["local"], strict=True)])
    samples = np.random.default_rng(20261126).integers(0, len(photos), (4000, len(photos)))
    draws = paired_rows[samples].sum(axis=1)
    nonzero = draws[:, 1] > 0
    common = [{"photo": photo, "food_id": key, "true_g": truth[photo][key], "external_g": external[photo][key],
               "local_g": local[photo][key]} for photo in photos for key in truth[photo].keys() & external[photo].keys() & local[photo].keys()]
    raw["paired"] = {"external_minus_local_grams_per_true_item": float(paired_rows[:, 0].sum() / paired_rows[:, 1].sum()),
                     "by_participant_bootstrap_95_ci_g": np.quantile(draws[nonzero, 0] / draws[nonzero, 1], [.025, .975]).tolist(),
                     "usable_bootstrap_draws": int(nonzero.sum()), "joint_hits": len(common), "joint_rows": common,
                     "joint_hits_mae": {model: mean(abs(row[f"{model}_g"] - row["true_g"]) for row in common)
                                        for model in ("external", "local")} if common else None}
    return raw


def audit(rules_path, output):
    rules = read(rules_path)
    predictions = SUPPLEMENT / "foodlmm_predictions.jsonl"
    if rules != policy() or digest(predictions) != rules["predictions_sha256"]:
        raise ValueError("The sensitivity protocol or archived predictions changed")
    labels = checked(SUPPLEMENT, "class_match.json")["dfood_open_name_matches"]
    aliases = {normal(alias): labels[normal(rice)] for alias, rice in rules["aliases"].items()}
    rice, = set(aliases.values())
    if any(name in labels and labels[name] != rice for name in aliases):
        raise ValueError("Plain-rice spellings suggest distinct canonical dishes")
    inputs = checked(SUPPLEMENT, "foodlmm_inputs.json")
    photos = {row["photo"]: row for row in sorted(inputs, key=lambda row: row["person"])}
    if len(photos) != len({row["person"] for row in inputs}):
        raise ValueError("The bootstrap requires exactly one image per participant")
    if digest(LOCAL / "predictions.json") != read(LOCAL / "prediction_receipt.json")["sha256"]:
        raise ValueError("The frozen FoodCal predictions changed")
    local = {row["photo"]: {item["food_id"]: item["estimated_g"] for item in row["suggestions"]["region_bags"]}
             for row in read(LOCAL / "predictions.json") if row["photo"] in photos}
    truth = target_records(inputs)
    external = {}
    used_aliases = Counter()
    for line in predictions.read_text().splitlines():
        row = json.loads(line)
        photo = row["photo"]
        if photo in external or row["image_sha256"] != photos[photo]["image_sha256"]:
            raise ValueError("The source image identity changed")
        items = Counter()
        for item in row["regions"]:
            name = normal(item["source_class"])
            amount = item["grams_estimate"]
            if amount is None or not math.isfinite(amount) or amount <= 0:
                continue
            if name in aliases:
                used_aliases[name] += 1
            items[aliases.get(name, labels.get(name, f"outside:{name}"))] += amount
        external[photo] = items
    if set(photos) != set(truth) or set(photos) != set(external) or set(photos) != set(local):
        raise ValueError("The fixed set of 13 photographs changed")
    summary = {"all": results(photos, truth, external, local), "white_rice": results(photos, truth, external, local, rice)}
    write_new(output, {"rules_sha256": digest(rules_path), "alias_uses": dict(used_aliases), "rice_food_id": rice, "scope": summary})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "audit"))
    parser.add_argument("--rules", type=Path, default=SUPPLEMENT / "white_rice_alias_rules.json")
    parser.add_argument("--output", type=Path, default=SUPPLEMENT / "white_rice_alias_sensitivity.json")
    args = parser.parse_args()
    if args.stage == "freeze":
        write_new(args.rules, policy())
    else:
        audit(args.rules, args.output)
