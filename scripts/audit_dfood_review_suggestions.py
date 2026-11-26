"""Count missed portions recoverable by reviewing two extra names per RGB photo."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_named_rgb_mass import digest, read, write_new
from replay_dfood_augmented_menu import allowed_table_rows, cached_views, masses_for
from score_dfood_photo_menus import references
from infer_dfood_region_bags import OUT as BUNDLE
from study_dfood_region_bags import OUT as DEV, RegionBags, data
from evaluate_dfood_region_bags_calibration import OUT as CAL


OUT = ROOT / "runs/dfood_review_suggestions_v1"


def predict(folder, rows, regs, mask, whole, automatic, model, threshold):
    codes, weights = masses_for(whole)
    with torch.inference_mode():
        probabilities = model(regs, mask, whole).sigmoid().numpy()
    records = []
    lookup = {r["photo"]: r["suggestions"]["region_bags"] for r in automatic}
    for i, row in enumerate(rows):
        ranked = np.argsort(-probabilities[i], kind="stable") if row.get("plate_bbox", True) is not None else []
        accepted = [j for j in ranked if probabilities[i, j] >= threshold]
        original = lookup[row["photo"]]
        if [int(codes[j]) for j in accepted] != [r["food_id"] for r in original]:
            raise ValueError("Production candidate IDs changed")
        if any(weights[i, j] != r["estimated_g"] for j, r in zip(accepted, original, strict=True)):
            raise ValueError("Frozen portion reference changed")
        extra = [j for j in ranked if probabilities[i, j] < threshold][:2]
        records.append({"photo": row["photo"], "person": row["group"], "primary": original, "review": [
            {"food_id": int(codes[j]), "estimated_g": float(weights[i, j]), "score": float(probabilities[i, j])} for j in extra]})
    folder.mkdir()
    write_new(folder / "predictions.json", records)
    write_new(folder / "lock.json", {"sha256": digest(folder / "predictions.json")})


def score(folder, truth):
    path = folder / "predictions.json"
    if digest(path) != read(folder / "lock.json")["sha256"]:
        raise ValueError("The proposed items were not locked before scoring")
    records = read(path)
    if {r["photo"] for r in records} != set(truth):
        raise ValueError("Wrong photo denominator")
    totals = defaultdict(int)
    for r in records:
        actual = truth[r["photo"]]
        primary = {v["food_id"]: v["estimated_g"] for v in r["primary"]}
        extras = {v["food_id"]: v["estimated_g"] for v in r["review"]}
        if set(primary) & set(extras):
            raise ValueError("An additional suggestion was already present")
        recovered = actual.keys() & extras.keys()
        totals["original_hits"] += len(actual.keys() & primary.keys())
        totals["portions"] += len(actual)
        totals["optional_suggestions"] += len(extras)
        totals["additional_correct"] += len(recovered)
        totals["photos_with_recoverable_dish"] += bool(recovered)
        totals["false_suggestions"] += len(extras) - len(recovered)
        totals["missing_before_review"] += len(actual.keys() - primary.keys())
        totals["matched_extra_gram_error"] += sum(abs(extras[j]-actual[j]) for j in recovered)
        totals["recovered_measured_grams"] += sum(actual[j] for j in recovered)
        remaining = actual.keys() - primary.keys() - recovered
        totals["complete_if_reviewer_removes_false_primary_and_selects_true_extras"] += not remaining
        totals["complete_if_reviewer_only_selects_true_extras"] += not remaining and primary.keys() <= actual.keys()
    write_new(folder / "metrics.json", {"photos": len(records), "people": len({r["person"] for r in records}), **totals,
              "optional_precision": totals["additional_correct"]/totals["optional_suggestions"] if totals["optional_suggestions"] else None,
              "recoverable_share_of_misses": totals["additional_correct"]/totals["missing_before_review"] if totals["missing_before_review"] else None,
              "idealized_reduction_g_per_true_portion_if_people_only_accept_correct_extras":
              (totals["recovered_measured_grams"]-totals["matched_extra_gram_error"])/totals["portions"]})


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "plan.json", {"rule": "Keep the original photo-only WSDDN suggestions at threshold .55. Separately show the next two "
              "scores below it for optional human review; no meal-specific menus, weights or dish count influence the ranking. Freeze both "
              "cohorts before reading answers. Measure the number of true missed dishes among the extra suggestions, false suggestions, "
              "and the maximum improvement if the reviewer accepts all and only true optional dishes. No actual user study.",
              "sha256": {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), BUNDLE/"model.json", BUNDLE/"head.safetensors",
                          DEV/"predictions.json", CAL/"predictions.json")}})
    spec = read(BUNDLE / "model.json")
    train, dev, codes, _, _, _, tensors, _ = data()
    model = RegionBags(len(codes))
    model.load_state_dict(load_file(str(BUNDLE/"head.safetensors")))
    model.eval()
    regs, mask, whole = [x[len(train):] for x in tensors[:3]]
    predict(OUT/"development", dev, regs, mask, whole, read(DEV/"predictions.json"), model, spec["confidence_threshold"])
    cal, regs, mask, whole = cached_views()
    predict(OUT/"calibration", cal, regs, mask, whole, read(CAL/"predictions.json"), model, spec["confidence_threshold"])
    score(OUT/"development", references()[0])
    actual = {r["id"]: {d["food_id"]:d["grams"] for d in r["portions"]} for r in allowed_table_rows({r["photo"] for r in cal})}
    score(OUT/"calibration", actual)


if __name__ == "__main__":
    main()
