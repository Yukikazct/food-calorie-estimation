"""Join locked FPB menu outputs with the commercial study's printed serving and energy records."""
import argparse
from pathlib import Path

from replay_market_fpb_menu import OUT, ROOT, digest, read, write

SOURCE = ROOT / "runs/commercial_nutrients_2024_v1/published_reference"


def score(out):
    lock = read(out / "lock.json")
    if digest(out / "plan.json") != lock["plan_sha256"]:
        raise ValueError("Changed inference plan")
    source = read(SOURCE / "source_receipt.json")
    for p in (SOURCE / "reference_rows.json", SOURCE / "component_rows.json"):
        if digest(p) != source["files_sha256"][str(p.relative_to(ROOT))]:
            raise ValueError("Changed published reference")
    refs = read(SOURCE / "reference_rows.json")
    if len(refs) != 22 or {r["photo"] for r in refs} != set(lock["cases"]):
        raise ValueError("Different source cohort")
    joined = []
    completed = []
    for ref in refs:
        path = out / "cases" / (ref["photo"] + ".json")
        if digest(path) != lock["cases"][ref["photo"]]:
            raise ValueError("Changed model response")
        case = read(path)
        if case["sha256"] != ref["image_sha256"]:
            raise ValueError("Mismatched image")
        meal = case["meals"]["unique_entry"]
        rows = [{"class":r["detection"]["source_class"], "fused_g":r["detection"]["mass_estimate"]["estimated_g"],
                 "same_name_ids":r["candidate_entry_ids"]} for r in case["observed"] if r["detection"]["mass_estimate"]]
        pair = {"case_id":ref["photo"], "image_sha256":case["sha256"], "actual":ref["printed_dish"],
                "printed_serving":ref["s2_amount"], "reference_g":ref["reference_serving_g"],
                "reference_kcal":ref["source_reference_kcal"], "predicted_regions":rows, "meal":meal["summary"]}
        if meal["summary"]["state"] == "candidate_complete":
            # Post-lock review of the only calculable case; stop if a revised model needs additional review.
            if (ref["printed_dish"] != "Savoury Biscuit (Sakata Seaweed cracker)" or len(rows) != 1
                    or rows[0]["class"] != "fried_dumplings"):
                raise ValueError("This case requires a new whole-portion and food-identity review")
            grams = meal["submitted"][0]["grams"]
            kcal = meal["summary"]["scalar_kcal"]
            pair["whole_serving_review"] = {
                "review": "Post-lock visual review of the source photo and its normalized rectangle: one bowl "
                "of the named crackers. The box encloses the cracker stack. The predicted food is wrong; "
                "the estimated amount and nutrition are only for a hypothetical acceptance of that result.",
                "actual_name_matches":False, "adopted_g":grams, "error_g":grams - ref["reference_serving_g"],
                "calculated_kcal":kcal, "error_kcal":kcal - ref["source_reference_kcal"],
                "commercial_kcal":{name:r["reconstructed_app_kcal"] for name, r in ref["products"].items()
                                   if r["reconstructed_app_kcal"] is not None}}
            completed.append(pair["whole_serving_review"])
        joined.append(pair)
    write(out / "source_join.json", {"model_lock_sha256":digest(out / "lock.json"),
          "published_reference_receipt_sha256":digest(SOURCE / "source_receipt.json"),
          "scorer_sha256":digest(Path(__file__)), "study_cases":len(joined),
          "study_cases_with_numeric_gram_serving":sum(r["reference_g"] is not None for r in joined),
          "study_cases_with_whole_energy":sum(r["reference_kcal"] is not None for r in joined),
          "candidate_complete_cases":len(completed),
          "candidate_complete_with_correct_meal_name":sum(r["actual_name_matches"] for r in completed),
          "scope":"Ground truth joined after predictions. Application calories never converted to grams. "
          "No aggregate MAE over unestimated, unmatched or partial meals. The one wrong-name, complete "
          "candidate is retained to illustrate the consequence of accepting an erroneous suggestion.", "rows":joined})
    print("Joined", len(joined), "cases;", len(completed), "candidate-complete", completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    score(parser.parse_args().output)
