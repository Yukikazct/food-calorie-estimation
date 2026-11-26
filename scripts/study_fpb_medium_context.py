"""Test one frozen cross-model transfer: use the released M detector with the S-selected 25/75 blend."""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from replay_fpb_medium_all_dishes import WEIGHTS
from score_fpb_all_dishes import CPU, checked, checked_predictions, comparison, indexed, native_arm, read, summary
from study_fpb_detected_mass import DETECTOR, OUT as STUDY, ROOT, development_rows, external_rows
from verify_fpb_web_fusion import store
from foodcal.fpb import MEDIUM_CHECKPOINT_SHA256, load_reviewed_source_checkpoint, postprocess, preprocess
from foodcal.fused_portion import CHECKPOINT, CHECKPOINT_SHA256, CONTEXT_SHARE, FusedPortionEstimator
from foodcal.runtime import file_sha256

OUT = ROOT / "runs/fpb_all_dishes_v1/medium_context"
METRIC = "absolute_mass_error_including_false_positives_per_positive_g"


def contract():
    selection = read(STUDY / "selection.json")
    if (selection["selected_share"] != CONTEXT_SHARE or CONTEXT_SHARE != .75
            or file_sha256(CHECKPOINT) != CHECKPOINT_SHA256 or file_sha256(WEIGHTS) != MEDIUM_CHECKPOINT_SHA256):
        raise ValueError("The preselected model changed")
    return {"medium_checkpoint": MEDIUM_CHECKPOINT_SHA256, "context_checkpoint": CHECKPOINT_SHA256,
            "context_share": CONTEXT_SHARE, "selection_sha256": file_sha256(STUDY / "selection.json"),
            "score_code_sha256": file_sha256(ROOT / "scripts/score_fpb_all_dishes.py"),
            "study_code_sha256": file_sha256(Path(__file__)),
            "method": "One fixed arm only. Original M detections, 0.25 M regression + 0.75 existing context head. "
            "No fitting, ratio search, box recalibration or score threshold changes. Confidence 0.25, NMS 0.45, max 12.",
            "comparison": "Development first: 269 images, official FPB training provenance. Then report all 85 "
            "historical official validation images already used in earlier studies. The raw M comparator on this "
            "historical cohort had already been scored. No new blind validation claim.",
            "readiness": "On both cohorts require lower all-dish loss than S fusion and lower all-dish loss than M "
            "with the paired 95% group bootstrap upper bound below zero versus M. Report every arm even if it fails."}


def run(role, destination):
    plan = contract()
    if role == "external":
        previous = read(destination / "development/lock.json")
        checked(destination / "development/results.json", previous["results_sha256"])
    output = destination / role
    output.mkdir(parents=True, exist_ok=False)
    store(output / "plan.json", plan)
    cfg = read(DETECTOR / "config.json")
    names = {int(k): v for k, v in cfg["id2label"].items()}
    if role == "development":
        selection = read(STUDY / "selection.json")
        small = checked(STUDY / "development_predictions.json", selection["development_predictions_sha256"])
    else:
        _, small = checked_predictions(CPU)
    references = list((development_rows if role == "development" else external_rows)(names))
    refs = {r["photo"]: r for r in references}
    small = indexed(small, refs, verify_sha=(role == "development"))
    inputs = [{k: r[k] for k in ("photo", "sha256", "path")} for r in references]
    store(output / "image_manifest.json", inputs)
    medium, _ = load_reviewed_source_checkpoint(WEIGHTS, variant="M")
    if medium.names != names:
        raise ValueError("The S and M class tables differ")
    estimator = FusedPortionEstimator()
    estimates = []
    with torch.inference_mode():
        for r in inputs:
            path = ROOT / r["path"]
            if file_sha256(path) != r["sha256"]:
                raise ValueError("Source image changed")
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            tensor, geometry = preprocess(image)
            candidates = postprocess(medium(tensor), medium.names, geometry)
            regions = candidates[:12]
            for region in regions:
                g = region["grams_estimate"]
                result = estimator.compare_region(image, region["bbox"], g) if g is not None else None
                region["fused_g"] = result["estimated_g"] if result else None
            estimates.append({"photo": r["photo"], "sha256": r["sha256"], "regions": regions,
                              "candidate_count": len(candidates)})
            if len(estimates) % 50 == 0:
                print(role, len(estimates), "/", len(inputs), flush=True)
    store(output / "predictions.json", estimates)
    result_rows = {"raw_M": [], "M_fusion": [], "S_fusion": []}
    for item in estimates:
        photo = item["photo"]
        ref = refs[photo]
        regions = small[photo]["guesses"]
        if role == "development":
            regions = [{**r, "fused_g": (1 - CONTEXT_SHARE) * r["grams_estimate"] + CONTEXT_SHARE * r["context_grams"]}
                       for r in regions]
        result_rows["raw_M"].append(native_arm(ref, item["regions"], "grams_estimate"))
        result_rows["M_fusion"].append(native_arm(ref, item["regions"], "fused_g"))
        result_rows["S_fusion"].append(native_arm(ref, regions, "fused_g"))
    scores = {arm: summary(rows) for arm, rows in result_rows.items()}
    deltas = {arm: comparison(result_rows["M_fusion"], result_rows[arm]) for arm in ("S_fusion", "raw_M")}
    passed = (scores["M_fusion"][METRIC] < scores["S_fusion"][METRIC]
              and deltas["raw_M"]["all_dishes_including_false_positives"]["group_bootstrap_95_g"][1] < 0)
    store(output / "results.json", {"arms": scores, "M_fusion_minus": deltas, "gate": passed})
    store(output / "lock.json", {k + "_sha256": file_sha256(output / (k + ".json"))
                                 for k in ("plan", "image_manifest", "predictions", "results")})
    print({arm: round(x[METRIC], 2) for arm, x in scores.items()}, "passed", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "external"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.role, args.output)
