"""Replay the served CPU fusion on the locked 85-photo external FPB cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.fpb import FPBFoodWeightEstimator
from foodcal.fused_portion import FusedPortionEstimator, CONTEXT_SHARE
from foodcal.instance_mass import box_iou
from foodcal.runtime import file_sha256
from study_fpb_detected_mass import OUT as FROZEN, match, paired_delta, read, scores

DEFAULT = ROOT / "runs/fpb_fusion_web_v1/cpu_external"


def store(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def checked_archive():
    archive = FROZEN / "external_predictions.json"
    receipt = read(FROZEN / "external.json")
    if (receipt["predictions_sha256"] != file_sha256(archive)
            or receipt["selection_sha256"] != file_sha256(FROZEN / "selection.json")
            or read(FROZEN / "selection.json")["selected_share"] != CONTEXT_SHARE):
        raise ValueError("The source role or the selected model has changed")
    return archive


def predict(output):
    # Deliberately pass only source files and hashes to the prediction loop.
    archive = checked_archive()
    cohort = [{k:r[k] for k in ("photo","path","sha256","group")} for r in read(archive)]
    output.mkdir(parents=True, exist_ok=False)
    store(output/"plan.json", {"photos":len(cohort),"source_sha256":file_sha256(archive),
          "cohort":cohort,"method":"Default CPU FPB inference on source image and CPU web head on each returned box. "
          "Seal predictions before reading any reference box or grams for comparison."})
    torch.set_num_threads(2)
    detector = FPBFoodWeightEstimator(device="cpu")
    fusion = FusedPortionEstimator()
    observations = []
    for photo in cohort:
        path = ROOT / photo["path"]
        if file_sha256(path) != photo["sha256"]:
            raise ValueError("Unexpected source image")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        detected = detector.predict(image)
        guesses = []
        for row in detected["regions"]:
            grams = row["grams_estimate"]
            context = fusion.compare_region(image, row["bbox"], grams) if grams is not None else None
            guesses.append(row | {"fused_g":context["estimated_g"] if context else None})
        observations.append({"photo":photo["photo"], "guesses":guesses, "selection":detected["selection"]})
        if len(observations) % 10 == 0:
            print("Processed",len(observations),"/",len(cohort),flush=True)
    store(output/"predictions.json",observations)
    store(output/"lock.json", {"plan_sha256":file_sha256(output/"plan.json"),
          "predictions_sha256":file_sha256(output/"predictions.json"),"device":"cpu"})


def score(output):
    archive = checked_archive()
    lock = read(output/"lock.json")
    assert file_sha256(output/"plan.json") == lock["plan_sha256"]
    assert file_sha256(output/"predictions.json") == lock["predictions_sha256"]
    rows = read(output/"predictions.json")
    frozen = read(archive)
    assert [r["photo"] for r in rows] == [r["photo"] for r in frozen]
    counts, all_scores, groups = Counter(), [], []
    maximum_diff = 0.
    minimum_iou = 1.
    for row, ref in zip(rows, frozen, strict=True):
        proposals, reference = row["guesses"], ref["guesses"]
        counts["photos"] += 1
        counts["empty_photos"] += not proposals
        counts["detected"] += len(proposals)
        counts["truncated"] += row["selection"]["truncated"]
        reconciliation = match(reference, proposals)
        counts["upstream_detections_matched"] += len(reconciliation)
        for m in reconciliation:
            a, b = reference[m["truth"]], proposals[m["guess"]]
            estimated_mps = (1.-CONTEXT_SHARE)*a["grams_estimate"] + CONTEXT_SHARE*a["context_grams"]
            maximum_diff = max(maximum_diff, abs(estimated_mps-b["fused_g"]))
            minimum_iou = min(minimum_iou, box_iou(a["bbox"],b["bbox"]))
        for hit in match(ref["truth"], proposals):
            actual, guess = ref["truth"][hit["truth"]], proposals[hit["guess"]]
            if actual["measured_grams"] is None or guess["fused_g"] is None:
                continue
            groups.append(ref["group"])
            all_scores.append([abs(guess[k]-actual["measured_grams"]) for k in ("grams_estimate", "fused_g")])
    error = np.asarray(all_scores)
    report = {"coverage": dict(counts),"paired_positive_weighed_boxes":len(groups),
              "raw_cpu":scores(error[:,0],groups),"fused_cpu":scores(error[:,1],groups),
              "fused_minus_original":paired_delta(error[:,1]-error[:,0],groups),
              "max_same_detection_cpu_vs_prior_mps_blend_g":maximum_diff,
              "min_same_detection_cpu_vs_prior_mps_box_iou":minimum_iou,
              "cpu_predictions_sha256":lock["predictions_sha256"],
              "scope":"All FPB detector boxes on the historical external cohort; no open vocabulary model, "
                      "human name confirmation or nutrition step in this 85-photo regression-head comparison."}
    saved = output/"verification.json"
    if saved.exists():
        if read(saved) != report:
            raise ValueError("Recorded statistics differ from replay of the locked CPU predictions")
    else:
        store(saved,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("predict","score"))
    parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args()
    (predict if args.phase=="predict" else score)(args.output)
