"""Independently replay fixed FPB samples; never select a model from test data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from foodcal.fpb import FPBFoodWeightEstimator, postprocess, sha256_file
from foodcal.instance_mass import box_iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/fpb_inference_v1/replay_verification.json")
    args = parser.parse_args()
    samples = ROOT / "runs/per_dish_weight_candidates_v2/fpb_samples_v1"
    manifest = json.loads((samples / "manifest.json").read_text())
    frozen = {row["sample_id"]: row for row in manifest["samples"]}
    folder = ROOT / "runs/fpb_inference_v1"
    predictions = json.loads((folder / "predictions.json").read_text())
    model = FPBFoodWeightEstimator(ROOT / "models/fpb-food-weight", "cpu")
    report = {"scope": "Five frozen upstream sample replays plus two Chinese illustrations; physical-portion independence not established. Not a Chinese accuracy benchmark or model-selection score.",
              "model": model.metadata, "checks": [], "samples": [], "matches": []}
    for example in predictions["examples"]:
        path = ROOT / example["image"]
        assert sha256_file(path) == example["image_sha256"]
        if example["sample_id"] in frozen:
            sample = frozen[example["sample_id"]]
            for receipt in sample["receipts"]:
                assert sha256_file(ROOT / receipt["local_path"]) == receipt["sha256"]
        with np.load(folder / example["raw_output"], allow_pickle=False) as raw:
            import torch
            prediction = torch.from_numpy(raw["prediction"])
        assert tuple(prediction.shape) == (1, 143, 8400)
        from_saved = postprocess(prediction, {int(k): v for k, v in
            json.loads((model.model_dir / "config.json").read_text())["id2label"].items()}, example["geometry"])
        assert from_saved == example["regions"]
        actual = model.predict(Image.open(path), max_regions=300)["regions"]
        assert len(actual) == len(from_saved)
        for a, b in zip(actual, from_saved):
            assert a["anchor_index"] == b["anchor_index"]
            assert a["source_class_id"] == b["source_class_id"]
            assert np.allclose(a["bbox"], b["bbox"], rtol=0., atol=1e-7)
            assert abs(a["score"] - b["score"]) < 1e-6
            assert a["grams_estimate"] is not None and abs(a["grams_estimate"] - b["grams_estimate"]) < 1e-4
            # Check the untransformed mass channel of the exact retained anchor.
            assert b["grams_estimate"] == float(prediction[0, 4, b["anchor_index"]])
        row = {"sample_id": example["sample_id"], "predictions": len(actual), "fresh_cpu_replay_equal": True}
        if example["sample_id"] in frozen:
            truths = frozen[example["sample_id"]]["food_instances"]
            pairs = []
            for i, truth in enumerate(truths):
                w, h = example["geometry"]["width"], example["geometry"]["height"]
                box = [v / (w if n % 2 == 0 else h) for n, v in enumerate(truth["bbox_pixels_xyxy"])]
                for j, pred in enumerate(actual):
                    overlap = box_iou(box, pred["bbox"])
                    if truth["source_class_id"] == pred["source_class_id"] and overlap >= .5:
                        pairs.append((overlap, i, j))
            used_truth, used_pred = set(), set()
            for overlap, i, j in sorted(pairs, reverse=True):
                if i in used_truth or j in used_pred:
                    continue
                used_truth.add(i); used_pred.add(j)
                measured, predicted = truths[i]["measured_grams"], actual[j]["grams_estimate"]
                report["matches"].append({"sample_id": row["sample_id"], "source_class": actual[j]["source_class"],
                    "iou": overlap, "measured_grams": measured, "predicted_grams": predicted,
                    "absolute_error_grams": abs(measured - predicted)})
            row.update(ground_truth=len(truths), matched=len(used_truth),
                       false_positive=len(actual) - len(used_pred), missed=len(truths) - len(used_truth))
        report["samples"].append(row)
    report["checks"] = ["source_image_and_weighed_label_hashes", "raw_143_channel_shape",
                        "exact_anchor_mass_channel_alignment", "saved_postprocessing_replay",
                        "fresh_safetensors_cpu_inference", "class_and_IoU_0.5_one_to_one_matching"]
    report["passed"] = True
    report["matched_only_mae_grams"] = sum(row["absolute_error_grams"] for row in report["matches"]) / len(report["matches"])
    report["limitation"] = "Matched-only error omits missed and false-positive foods; all counts are included above. No thresholds, aliases, prompt or model are selected using these sample errors."
    output = ROOT / args.output
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": True, "samples": report["samples"],
                      "matched_only_mae_grams": report["matched_only_mae_grams"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
