"""Evaluate the frozen validation-selected mass model, without fitting or tuning."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch

from foodcal.mass import load_mass_checkpoint, mass_transform
from foodcal.model import resolve_device
from foodcal.runtime import file_sha256


def summarize(predicted, truth):
    difference = np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    absolute = np.abs(difference)
    return {"count": len(truth), "mae_grams": float(absolute.mean()),
            "rmse_grams": float(np.sqrt(np.mean(difference ** 2))),
            "median_absolute_error_grams": float(np.median(absolute)),
            "mape_percent": float(np.mean(absolute / truth) * 100)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/food_mass_v1")
    parser.add_argument("--manifest", default="data/processed/nutrition5k_mass_v1/manifest.csv")
    parser.add_argument("--output", default="runs/food_mass_v1/evaluation")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    run, manifest, output = Path(args.run), Path(args.manifest), Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new output under runs; never overwrite test evidence")
    trained = json.loads((run / "training_complete.json").read_text())
    checkpoint = run / "best.pt"
    if file_sha256(checkpoint) != trained["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the one fixed before test evaluation")
    device = resolve_device(args.device)
    torch.set_num_threads(5)
    model, metadata = load_mass_checkpoint(checkpoint, device)
    if file_sha256(manifest) != metadata["manifest_sha256"]:
        raise ValueError("Dataset differs from the frozen training manifest")
    if metadata["training"].get("test_used_for_selection") is not False:
        raise ValueError("No validation-only selection evidence")
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if row["split"] in ("val", "test")]
    if any(row["official_split"] != ("test" if row["split"] == "test" else "train") for row in selected):
        raise ValueError("Evaluation violates the original source split")
    train_median = float(np.median([float(row["total_mass_grams"]) for row in rows if row["split"] == "train"]))
    tracked = {"checkpoint": checkpoint, "selection": run / "selection.json",
               "training_complete": run / "training_complete.json", "manifest": manifest,
               "mass_implementation": ROOT / "foodcal/mass.py", "evaluator": Path(__file__)}
    hashes = {name: file_sha256(path) for name, path in tracked.items()}
    output.mkdir(parents=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "assets": hashes,
                "scope": "Frozen whole-plate RGB mass prediction; no per-region mass or calorie evaluation",
                "selection": metadata["training"], "input_counts": {split: sum(row["split"] == split for row in selected) for split in ("val", "test")},
                "test_policy": "All eligible official depth-test images, one frozen validation-selected checkpoint; no fitting"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    predictions, transform = [], mass_transform()
    with torch.inference_mode():
        for offset in range(0, len(selected), 64):
            batch = selected[offset:offset + 64]
            images = []
            for row in batch:
                path = ROOT / row["image_path"]
                if file_sha256(path) != row["sha256"]:
                    raise ValueError("Evaluation image changed: " + row["dish_id"])
                with Image.open(path) as image:
                    images.append(transform(image))
            estimates = model(torch.stack(images).to(device)).cpu().tolist()
            predictions.extend({"dish_id": row["dish_id"], "split": row["split"], "image_sha256": row["sha256"],
                                "measured_grams": float(row["total_mass_grams"]), "predicted_grams": prediction}
                               for row, prediction in zip(batch, estimates))
    report = {"target_scope": "meal_total", "mass_source": "model_prediction", "splits": {},
              "train_median_baseline_grams": train_median,
              "limitations": ["No per-food allocation", "Nutrition5k overhead domain only", "No calibrated confidence interval", "Not a scale measurement"]}
    for split in ("val", "test"):
        subset = [row for row in predictions if row["split"] == split]
        truth = np.array([row["measured_grams"] for row in subset])
        predicted = np.array([row["predicted_grams"] for row in subset])
        report["splits"][split] = {"model": summarize(predicted, truth),
            "constant_train_median_baseline": summarize(np.full(len(subset), train_median), truth)}
    # Cross-device kernels need not be bit-identical; reject a material mismatch.
    if abs(report["splits"]["val"]["model"]["mae_grams"] - metadata["validation"]["mae_grams"]) > .05:
        raise ValueError("Saved checkpoint does not reproduce its selected validation MAE")
    for name, path in tracked.items():
        if file_sha256(path) != hashes[name]:
            raise ValueError("Tracked asset changed during evaluation: " + name)
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    completion = {"complete": True, "protocol_sha256": file_sha256(output / "protocol.json"),
                  "predictions_sha256": file_sha256(output / "predictions.csv"),
                  "metrics_sha256": file_sha256(output / "metrics.json")}
    (output / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
