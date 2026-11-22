"""Atomically install the fixed validation-selected mass checkpoint, preserving conflicts."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.mass import load_mass_checkpoint
from foodcal.runtime import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/food_mass_v1")
    parser.add_argument("--output", default="models/food_mass")
    args = parser.parse_args()
    run, destination = Path(args.run), Path(args.output).resolve()
    if not destination.is_relative_to(ROOT / "models"):
        parser.error("Deployment must stay under models")
    source = run / "best.pt"
    summary = json.loads((run / "training_complete.json").read_text())
    model, metadata = load_mass_checkpoint(source)
    digest = file_sha256(source)
    if digest != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after validation selection")
    if metadata["validation"]["mae_grams"] >= summary["constant_train_median_baseline"]["mae_grams"]:
        raise ValueError("Model does not beat its training-only constant baseline on validation")
    target = destination / "best.pt"
    if target.exists() and file_sha256(target) != digest:
        parser.error("A different model is already deployed; preserve it and choose a new output")
    destination.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = destination / "best.pt.part"
        shutil.copyfile(source, temporary)
        if file_sha256(temporary) != digest:
            raise ValueError("Checkpoint copy failed verification")
        temporary.replace(target)
    provenance = {"model_id": "foodcal-nutrition5k-mass-v1", "checkpoint_sha256": digest,
                  "training_run": str(run), "target_scope": "meal_total",
                  "dataset": "Nutrition5k", "dataset_license": "CC-BY-4.0",
                  "manifest_sha256": metadata["manifest_sha256"],
                  "selection": "validation_MAE_only; no test-driven model selection",
                  "validation": metadata["validation"],
                  "not_supported": ["per_dish_weight_allocation", "precise_weighing", "confidence_intervals"]}
    provenance_path = destination / "provenance.json"
    if not provenance_path.exists():
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"deployed": str(target), "checkpoint_sha256": digest, "target_scope": "meal_total"}))


if __name__ == "__main__":
    main()
