"""Evaluate one frozen ECUSTFD ROI/class regressor; never deploy or tune it."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from foodcal.portion_mass import load_portion_checkpoint
from foodcal.model import resolve_device
from foodcal.runtime import file_sha256
from train_portion_mass import read_manifest, metrics, extract, train_medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/portion_mass_v1")
    parser.add_argument("--manifest", default="data/processed/ecustfd_portion_mass_v1/manifest.csv")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", default="runs/portion_mass_v1/evaluation")
    args = parser.parse_args()
    run, output = Path(args.run), Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new evaluation path; preserve prior evidence")
    complete = json.loads((run / "training_complete.json").read_text())
    checkpoint = run / "best.pt"
    for key, name in (("checkpoint_sha256", "best.pt"), ("protocol_sha256", "protocol.json"),
                      ("features_sha256", "features.pt"), ("selection_sha256", "selection.json")):
        if file_sha256(run / name) != complete[key]:
            raise ValueError("Frozen selection asset changed: " + name)
    if not complete["complete"] or complete["test_evaluated"] or complete["deployed"]:
        raise ValueError("Need a completed validation-only research training run")
    rows, classes, manifest_sha = read_manifest(args.manifest)
    model, metadata = load_portion_checkpoint(checkpoint)
    if metadata["manifest_sha256"] != manifest_sha or metadata["class_names"] != classes:
        raise ValueError("Frozen target data/classes changed")
    medians = train_medians(rows, classes)
    if medians != metadata["baseline"]:
        raise ValueError("Baseline no longer matches training-only medians")
    train_protocol = json.loads((run / "protocol.json").read_text())
    tracked = {"manifest": Path(args.manifest), "checkpoint": checkpoint,
        "implementation": ROOT / "foodcal/portion_mass.py", "trainer": ROOT / "scripts/train_portion_mass.py",
        "evaluator": Path(__file__), "cache": run / "features.pt"}
    hashes = {key: file_sha256(path) for key, path in tracked.items()}
    for key in ("implementation", "trainer"):
        if hashes[key] != train_protocol["assets"][key]:
            raise ValueError("Training implementation changed before final test")
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "assets": hashes,
        "target_scope": metadata["target_scope"], "usage_status": metadata["usage_status"],
        "selection": "Frozen validation-only checkpoint; test only reports generalization",
        "baseline": "Same train-only per-class medians; no refitting",
        "test_policy": "No retuning, threshold changes, or deployment after scoring",
        "limitations": train_protocol["limitations"], "device": args.device}
    output.mkdir(parents=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.set_num_threads(4)
    cache = torch.load(run / "features.pt", map_location="cpu", weights_only=True)
    index = {key: n for n, key in enumerate(cache["instance_ids"])}
    if set(cache["splits"]) != {"train", "val"}:
        raise ValueError("Training cache must not include final test features")
    report, saved = {}, {}
    for split in ("val", "test"):
        selected = [row for row in rows if row["split"] == split]
        if split == "val":
            x = cache["features"][[index[row["instance_id"]] for row in selected]].float()
        else:
            model.to(resolve_device(args.device)).eval()
            x = extract(model, selected, resolve_device(args.device), 64)
            model.cpu()
        class_indices = torch.tensor([classes.index(row["class_name"]) for row in selected], dtype=torch.int64)
        with torch.inference_mode():
            predicted = model.grams_from_features(x, class_indices).numpy()
        truth = np.array([float(row["measured_grams"]) for row in selected])
        baseline = np.array([medians["class_median_grams"][row["class_name"]] for row in selected])
        score, base_score = metrics(predicted, truth, selected), metrics(baseline, truth, selected)
        if split == "val" and abs(score["mae_grams"] - metadata["validation"]["mae_grams"]) > .001:
            raise ValueError("Frozen validation predictions do not reproduce")
        report[split] = {"model": score, "class_median_baseline": base_score,
                         "beats_baseline": score["mae_grams"] < base_score["mae_grams"],
                         "missing_classes": sorted(set(classes) - {row["class_name"] for row in selected})}
        saved[split] = {"instance_ids": np.array([row["instance_id"] for row in selected]),
            "class_names": np.array([row["class_name"] for row in selected]),
            "physical_group_ids": np.array([row["physical_group_id"] for row in selected]),
            "features": x.numpy(), "predicted": predicted, "truth": truth, "baseline": baseline}
    for key, path in tracked.items():
        if file_sha256(path) != hashes[key]:
            raise ValueError("Frozen evaluation asset changed: " + key)
    for path, expected in {(row["image_path"], row["image_sha256"]) for row in rows if row["split"] in ("val", "test")}:
        if file_sha256(ROOT / path) != expected:
            raise ValueError("Evaluation source RGB changed during inference")
    for split, arrays in saved.items():
        np.savez(output / (split + "_predictions.npz"), **arrays)
    report = {"splits": report, "deployed": False, "research_only": True,
        "target_scope": metadata["target_scope"], "checkpoint_sha256": hashes["checkpoint"],
        "conclusion": "Report baseline failure honestly; no test-driven retuning or deployment", "limitations": train_protocol["limitations"]}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    completion = {"complete": True, "deployed": False, "protocol_sha256": file_sha256(output / "protocol.json"),
        "metrics_sha256": file_sha256(output / "metrics.json"),
        "validation_predictions_sha256": file_sha256(output / "val_predictions.npz"),
        "test_predictions_sha256": file_sha256(output / "test_predictions.npz"),
        "checkpoint_sha256": hashes["checkpoint"]}
    (output / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
