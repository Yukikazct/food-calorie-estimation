"""Evaluate one frozen validation-selected ingredient-group mass model.

No head fitting or threshold selection occurs here. The official test set is
first opened only after the selected checkpoint and display threshold exist.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch

from foodcal.components import TARGET_SCOPE, load_component_checkpoint
from foodcal.mass import mass_transform
from foodcal.model import resolve_device
from foodcal.runtime import file_sha256
from train_food_components import read_sources


def summarize(predicted, truth, groups):
    absolute = np.abs(np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64))
    return {"count": len(absolute), "group_count": len(groups),
            "group_l1_mae_grams": float(np.mean(np.sum(absolute, axis=1))),
            "per_group_mae_grams": {group["id"]: float(np.mean(absolute[:, index]))
                                    for index, group in enumerate(groups)}}


def display_presence(shares, truth, groups, threshold):
    indices = [i for i, group in enumerate(groups) if group["id"] != "other"]
    predicted, actual = shares[:, indices] >= threshold, truth[:, indices] >= 5.
    tp = int((predicted & actual).sum()); fp = int((predicted & ~actual).sum()); fn = int((~predicted & actual).sum())
    return {"share_threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "truth": "measured_group_mass_at_least_5g_excluding_other"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/food_components_v1")
    parser.add_argument("--records", default="data/processed/nutrition5k_components_v1/records.jsonl")
    parser.add_argument("--taxonomy", default="data/processed/nutrition5k_components_v1/taxonomy.json")
    parser.add_argument("--features", default="runs/food_mass_v1/features.pt")
    parser.add_argument("--total-checkpoint", default="models/food_mass/best.pt")
    parser.add_argument("--output", default="runs/food_components_v1/evaluation")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    run, output = Path(args.run), Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new output under runs; preserve prior test evidence")
    if (run / "test_predictions.npz").exists():
        parser.error("Frozen run already has test predictions; preserve them rather than overwrite")
    trained = json.loads((run / "training_complete.json").read_text())
    checkpoint = run / "best.pt"
    if not trained.get("complete") or file_sha256(checkpoint) != trained["checkpoint_sha256"]:
        raise ValueError("Checkpoint not frozen by a completed validation-only training run")
    if file_sha256(run / "selection.json") != trained["selection_sha256"]:
        raise ValueError("Selection record changed before test evaluation")
    records, groups, source_hashes = read_sources(args.records, args.taxonomy)
    device = resolve_device(args.device)
    torch.set_num_threads(5)
    model, metadata = load_component_checkpoint(checkpoint, args.total_checkpoint, device,
                                                require_improvement=False)
    if (any(metadata[key] != source_hashes[key] for key in source_hashes)
            or metadata["food_groups"] != groups or metadata["features_sha256"] != file_sha256(args.features)):
        raise ValueError("Component data or frozen feature cache changed after training")
    selected = [row for row in records if row["split"] in ("val", "test")]
    if not selected or set(row["split"] for row in selected) != {"val", "test"}:
        raise ValueError("Need fixed validation and official test records")
    tracked = {"checkpoint": checkpoint, "selection": run / "selection.json",
               "training_complete": run / "training_complete.json", "training_protocol": run / "protocol.json",
               "records": Path(args.records), "taxonomy": Path(args.taxonomy), "features": Path(args.features),
               "total_checkpoint": Path(args.total_checkpoint), "component_implementation": ROOT / "foodcal/components.py",
               "mass_implementation": ROOT / "foodcal/mass.py", "evaluator": Path(__file__),
               "trainer": ROOT / "scripts/train_food_components.py"}
    hashes = {name: file_sha256(path) for name, path in tracked.items()}
    training_protocol = json.loads((run / "protocol.json").read_text())
    correction_path = run / "selection_policy_correction.json"
    correction = None
    if correction_path.exists():
        correction = json.loads(correction_path.read_text())
        original_source = (run / correction["original_source_snapshot"]).read_bytes()
        current_source = (ROOT / "scripts/train_food_components.py").read_bytes()
        before, after = correction["original_deployment_gate"].encode(), correction["corrected_deployment_gate"].encode()
        if (correction.get("test_evaluated_at_correction") is not False
                or hashlib.sha256(original_source).hexdigest() != training_protocol["assets"]["trainer"]
                or hashlib.sha256(original_source).hexdigest() != correction["original_source_sha256"]
                or hashlib.sha256(current_source).hexdigest() != correction["corrected_source_sha256"]
                or original_source.count(before) != 1 or original_source.replace(before, after) != current_source):
            raise ValueError("Invalid source snapshot or declaration-only selection policy correction")
        tracked["selection_policy_correction"] = correction_path
        tracked["original_training_source"] = run / correction["original_source_snapshot"]
        hashes["selection_policy_correction"] = file_sha256(correction_path)
        hashes["original_training_source"] = file_sha256(tracked["original_training_source"])
    for name in ("records", "taxonomy", "features", "total_checkpoint", "component_implementation", "mass_implementation", "trainer"):
        if hashes[name] != training_protocol["assets"][name]:
            if name != "trainer" or correction is None:
                raise ValueError("Training asset changed before final evaluation: " + name)
    threshold = metadata["display_share_threshold"]
    output.mkdir(parents=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "assets": hashes,
                "target_scope": TARGET_SCOPE, "display_share_threshold_fixed_before_test": threshold,
                "scope": "Whole-image measured ingredient-group aggregates, not individual Chinese dishes or detection boxes",
                "counts": {split: sum(row["split"] == split for row in selected) for split in ("val", "test")},
                "test_policy": "All eligible official depth-test images, fixed head and threshold, no fitting or tuning",
                "deployment_gate": correction["corrected_deployment_gate"] if correction else training_protocol["deployment_gate"]}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    cache = torch.load(args.features, map_location="cpu", weights_only=True)
    feature_lookup = {identifier: value for identifier, split, value in zip(cache["dish_ids"], cache["splits"], cache["features"])
                      if split == "val"}
    transform, predictions = mass_transform(), []
    with torch.inference_mode():
        for split in ("val", "test"):
            subset = [row for row in selected if row["split"] == split]
            for offset in range(0, len(subset), 64):
                batch = subset[offset:offset + 64]
                if split == "val":
                    features = torch.stack([feature_lookup[row["dish_id"]] for row in batch]).to(device)
                else:
                    images = []
                    for row in batch:
                        path = ROOT / row["image_path"]
                        raw = path.read_bytes()
                        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                            raise ValueError("Test source image changed: " + row["dish_id"])
                        with Image.open(io.BytesIO(raw)) as image:
                            images.append(transform(image))
                    features = model.total_model.extract(torch.stack(images).to(device))
                totals, shares = model.decompose_features(features)
                totals, shares = totals.cpu().numpy(), shares.cpu().numpy()
                for row, total, share in zip(batch, totals, shares):
                    predictions.append({"dish_id": row["dish_id"], "split": split,
                                        "measured_grams": row["masses_grams"],
                                        "predicted_grams": (float(total) * share).tolist(),
                                        "predicted_shares": share.tolist(),
                                        "predicted_total_grams": float(total),
                                        "measured_total_grams": row["total_mass_grams"]})
                print(json.dumps({"stage": "evaluate_component_model", "split": split,
                                  "processed": min(offset + 64, len(subset)), "total": len(subset)}), flush=True)
    report = {"target_scope": TARGET_SCOPE, "mass_source": "model_prediction", "splits": {},
              "food_groups": groups, "display_share_threshold": threshold,
              "limitations": ["Whole-image ingredient-group totals, not per-dish or per-box weights",
                              "Shares are mass fractions, not correctness probabilities",
                              "Total mass is predicted by a separately frozen model",
                              "Nutrition5k overhead domain; no validated Chinese-canteen error or calibrated interval",
                              "Original ingredient sums and measured total mass are not forcibly reconciled"]}
    mean_share = np.asarray(metadata["train_mean_shares"], dtype=np.float64)
    for split in ("val", "test"):
        subset = [row for row in predictions if row["split"] == split]
        truth = np.array([row["measured_grams"] for row in subset])
        predicted = np.array([row["predicted_grams"] for row in subset])
        shares = np.array([row["predicted_shares"] for row in subset])
        totals = np.array([row["predicted_total_grams"] for row in subset])
        model_metrics = summarize(predicted, truth, groups)
        baseline_metrics = summarize(totals[:, None] * mean_share[None, :], truth, groups)
        report["splits"][split] = {"model": model_metrics, "train_mean_share_baseline": baseline_metrics,
            "beats_baseline": model_metrics["group_l1_mae_grams"] < baseline_metrics["group_l1_mae_grams"],
            "display_presence": display_presence(shares, truth, groups, threshold)}
    if abs(report["splits"]["val"]["model"]["group_l1_mae_grams"] - metadata["validation"]["group_l1_mae_grams"]) > .05:
        raise ValueError("Frozen checkpoint does not reproduce selected validation group MAE")
    for name, path in tracked.items():
        if file_sha256(path) != hashes[name]:
            raise ValueError("Tracked asset changed during final evaluation: " + name)
    report["deployment_allowed"] = report["splits"]["val"]["beats_baseline"]
    np.savez(output / "predictions.npz", dish_ids=np.array([row["dish_id"] for row in predictions]),
             splits=np.array([row["split"] for row in predictions]),
             measured_grams=np.array([row["measured_grams"] for row in predictions]),
             predicted_grams=np.array([row["predicted_grams"] for row in predictions]),
             predicted_shares=np.array([row["predicted_shares"] for row in predictions]),
             predicted_total_grams=np.array([row["predicted_total_grams"] for row in predictions]),
             train_mean_shares=mean_share, group_ids=np.array([row["id"] for row in groups]))
    test_rows = [row for row in predictions if row["split"] == "test"]
    test_totals = np.array([row["predicted_total_grams"] for row in test_rows])
    np.savez(run / "test_predictions.npz", dish_ids=np.array([row["dish_id"] for row in test_rows]),
             predicted_shares=np.array([row["predicted_shares"] for row in test_rows]),
             predicted_grams=np.array([row["predicted_grams"] for row in test_rows]),
             measured_grams=np.array([row["measured_grams"] for row in test_rows]),
             predicted_total_grams=test_totals, baseline_grams=test_totals[:, None] * mean_share[None, :])
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    completion = {"complete": True, "protocol_sha256": file_sha256(output / "protocol.json"),
                  "predictions_sha256": file_sha256(output / "predictions.npz"),
                  "test_predictions_sha256": file_sha256(run / "test_predictions.npz"),
                  "metrics_sha256": file_sha256(output / "metrics.json"), "checkpoint_sha256": file_sha256(checkpoint)}
    (output / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    if args.deploy:
        if not report["deployment_allowed"]:
            raise ValueError("Model failed the predeclared baseline gate; evidence saved, no deployment")
        destination = ROOT / "models/food_components"
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / "best.pt"
        if target.exists() and file_sha256(target) != completion["checkpoint_sha256"]:
            raise ValueError("Existing different deployed component weights preserved; choose a reviewed new version")
        pending = destination / "best.pt.part"
        shutil.copyfile(checkpoint, pending)
        if file_sha256(pending) != completion["checkpoint_sha256"]:
            raise ValueError("Component deployment copy failed hash verification")
        pending.replace(target)
        provenance = {"format": "foodcal-component-mass-deployment", "version": 1,
                      "target_scope": TARGET_SCOPE, "checkpoint_sha256": file_sha256(target),
                      "total_checkpoint_sha256": metadata["total_checkpoint_sha256"],
                      "records_sha256": metadata["records_sha256"], "taxonomy_sha256": metadata["taxonomy_sha256"],
                      "training_run": str(run), "evaluation": str(output.relative_to(ROOT)),
                      "evaluation_complete_sha256": file_sha256(output / "complete.json"),
                      "selection_policy": "Validation-only head, threshold and deployment selection; final test reports generalization only; no retuning",
                      "deployment_gate_passed": True, "metrics": report["splits"]}
        (destination / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
