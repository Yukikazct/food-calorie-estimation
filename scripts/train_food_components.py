"""Fit measured ingredient-group mass shares from frozen real image features.

The six choices and stopping rule are fixed before training. Official test
images/features are never opened here. Whole-plate mass weights stay frozen.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from foodcal.components import ARCHITECTURE, TARGET_SCOPE, share_head, validate_groups
from foodcal.mass import load_mass_checkpoint
from foodcal.runtime import file_sha256


def read_sources(records_path, taxonomy_path):
    records_raw, taxonomy_raw = Path(records_path).read_bytes(), Path(taxonomy_path).read_bytes()
    taxonomy = json.loads(taxonomy_raw)
    groups = validate_groups(taxonomy.get("food_groups"))
    records = [json.loads(line) for line in records_raw.decode().splitlines() if line.strip()]
    if not records:
        raise ValueError("没有食材重量记录")
    seen, source_groups, image_hashes = set(), {}, {}
    for row in records:
        identifier = row.get("dish_id")
        masses = row.get("masses_grams")
        if not isinstance(identifier, str) or identifier in seen:
            raise ValueError("餐盘ID无效或重复")
        seen.add(identifier)
        if row.get("split") not in ("train", "val", "test"):
            raise ValueError("原始划分无效")
        if row.get("official_split") != ("test" if row["split"] == "test" else "train"):
            raise ValueError("不能更改原始Nutrition5k训练和测试划分")
        for table, key in ((source_groups, row.get("group_id")), (image_hashes, row.get("sha256"))):
            if not isinstance(key, str) or not key:
                raise ValueError("食材记录缺少原始分组或图片哈希")
            if key in table and table[key] != row["split"]:
                raise ValueError("同源餐盘或重复图片不能跨划分")
            table[key] = row["split"]
        if (not isinstance(masses, list) or len(masses) != len(groups)
                or any(type(value) not in (int, float) or not np.isfinite(value) or value < 0 for value in masses)
                or sum(masses) <= 0):
            raise ValueError("实测食材组重量无效")
        total = row.get("total_mass_grams")
        if type(total) not in (int, float) or not np.isfinite(total) or not 0 < total <= 5000:
            raise ValueError("原始整盘实测重量无效")
        component_sum = row.get("component_mass_sum_grams", sum(masses))
        if not np.isclose(component_sum, sum(masses), rtol=0, atol=.0001):
            raise ValueError("配料实测重量和与记录不一致")
    return records, groups, {"records_sha256": hashlib.sha256(records_raw).hexdigest(),
                             "taxonomy_sha256": hashlib.sha256(taxonomy_raw).hexdigest()}


def group_metrics(predicted, truth, groups):
    absolute = np.abs(np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64))
    return {"count": len(absolute), "group_count": len(groups),
            "group_l1_mae_grams": float(absolute.sum(1).mean()),
            "per_group_mae_grams": {row["id"]: float(value) for row, value in zip(groups, absolute.mean(0))}}


def presence_metrics(shares, truth, groups, threshold):
    # Other is always shown as residual, so it is excluded from display F1.
    mask = np.array([row["id"] != "other" for row in groups])
    positive = np.asarray(truth)[:, mask] >= 5.
    predicted = np.asarray(shares)[:, mask] >= threshold
    tp, fp, fn = (int(np.logical_and(predicted, positive).sum()),
                  int(np.logical_and(predicted, ~positive).sum()),
                  int(np.logical_and(~predicted, positive).sum()))
    return {"share_threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", default="data/processed/nutrition5k_components_v1/records.jsonl")
    parser.add_argument("--taxonomy", default="data/processed/nutrition5k_components_v1/taxonomy.json")
    parser.add_argument("--features", default="runs/food_mass_v1/features.pt")
    parser.add_argument("--total-checkpoint", default="models/food_mass/best.pt")
    parser.add_argument("--output", default="runs/food_components_v1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new output under runs; preserve existing evidence")
    if not 1 <= args.epochs <= 100 or args.batch_size < 1:
        parser.error("Use 1–100 epochs and a positive batch size")
    torch.set_num_threads(5)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    records, groups, source_hashes = read_sources(args.records, args.taxonomy)
    lookup = {row["dish_id"]: row for row in records}
    cache = torch.load(args.features, map_location="cpu", weights_only=True)
    identifiers, splits = cache.get("dish_ids"), cache.get("splits")
    x = cache.get("features")
    if (not isinstance(identifiers, list) or len(set(identifiers)) != len(identifiers)
            or not isinstance(splits, list) or len(splits) != len(identifiers)
            or any(split not in ("train", "val") for split in splits)
            or not isinstance(x, torch.Tensor) or x.shape != (len(identifiers), 576)
            or not torch.isfinite(x).all()):
        raise ValueError("缓存必须仅包含真实train/val图像的576维冻结特征")
    selected = [lookup[identifier] for identifier in identifiers]
    expected = {row["dish_id"] for row in records if row["split"] in ("train", "val")}
    if set(identifiers) != expected or any(row["split"] != split for row, split in zip(selected, splits)):
        raise ValueError("特征缓存和固定分解数据划分不一致")
    total_model, total_metadata = load_mass_checkpoint(args.total_checkpoint, "cpu")
    if cache.get("manifest_sha256") != total_metadata["manifest_sha256"]:
        raise ValueError("冻结特征缓存不属于固定总重模型的原始数据")
    total_truth = torch.tensor([row["total_mass_grams"] for row in selected], dtype=torch.float32)
    if not torch.allclose(cache["grams"].float(), total_truth, atol=.001, rtol=0):
        raise ValueError("整盘实测重量与原冻结缓存不一致")
    x = x.float().clone()
    truth = np.array([row["masses_grams"] for row in selected], dtype=np.float64)
    shares_truth = truth / truth.sum(1, keepdims=True)
    train = torch.tensor([split == "train" for split in splits])
    val = ~train
    if not train.any() or not val.any():
        raise ValueError("必须同时有训练和验证记录")
    with torch.inference_mode():
        predicted_totals = total_model.grams_from_features(x).cpu().numpy()
    standardized_x = ((x - total_model.feature_mean) / total_model.feature_scale).detach().clone()
    targets = torch.tensor(shares_truth, dtype=torch.float32)
    train_indices = torch.where(train)[0]
    val_indices = torch.where(val)[0]
    val_truth = truth[val.numpy()]
    val_totals = predicted_totals[val.numpy()]
    mean_share = shares_truth[train.numpy()].mean(0)
    baseline = group_metrics(val_totals[:, None] * mean_share[None, :], val_truth, groups)
    choices = [{"hidden": hidden, "weight_decay": decay} for hidden in (0, 64, 128) for decay in (.001, .01)]
    thresholds = [.01, .02, .03, .05, .08, .1]
    tracked = {"records": Path(args.records), "taxonomy": Path(args.taxonomy),
               "features": Path(args.features), "total_checkpoint": Path(args.total_checkpoint),
               "component_implementation": ROOT / "foodcal/components.py",
               "mass_implementation": ROOT / "foodcal/mass.py", "trainer": Path(__file__)}
    hashes = {name: file_sha256(path) for name, path in tracked.items()}
    output.mkdir(parents=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "assets": hashes,
                "seed": 42, "target_scope": TARGET_SCOPE,
                "share_target": "measured_group_mass_over_component_mass_sum",
                "share_normalization": "original_group_mass_divided_by_component_mass_sum_not_total_mass",
                "architecture": ARCHITECTURE, "choices": choices,
                "max_epochs": args.epochs, "patience": 15, "batch_size": args.batch_size,
                "learning_rate": .002, "loss": "soft_target_cross_entropy_on_measured_component_shares",
                "selection": "minimum_validation_mean_per_image_sum_all_group_absolute_grams_error_including_other",
                "counts": dict(Counter(splits)), "food_groups": groups,
                "presence_display_thresholds": thresholds, "presence_truth": "measured_group_mass_at_least_5g_excluding_other",
                "test_policy": "No official test images/features used here; freeze checkpoint before separate evaluation",
                "deployment_gate": "model_group_L1_MAE_strictly_below_train_mean_share_baseline_on_validation_only_final_test_reports_generalization",
                "baseline": "mean_training_per_image_component_shares_times_same_fixed_predicted_total_mass"}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    history, best = [], None
    start = time.monotonic()
    for number, choice in enumerate(choices):
        torch.manual_seed(42)
        head = share_head(len(groups), choice["hidden"])
        optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=choice["weight_decay"])
        generator = torch.Generator().manual_seed(42)
        choice_best, bad = float("inf"), 0
        for epoch in range(1, args.epochs + 1):
            head.train()
            permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
            for offset in range(0, len(permutation), args.batch_size):
                indices = permutation[offset:offset + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = head(standardized_x[indices])
                loss = -(targets[indices] * logits.log_softmax(-1)).sum(-1).mean()
                loss.backward(); optimizer.step()
            head.eval()
            with torch.no_grad():
                predicted_shares = head(standardized_x[val_indices]).softmax(-1).cpu().numpy()
            result = group_metrics(predicted_shares * val_totals[:, None], val_truth, groups)
            row = {"choice": number, **choice, "epoch": epoch,
                   "group_l1_mae_grams": result["group_l1_mae_grams"]}
            history.append(row)
            score = result["group_l1_mae_grams"]
            if score < choice_best:
                choice_best, bad = score, 0
                if best is None or score < best["validation"]["group_l1_mae_grams"]:
                    presence = [presence_metrics(predicted_shares, val_truth, groups, threshold) for threshold in thresholds]
                    chosen_threshold = max(presence, key=lambda item: item["micro_f1"])
                    validation = {**result, "train_mean_share_baseline_group_l1_mae_grams": baseline["group_l1_mae_grams"],
                                  "display_presence": chosen_threshold}
                    best = {"format": "foodcal-component-mass", "version": 1, "trained": True,
                            "architecture": ARCHITECTURE, "target_scope": TARGET_SCOPE,
                            "hidden": choice["hidden"], "food_groups": groups,
                            "share_target": "measured_group_mass_over_component_mass_sum",
                            "share_normalization": "original_component_mass_sum",
                            **source_hashes, "features_sha256": hashes["features"],
                            "total_checkpoint_sha256": hashes["total_checkpoint"],
                            "display_share_threshold": chosen_threshold["share_threshold"],
                            "validation": validation,
                            "train_mean_shares": mean_share.tolist(),
                            "training": {"seed": 42, "epoch": epoch, "choice": choice,
                                         "train_count": int(train.sum()), "validation_count": int(val.sum()),
                                         "test_used_for_selection": False, "backbone": "frozen_supervised_total_mass_model_features"},
                            "head_state_dict": {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}}
                    torch.save(best, output / "best.pt")
                    (output / "selection.json").write_text(json.dumps({key: value for key, value in best.items() if key != "head_state_dict"}, ensure_ascii=False, indent=2) + "\n")
                    np.savez(output / "validation_predictions.npz", predicted_shares=predicted_shares,
                             predicted_grams=predicted_shares * val_totals[:, None], measured_grams=val_truth,
                             predicted_total_grams=val_totals, baseline_grams=val_totals[:, None] * mean_share[None, :],
                             dish_ids=np.array([row["dish_id"] for row in selected if row["split"] == "val"]))
            else:
                bad += 1
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"stage": "fit_component_head", **row,
                                  "best_group_l1_mae": best["validation"]["group_l1_mae_grams"]}), flush=True)
            if bad >= 15:
                break
        print(json.dumps({"stage": "choice_finished", "choice": number,
                          "best_validation_group_l1_mae": choice_best}), flush=True)
    for name, path in tracked.items():
        if file_sha256(path) != hashes[name]:
            raise ValueError("Tracked asset changed during training: " + name)
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    report = {"complete": True, "validation": best["validation"], "baseline": baseline,
              "validation_beats_baseline": best["validation"]["group_l1_mae_grams"] < baseline["group_l1_mae_grams"],
              "checkpoint_sha256": file_sha256(output / "best.pt"),
              "selection_sha256": file_sha256(output / "selection.json"),
              "protocol_sha256": file_sha256(output / "protocol.json"),
              "elapsed_seconds": time.monotonic() - start, "test_evaluated": False}
    (output / "training_complete.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
