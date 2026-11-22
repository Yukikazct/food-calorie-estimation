"""Train class-independent, full-context instance mass on measured FPB boxes.

Training/validation only. A frozen final test is evaluated separately after
validation selection; no serving artifact is silently replaced by this script.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from foodcal.chinese import ChineseFoodClassifier, WEIGHTS_SHA256
from foodcal.context_mass import ARCHITECTURE, FEATURE_DIM, PREPROCESSING, ContextMassNetwork, instance_inputs


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def metrics(predicted, truth, rows):
    predicted, truth = np.asarray(predicted, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if predicted.shape != truth.shape or not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError("Mass predictions must be aligned, finite and positive")
    error = np.abs(predicted - truth)
    groups, classes = defaultdict(list), defaultdict(list)
    for value, row in zip(error, rows):
        groups[row["physical_group_id"]].append(float(value))
        classes[row["source_class"]].append(float(value))
    return {"count": len(rows), "mae_grams": float(error.mean()),
            "rmse_grams": float(np.sqrt(np.square(error).mean())),
            "mape_percent": float((error / truth).mean() * 100),
            "group_macro_mae_grams": float(np.mean([np.mean(v) for v in groups.values()])),
            "per_class": {key: {"count": len(values), "mae_grams": float(np.mean(values))} for key, values in sorted(classes.items())}}


class WeighedInstances(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (ROOT / row["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError("Training source image changed")
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != (row["width"], row["height"]) or image.getexif().get(274, 1) != 1:
                raise ValueError("Image pixel orientation/size differs from weighed box")
            return instance_inputs(image.convert("RGB"), row["bbox"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/fpb_instance_mass_v3/records.jsonl")
    parser.add_argument("--output", default="runs/context_mass_v2")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    manifest, output = (ROOT / args.manifest).resolve(), (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs; previous experiments are preserved")
    prepared = json.loads(manifest.with_name("preparation.json").read_text())
    if sha(manifest) != prepared["manifest_sha256"] or prepared["official_test_used"] is not False:
        raise ValueError("Expected a frozen measured-instance manifest from official train only")
    verified = json.loads(manifest.with_name("independent_verification.json").read_text())
    if verified.get("passed") is not True or verified.get("manifest_sha256") != prepared["manifest_sha256"]:
        raise ValueError("Measured data must pass independent source, pixel and split verification first")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    selected = [row for row in rows if row["split"] in ("train", "val")]
    train_rows, val_rows = ([row for row in selected if row["split"] == split] for split in ("train", "val"))
    if min(len(train_rows), len(val_rows)) < 20:
        raise ValueError("Insufficient train/validation instances")
    train_groups = {row["physical_group_id"] for row in train_rows}
    if train_groups & {row["physical_group_id"] for row in val_rows}:
        raise ValueError("Capture group crosses train and validation")
    train_values = [row["measured_grams"] for row in train_rows]
    global_median = float(np.median(train_values))
    per_class = {}
    for row in train_rows:
        per_class.setdefault(row["source_class"], []).append(row["measured_grams"])
    medians = {key: float(np.median(values)) for key, values in per_class.items() if len(values) >= 3}
    truth = [row["measured_grams"] for row in val_rows]
    baselines = {"global_median": metrics([global_median] * len(val_rows), truth, val_rows),
                 "oracle_known_class_median": metrics([medians.get(row["source_class"], global_median) for row in val_rows], truth, val_rows)}
    choices = [{"hidden": hidden, "weight_decay": decay} for hidden in (64, 128) for decay in (.01, .1, 1.)]
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
                "architecture": ARCHITECTURE, "preprocessing": PREPROCESSING,
                "manifest_sha256": sha(manifest), "data_protocol_sha256": sha(manifest.with_name("protocol.json")),
                "backbone_sha256": WEIGHTS_SHA256, "backbone": "external supervised ChineseFoodNet ResNet50, frozen",
                "class_input": False, "mass_target": "individual measured box grams", "test_used_for_selection": False,
                "choices": choices, "epochs": 240, "early_stop_patience": 35, "learning_rate": .001,
                "batch_size": 128, "feature_batch_size": args.batch_size, "extract_device": args.device,
                "loss": "smooth_L1_beta_0.5_on_train_standardized_log_measured_grams",
                "selection": "lowest validation MAE, earliest tie; no final test feature extraction, predictions or metrics",
                "validation_gate": "MAE and group-macro MAE each <= 0.95 times BOTH global and oracle known-class training median baselines",
                "normalization": "train feature mean/std and train log-mass mean/std only",
                "code_sha256": {"model": sha(ROOT / "foodcal/context_mass.py"), "trainer": sha(Path(__file__))}}
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    write_json(output / "baselines.json", {"validation": baselines, "global_train_median": global_median, "train_class_medians": medians})
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4)
    classifier = ChineseFoodClassifier(device=args.device)
    classifier._load()
    config = classifier.model.config.to_dict()
    network = ContextMassNetwork(config, 64)
    network.backbone.load_state_dict(classifier.model.resnet.state_dict(), strict=True)
    del classifier
    network = network.to(args.device).eval()
    chunks = []
    loader = DataLoader(WeighedInstances(selected), batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for index, (whole, crops, geometry) in enumerate(loader):
            features = network.extract(whole.to(args.device), crops.to(args.device), geometry.to(args.device))
            if features.shape[1] != FEATURE_DIM or not torch.isfinite(features).all():
                raise ValueError("Invalid frozen image features")
            chunks.append(features.cpu())
            if index % 10 == 0:
                print(json.dumps({"stage": "extract_full_and_crop", "done": min((index + 1) * args.batch_size, len(selected)), "total": len(selected)}), flush=True)
    features = torch.cat(chunks).clone()
    train_mask = torch.tensor([row["split"] == "train" for row in selected])
    val_mask = ~train_mask
    mass = torch.tensor([row["measured_grams"] for row in selected], dtype=torch.float32)
    network = network.cpu()
    if args.device == "mps":
        torch.mps.empty_cache()
    with torch.no_grad():
        network.feature_mean.copy_(features[train_mask].mean(0))
        scale = features[train_mask].std(0, unbiased=False)
        network.feature_scale.copy_(torch.where(scale > 1e-4, scale, torch.ones_like(scale)))
        network.target_mean.copy_(mass[train_mask].log().mean())
        network.target_scale.copy_(mass[train_mask].log().std(unbiased=False).clamp_min(1e-4))
    torch.save({"features": features, "mass": mass, "instance_ids": [row["instance_id"] for row in selected],
                "splits": [row["split"] for row in selected], "protocol_sha256": sha(output / "protocol.json")}, output / "train_val_features.pt")
    train_features, val_features = features[train_mask], features[val_mask]
    labels = (mass[train_mask].log() - network.target_mean) / network.target_scale
    candidates, overall = [], None
    with (output / "history.jsonl").open("w") as history:
        for choice_index, choice in enumerate(choices):
            torch.manual_seed(42)
            network.head = nn.Sequential(nn.Linear(FEATURE_DIM, choice["hidden"]), nn.ReLU(), nn.Linear(choice["hidden"], 1))
            optimizer = torch.optim.AdamW(network.head.parameters(), lr=.001, weight_decay=choice["weight_decay"])
            generator = torch.Generator().manual_seed(42)
            best, stale = None, 0
            for epoch in range(1, 241):
                order = torch.randperm(len(train_features), generator=generator)
                losses = []
                for offset in range(0, len(order), 128):
                    indices = order[offset:offset + 128]
                    optimizer.zero_grad(set_to_none=True)
                    predicted = network.normalized_log_mass(train_features[indices])
                    loss = nn.functional.smooth_l1_loss(predicted, labels[indices], beta=.5)
                    loss.backward(); nn.utils.clip_grad_norm_(network.head.parameters(), 1.)
                    optimizer.step(); losses.append(float(loss.detach()))
                with torch.inference_mode():
                    grams = network.grams_from_features(val_features).numpy()
                summary = metrics(grams, truth, val_rows)
                record = {"choice": choice_index, "epoch": epoch, "train_loss": float(np.mean(losses)),
                          "validation_mae": summary["mae_grams"], "validation_group_macro_mae": summary["group_macro_mae_grams"]}
                history.write(json.dumps(record) + "\n"); history.flush()
                if best is None or summary["mae_grams"] < best["validation"]["mae_grams"]:
                    best = {**choice, "choice": choice_index, "epoch": epoch, "validation": summary,
                            "head_state": {key: value.detach().clone() for key, value in network.head.state_dict().items()},
                            "validation_predictions": grams.copy()}
                    stale = 0
                else:
                    stale += 1
                if stale >= 35:
                    break
            candidates.append({key: value for key, value in best.items() if key not in ("head_state", "validation_predictions")})
            print(json.dumps({"stage": "candidate_complete", "choice": choice, "epoch": best["epoch"], "mae": best["validation"]["mae_grams"]}), flush=True)
            if overall is None or best["validation"]["mae_grams"] < overall["validation"]["mae_grams"]:
                overall = best
    gate = all(overall["validation"][metric] <= .95 * baseline[metric]
               for baseline in baselines.values() for metric in ("mae_grams", "group_macro_mae_grams"))
    network.head = nn.Sequential(nn.Linear(FEATURE_DIM, overall["hidden"]), nn.ReLU(), nn.Linear(overall["hidden"], 1))
    network.head.load_state_dict(overall["head_state"], strict=True)
    payload = {"format": "foodcal-context-instance-mass", "version": 2, "trained": True,
               "architecture": ARCHITECTURE, "preprocessing": PREPROCESSING, "target_scope": "food_instance",
               "class_input": False, "test_used_for_selection": False, "validation_gate_passed": gate,
               "manifest_sha256": sha(manifest), "protocol_sha256": sha(output / "protocol.json"),
               "backbone_sha256": WEIGHTS_SHA256, "backbone_config": config, "hidden": overall["hidden"],
               "validation": overall["validation"], "validation_baselines": baselines,
               "state_dict": network.state_dict(), "usage_status": "research_not_deployed"}
    torch.save(payload, output / "best.pt")
    np.savez_compressed(output / "validation_predictions.npz", predicted_grams=overall["validation_predictions"],
                        measured_grams=np.asarray(truth), instance_ids=np.asarray([row["instance_id"] for row in val_rows]))
    selection = {"candidates": candidates, "selected": {key: value for key, value in overall.items() if key not in ("head_state", "validation_predictions")},
                 "validation_gate_passed": gate, "test_used_for_selection": False, "deployed": False,
                 "checkpoint_sha256": sha(output / "best.pt"), "training_finished_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "selection.json", selection)
    print(json.dumps({"stage": "training_complete", "validation_gate_passed": gate,
                      "mae_grams": overall["validation"]["mae_grams"], "baselines": {key: value["mae_grams"] for key, value in baselines.items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
