"""Train known-box classification and overlap-aware mass heads on audited FPB train/val only."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.context_mass import FEATURE_DIM
from foodcal.runtime import file_sha256
from scripts.evaluate_context_mass import overlap_strata, summarize
from scripts.train_context_mass import write_json

SEED = 42
CLASS_RUNS = {"linear_uniform": (0, False), "mlp_group_weighted": (128, True)}
MASS_RUNS = {"visual_uniform": (False, False), "visual_overlap_weighted": (False, True),
             "prior_residual_uniform": (True, False), "prior_residual_overlap_weighted": (True, True)}
VISUAL_FRACTIONS = (.25, .50, .75)
OVERLAP = "overlapping_boxes"
CLASS_EPOCHS = 40
MASS_EPOCHS = 60


def checked_source(manifest, source):
    protocol_path = source / "protocol.json"
    cache_path = source / "train_val_features.pt"
    validation_path = source / "validation_predictions.npz"
    audit_path = manifest.with_name("independent_verification.json")
    hashes = {name: file_sha256(path) for name, path in {
        "manifest": manifest, "audit": audit_path, "feature_protocol": protocol_path,
        "features": cache_path, "prior_validation_predictions": validation_path,
        "prior_selection": source / "selection.json", "trainer": Path(__file__),
        "backbone_implementation": ROOT / "foodcal/context_mass.py",
        "overlap_implementation": ROOT / "scripts/evaluate_context_mass.py",
    }.items()}
    protocol = json.loads(protocol_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (audit.get("passed") is not True or audit.get("official_test_images_used") is not False
            or audit.get("manifest_sha256") != hashes["manifest"] or protocol.get("manifest_sha256") != hashes["manifest"]
            or protocol.get("test_used_for_selection") is not False
            or protocol["code_sha256"]["model"] != hashes["backbone_implementation"]):
        raise ValueError("The feature source does not match the independently audited data and architecture")
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if cache.get("protocol_sha256") != hashes["feature_protocol"] or set(cache["splits"]) != {"train", "val"}:
        raise ValueError("Training may use only the frozen train/val feature cache")
    rows = []
    with manifest.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] in ("train", "val"):
                rows.append(row)
    for split in ("train", "val"):
        if sum(row["split"] == split for row in rows) != audit["split_instances"][split]:
            raise ValueError("Unexpected size of audited train/val split")
    if (cache["instance_ids"] != [row["instance_id"] for row in rows]
            or len(set(cache["instance_ids"])) != len(rows)
            or cache["splits"] != [row["split"] for row in rows]
            or not torch.equal(cache["mass"], torch.tensor([row["measured_grams"] for row in rows], dtype=torch.float32))
            or cache["features"].shape != (len(rows), FEATURE_DIM) or not torch.isfinite(cache["features"]).all()):
        raise ValueError("Cached feature/label IDs, splits, shapes or labels differ from the frozen manifest")
    training_groups = {row["physical_group_id"] for row in rows if row["split"] == "train"}
    if training_groups & {row["physical_group_id"] for row in rows if row["split"] == "val"}:
        raise ValueError("Capture group crosses train/val")
    validation = [row for row in rows if row["split"] == "val"]
    with np.load(validation_path, allow_pickle=False) as saved:
        if (saved["instance_ids"].tolist() != [row["instance_id"] for row in validation]
                or saved["measured_grams"].tolist() != [row["measured_grams"] for row in validation]):
            raise ValueError("Prior visual predictions are not aligned to validation")
        visual = np.asarray(saved["predicted_grams"], dtype=np.float64)
    prior = json.loads((source / "selection.json").read_text())
    prior_mae = np.abs(visual - [row["measured_grams"] for row in validation]).mean()
    if not np.isclose(prior_mae, prior["selected"]["validation"]["mae_grams"], atol=1e-8, rtol=0):
        raise ValueError("Prior visual validation predictions do not reproduce the recorded MAE")
    return rows, cache["features"], cache["mass"], visual, hashes


def group_safe_priors(train_rows):
    def fit(rows):
        classes = defaultdict(list)
        for row in rows:
            classes[row["source_class"]].append(row["measured_grams"])
        return (float(median(row["measured_grams"] for row in rows)),
                {label: float(median(weights)) for label, weights in classes.items() if len(weights) >= 3})

    if not train_rows or any(row["split"] != "train" for row in train_rows):
        raise ValueError("Mass priors may only use training rows")
    by_group = {group: fit([row for row in train_rows if row["physical_group_id"] != group])
                for group in {row["physical_group_id"] for row in train_rows}}
    anchors = []
    for row in train_rows:
        fallback, medians = by_group[row["physical_group_id"]]
        anchors.append(medians.get(row["source_class"], fallback))
    return torch.tensor(anchors, dtype=torch.float32), fit(train_rows)


def weights_for(rows, strata, *, class_balance=False, overlap_balance=False):
    groups = Counter(row["physical_group_id"] for row in rows)
    classes = Counter(row["source_class"] for row in rows)
    return torch.tensor([groups[row["physical_group_id"]] ** -.5
                         * (classes[row["source_class"]] ** -.5 if class_balance else 1.)
                         * (2. if overlap_balance and group == OVERLAP else 1.)
                         for row, (group, _) in zip(rows, strata, strict=True)], dtype=torch.float32)


def train_head(head, features, target, weights, epochs, objective):
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.05)
    generator = torch.Generator().manual_seed(SEED)
    losses = []
    head.train()
    for _ in range(epochs):
        epoch_losses = []
        for indices in torch.randperm(len(features), generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss_values = objective(head(features[indices]), target[indices])
            loss = (loss_values * weights[indices]).sum() / weights[indices].sum()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
    return losses


def top_scores(rank, target, rows, strata):
    by_subset = {"all": list(range(len(rows))), OVERLAP: [index for index, (group, _) in enumerate(strata) if group == OVERLAP]}
    result = {}
    for subset, indices in by_subset.items():
        top1, top3 = (rank[indices, :count].eq(target[indices, None]).any(1).tolist() for count in (1, 3))
        groups = defaultdict(list)
        for index, hit in zip(indices, top1, strict=True):
            groups[rows[index]["physical_group_id"]].append(hit)
        result[subset] = {"count": len(indices), "top1": float(np.mean(top1)), "top3": float(np.mean(top3)),
                          "group_macro_top1": float(np.mean([np.mean(hits) for hits in groups.values()]))}
    return result


def select_mass(report, candidates, controls):
    overlap_metrics = report[OVERLAP]["metrics"]
    all_metrics = report["all"]["metrics"]
    best = min(candidates, key=lambda name: (overlap_metrics[name]["group_macro_mae_grams"],
                                             all_metrics[name]["mae_grams"], name))
    passed = all(overlap_metrics[best][key] < overlap_metrics[control][key]
                 for control in controls for key in ("mae_grams", "group_macro_mae_grams"))
    passed = passed and all(all_metrics[best]["mae_grams"] <= all_metrics[control]["mae_grams"] for control in controls)
    return {"candidate": best, "baseline_gate_passed_on_validation": passed, "controls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/overlap_context_mass_v3")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Use a new directory under runs; never overwrite a prior run")
    source = ROOT / "runs/context_mass_v2"
    manifest = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rows, features, mass, prior_visual, hashes = checked_source(manifest, source)
    train_mask = torch.tensor([row["split"] == "train" for row in rows])
    train_rows, val_rows = ([row for row in rows if row["split"] == split] for split in ("train", "val"))
    train_strata, val_strata = overlap_strata(train_rows), overlap_strata(val_rows)
    if not all(OVERLAP in {group for group, _ in strata} for strata in (train_strata, val_strata)):
        raise ValueError("Train and validation must each include overlap groups")
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {
        "assets_sha256": hashes, "seed": SEED, "test_used": False, "deployed": False,
        "scope": "Known annotated boxes on FPB train/validation; overlap means positive annotated box intersection",
        "classifier_choices": CLASS_RUNS, "classifier_epochs": CLASS_EPOCHS,
        "classifier_selection": "Best overlap capture-group macro Top-1 then overall Top-1 among trained heads",
        "mass_choices": MASS_RUNS, "mass_epochs": MASS_EPOCHS, "fixed_visual_fractions": VISUAL_FRACTIONS,
        "mass_selection": "Minimum overlap capture-group macro MAE then overall MAE; report whether best beats both controls",
        "mass_validation_gate": "Strictly lower overlap instance and group-macro MAE, no higher overall MAE vs both controls",
        "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .05, "batch_size": 128},
        "notes": ["Training priors omit the target physical group; validation priors fit on all train only",
                  "Automatic mode passes classifier predictions, not true classes, to validation mass candidates",
                  "The earlier v2 validation predictions are a control; no final test features or predictions are used"],
    })

    classes = sorted({row["source_class"] for row in train_rows})
    class_ids = {label: index for index, label in enumerate(classes)}
    train_labels = torch.tensor([class_ids[row["source_class"]] for row in train_rows])
    val_labels = torch.tensor([class_ids.get(row["source_class"], -1) for row in val_rows])
    crop = F.normalize(features[:, 2048:4096])
    train_crop, val_crop = crop[train_mask], crop[~train_mask]
    ranks, classification_states, history = {}, {}, {}
    centers = F.normalize(torch.stack([train_crop[train_labels == index].mean(0) for index in range(len(classes))]))
    ranks["nearest_train_centroid"] = (val_crop @ centers.T).topk(3).indices
    for name, (width, weighted) in CLASS_RUNS.items():
        torch.manual_seed(SEED)
        head = (nn.Sequential(nn.Linear(train_crop.shape[1], width), nn.ReLU(), nn.Dropout(.20), nn.Linear(width, len(classes)))
                if width else nn.Linear(train_crop.shape[1], len(classes)))
        weights = weights_for(train_rows, train_strata, class_balance=True, overlap_balance=True) if weighted else torch.ones(len(train_rows))
        history[name] = train_head(head, 16 * train_crop, train_labels, weights, CLASS_EPOCHS,
                                   lambda logits, target: F.cross_entropy(logits, target, label_smoothing=.05, reduction="none"))
        with torch.inference_mode():
            ranks[name] = head.eval()(16 * val_crop).topk(3).indices
        classification_states[name] = head.state_dict()
        print(json.dumps({"trained": name}), flush=True)
    scores = {name: top_scores(rank, val_labels, val_rows, val_strata) for name, rank in ranks.items()}
    class_pick = max(CLASS_RUNS, key=lambda name: (scores[name][OVERLAP]["group_macro_top1"], scores[name]["all"]["top1"]))
    predicted_names = [classes[index] for index in ranks[class_pick][:, 0].tolist()]

    train_anchors, (global_median, class_medians) = group_safe_priors(train_rows)
    val_anchors = {"confirmed": torch.tensor([class_medians.get(row["source_class"], global_median) for row in val_rows]),
                   "automatic": torch.tensor([class_medians.get(label, global_median) for label in predicted_names])}
    train_feats, val_feats = features[train_mask], features[~train_mask]
    mean = train_feats.mean(0)
    std = train_feats.std(0, unbiased=False).clamp_min(.005)
    train_feats, val_feats = ((part - mean).div(std).clamp(-5, 5) for part in (train_feats, val_feats))
    mass_states = {}
    new_predictions = {mode: {} for mode in val_anchors}
    for name, (use_prior, weighted) in MASS_RUNS.items():
        torch.manual_seed(SEED)
        weights = weights_for(train_rows, train_strata, overlap_balance=True) if weighted else torch.ones(len(train_rows))
        training_base = train_anchors if use_prior else torch.full_like(train_anchors, global_median)
        train_input = torch.cat((train_feats, (training_base.log() - np.log(global_median))[:, None]), 1) if use_prior else train_feats
        head = nn.Sequential(nn.Linear(train_input.shape[1], 96), nn.ReLU(), nn.Dropout(.2), nn.Linear(96, 1))
        target = torch.stack((mass[train_mask], training_base), 1)
        history[name] = train_head(head, train_input, target, weights, MASS_EPOCHS,
                                   lambda score, labels: F.smooth_l1_loss(
                                       score[:, 0].clamp(-4., 4.).exp() * labels[:, 1] / 100., labels[:, 0] / 100.,
                                       beta=.25, reduction="none"))
        for mode, anchors in val_anchors.items():
            base = anchors if use_prior else torch.full_like(anchors, global_median)
            val_input = torch.cat((val_feats, (base.log() - np.log(global_median))[:, None]), 1) if use_prior else val_feats
            with torch.inference_mode():
                new_predictions[mode][name] = (head.eval()(val_input)[:, 0].clamp(-4, 4).exp() * base).tolist()
        mass_states[name] = head.state_dict()
        print(json.dumps({"trained": name}), flush=True)

    validation_report, all_predictions = {}, {}
    for mode, anchors in val_anchors.items():
        predictions = {"global_median": [global_median] * len(val_rows), "v2_visual": prior_visual.tolist(), "class_median": anchors.tolist()}
        candidates = dict(new_predictions[mode])
        for fraction in VISUAL_FRACTIONS:
            candidates[f"v2_median_blend_{fraction:.2f}"] = (fraction * prior_visual + (1 - fraction) * anchors.numpy()).tolist()
        predictions.update(candidates)
        all_predictions[mode] = predictions
        report = summarize(val_rows, val_strata, predictions)
        validation_report[mode] = {"strata": report, "selection": select_mass(report, candidates, ["v2_visual", "class_median"])}
    write_json(output / "validation.json", {"classification": scores, "selected_classifier": class_pick, "mass": validation_report})
    write_json(output / "training_losses.json", history)
    torch.save({"format": "foodcal-overlap-context-mass-research-v3", "features_protocol": hashes["feature_protocol"],
                "class_names": classes, "classification_heads": classification_states, "mass_heads": mass_states,
                "train_feature_mean": mean, "train_feature_std": std, "global_median": global_median,
                "class_medians": class_medians, "deployed": False}, output / "heads.pt")
    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = [(mode, model) for mode, predictions in all_predictions.items() for model in predictions]
        writer.writerow(["instance_id", "physical_group", "stratum", "true_class", "predicted_class", "measured_grams"] +
                        [f"{mode}_{model}" for mode, model in columns])
        for index, (row, (group, _)) in enumerate(zip(val_rows, val_strata, strict=True)):
            writer.writerow([row["instance_id"], row["physical_group_id"], group, row["source_class"], predicted_names[index], row["measured_grams"]] +
                            [all_predictions[mode][model][index] for mode, model in columns])
    print(json.dumps({"selected_classifier": class_pick, "classifier": scores[class_pick],
                      "mass_selection": {mode: report["selection"] for mode, report in validation_report.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
