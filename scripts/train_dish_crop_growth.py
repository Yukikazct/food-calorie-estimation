"""Compare a targeted data expansion without sacrificing subgroup dish recall."""
import argparse
import json
from pathlib import Path

import torch

from prepare_dish_crop_growth import TARGETS
from train_dish_crops import (DATA, DETECTOR_SHA, EPOCHS, ROOT, RULES, THRESHOLDS, WEIGHTS, WEIGHTS_SHA, build_model,
                             cache_crops, digest_file, evaluate_boxes, fit, frozen_predictions, infer, resolve_device,
                             validate_data, write_json)


GROWTH = ROOT / "data/processed/dish_crop_growth_v1"
PREVIOUS = ROOT / "runs/dish_crop_supervised_v1"
ARM = "frozen_plain"
MIN_SUPPORT = 20
MAX_RECALL_DROP = .03
MIN_F1_GAIN = .03


def partition(rows):
    groups = {}
    offset = 0
    for row in rows:
        items, indices = groups.setdefault(row["group"], ([], []))
        end = offset + len(row["predictions"])
        items.append(row)
        indices.extend(range(offset, end))
        offset = end
    return groups


def metrics(rows, groups, labels, scores=None, rule="detector", threshold=0.):
    return {"overall": evaluate_boxes(rows, scores, labels, rule, threshold), "groups": {
        group: evaluate_boxes(items, scores[indices] if scores is not None else None, labels, rule, threshold)
        for group, (items, indices) in groups.items()}}


def review(before, after):
    baseline, candidate = before["overall"], after["overall"]
    f1_gain = candidate["named_all_boxes"]["f1"] - baseline["named_all_boxes"]["f1"]
    extra_other = candidate["other_errors"]["named"] - baseline["other_errors"]["named"]
    checks = [("overall", baseline["named_all_boxes"], candidate["named_all_boxes"])]
    checks.extend((group, report["named_all_boxes"], after["groups"][group]["named_all_boxes"])
                  for group, report in before["groups"].items())
    checks.extend((label, baseline["per_label"][label], candidate["per_label"][label]) for label in TARGETS)
    recall = {key: new["recall"] - old["recall"] for key, old, new in checks if old["targets"] >= MIN_SUPPORT}
    violations = [key for key, delta in recall.items() if delta < -MAX_RECALL_DROP]
    return {"passed": f1_gain >= MIN_F1_GAIN and extra_other <= 0 and not violations,
            "f1_gain": f1_gain, "extra_other_errors": extra_other, "recall_delta": recall, "recall_violations": violations}


def select_growth_policy(rows, labels, scores, reference):
    groups = partition(rows)
    choices = []
    for rule in RULES:
        for threshold in THRESHOLDS:
            result = metrics(rows, groups, labels, scores, rule, threshold)
            choices.append({"rule": rule, "threshold": threshold, "comparison": review(reference, result), "metrics": result})
    selected = max(choices, key=lambda item: (item["comparison"]["passed"],
                                             not item["comparison"]["recall_violations"],
                                             item["comparison"]["extra_other_errors"] <= 0,
                                             item["comparison"]["f1_gain"]))
    return selected, choices


def checked_rows(path, expected, root):
    if digest_file(path) != expected:
        raise ValueError(f"Frozen manifest changed: {path.name}")
    rows = json.loads(path.read_text())
    for row in rows:
        if digest_file(root / row["path"]) != row["sha256"]:
            raise ValueError(f"Image hash changed: {row['id']}")
    return rows


def load_previous(labels, device):
    run = json.loads((PREVIOUS / "development.json").read_text())
    selected = run["selected"]
    checkpoint = PREVIOUS / f"{selected['arm']}.pt"
    if digest_file(checkpoint) != run["checkpoints_sha256"][selected["arm"]]:
        raise ValueError("Previous checkpoint changed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["labels"] != labels:
        raise ValueError("Previous checkpoint taxonomy changed")
    model = build_model(len(labels))
    model.load_state_dict(payload["weights"], strict=True)
    return model.to(device), (selected["rule"], selected["threshold"]), digest_file(checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data", default=str(GROWTH))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    prepared = (ROOT / args.data).resolve()
    torch.set_num_threads(5)
    device = resolve_device(args.device)
    pilot, manifest = validate_data()
    protocol = json.loads((prepared / "protocol.json").read_text())
    labels = pilot["labels"]
    if (protocol["base_manifest_sha256"] != pilot["manifest_sha256"] or protocol["labels"] != labels
            or digest_file(WEIGHTS) != WEIGHTS_SHA):
        raise ValueError("Training data or weight protocol changed")
    added = checked_rows(prepared / "additional.json", protocol["sha256"]["additional.json"], prepared)
    original = [row for row in manifest if row["split"] == "train"]
    development = [row for row in manifest if row["split"] == "val"]
    if not {row["group"] for row in added} <= {row["group"] for row in original}:
        raise ValueError("Additional rows overlap held-out groups")
    previous, previous_policy, previous_sha = load_previous(labels, device)
    output.mkdir()
    write_json(output / "protocol.json", {"data_protocol_sha256": digest_file(prepared / "protocol.json"),
               "training_script_sha256": digest_file(Path(__file__)), "recipe_script_sha256": digest_file(Path(fit.__code__.co_filename)),
               "detector_sha256": DETECTOR_SHA, "previous_classifier_sha256": previous_sha, "weights_sha256": WEIGHTS_SHA,
               "arm": ARM, "epochs": EPOCHS, "device": str(device), "targets": TARGETS, "minimum_support": MIN_SUPPORT,
               "minimum_f1_gain": MIN_F1_GAIN, "maximum_recall_drop": MAX_RECALL_DROP, "maximum_extra_other_errors": 0,
               "thresholds": THRESHOLDS, "rules": RULES, "audit_manifest_sha256": protocol["sha256"]["replay.json"],
               "selection": "development only; fixed epochs, expanded data adds optimization steps"})
    original_crops, original_targets = cache_crops(original, DATA, "objects")
    new_crops, new_targets = cache_crops(added, prepared, "objects")
    train_crops = torch.cat((original_crops, new_crops))
    train_targets = torch.cat((original_targets, new_targets))
    del original_crops, new_crops
    model, losses = fit(train_crops, train_targets, labels, ARM, device)
    del train_crops, train_targets
    checkpoint = output / "classifier.pt"
    torch.save({"labels": labels, "weights": model.cpu().state_dict()}, checkpoint)
    model.to(device)
    development = frozen_predictions(development, DATA, device, output)
    dev_crops, _ = cache_crops(development, DATA, "predictions")
    dev_scores = infer(model, dev_crops, device)
    dev_detector = metrics(development, partition(development), labels)
    dev_selected, grid = select_growth_policy(development, labels, dev_scores, dev_detector)
    fixed_policy = (dev_selected["rule"], dev_selected["threshold"])
    write_json(output / "development.json", {"detector": dev_detector, "selected": dev_selected, "grid": grid,
                                            "checkpoint_sha256": digest_file(checkpoint), "loss": losses})
    print(f"Locked development policy: {fixed_policy}", flush=True)
    replay = checked_rows(prepared / "replay.json", protocol["sha256"]["replay.json"], prepared)
    if {row["group"] for row in replay} & {row["group"] for row in original + added}:
        raise ValueError("Replay photos overlap training groups")
    replay = frozen_predictions(replay, prepared, device, output)
    replay_crops, _ = cache_crops(replay, prepared, "predictions")
    new_scores = infer(model, replay_crops, device)
    old_scores = infer(previous, replay_crops, device)
    groups = partition(replay)
    detector = metrics(replay, groups, labels)
    candidate = metrics(replay, groups, labels, new_scores, *fixed_policy)
    comparison = review(detector, candidate)
    write_json(output / "metrics.json", {"detector": detector, "expanded": candidate, "comparison": comparison,
               "previous_fixed_policy": metrics(replay, groups, labels, old_scores, *previous_policy),
               "previous_with_same_policy": metrics(replay, groups, labels, old_scores, *fixed_policy),
               "passed_both": dev_selected["comparison"]["passed"] and comparison["passed"]})
    write_json(output / "boxes.json", replay)
    torch.save({"previous": old_scores, "expanded": new_scores}, output / "crop_scores.pt")
    print(json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
