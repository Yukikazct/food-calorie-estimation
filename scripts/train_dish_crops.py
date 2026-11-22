"""Train a supervised second-stage dish classifier and audit fixed detector boxes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.transforms import PILToTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.model import NORMALIZATION, build_model, resolve_device
from evaluate_dishseg_pilot import CONFIDENCE, MATCH_IOU, counts, match_boxes, yolo_predictions
from prepare_dishseg_pilot import SEED, digest_file, write_json
from run_dishseg_overlap import START as DETECTOR, START_SHA as DETECTOR_SHA
from train_dishseg_pilot import DATA, validate_data


WEIGHTS = ROOT / "models/pretrained/mobilenet_v3_small-047dcff4.pth"
WEIGHTS_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
AUDIT = ROOT / "data/processed/dish_crop_audit_v1"
SIZE = 160
BATCH = 64
EPOCHS = 6
ARMS = {"frozen_plain": (False, False), "partial_plain": (True, False), "partial_color": (True, True)}
THRESHOLDS = (0., .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95)
RULES = ("replace", "confident_override")
GATE = {"minimum_f1_gain": .05, "maximum_precision_drop": .03, "maximum_extra_other_errors": 0}


def crop_tensor(image, box):
    width, height = image.size
    left, top, right, bottom = box
    pad_x, pad_y = .04 * (right - left), .04 * (bottom - top)
    crop = image.crop((max(0, int((left - pad_x) * width)), max(0, int((top - pad_y) * height)),
                       min(width, int((right + pad_x) * width + 1)), min(height, int((bottom + pad_y) * height + 1))))
    fitted = ImageOps.pad(crop, (SIZE, SIZE), Image.Resampling.BILINEAR, color=(124, 116, 104))
    return PILToTensor()(fitted)


def cache_crops(rows, dataset, field):
    crops, classes = [], []
    for row in rows:
        if not row[field]:
            continue
        with Image.open(dataset / row["path"]) as source:
            image = source.convert("RGB")
        for item in row[field]:
            crops.append(crop_tensor(image, item["bbox"]))
            classes.append(item["class_id"])
    return torch.stack(crops), torch.tensor(classes, dtype=torch.long)


def normalize(images, device, jitter=None):
    images = images.to(device=device, dtype=torch.float32).div_(255)
    if jitter is not None:
        factors = torch.rand((3, len(images), 1, 1, 1), generator=jitter).mul_(.4).add_(.8).to(device)
        images = (images * factors[0]).clamp_(0, 1)
        gray = (images * images.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        mean = gray.mean(dim=(2, 3), keepdim=True)
        images = (mean + factors[1] * (images - mean)).clamp_(0, 1)
        gray = (images * images.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        images = (gray + factors[2] * (images - gray)).clamp_(0, 1)
    mean = images.new_tensor(NORMALIZATION["mean"])[None, :, None, None]
    std = images.new_tensor(NORMALIZATION["std"])[None, :, None, None]
    return (images - mean) / std


def fit(crops, classes, labels, arm, device):
    partial, color = ARMS[arm]
    torch.manual_seed(SEED)
    model = build_model(len(labels), WEIGHTS).to(device)
    model.features.requires_grad_(False)
    last_blocks = model.features[-3:]
    groups = [{"params": model.classifier.parameters(), "lr": .001}]
    if partial:
        last_blocks.requires_grad_(True)
        groups.append({"params": last_blocks.parameters(), "lr": .0003})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    criterion = nn.CrossEntropyLoss()
    shuffle = torch.Generator().manual_seed(SEED)
    jitter = torch.Generator().manual_seed(SEED + 1) if color else None
    history = []
    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()
        if partial:
            last_blocks.train()
        loss_sum = 0.
        for indices in torch.randperm(len(classes), generator=shuffle).split(BATCH):
            inputs = normalize(crops[indices], device, jitter)
            loss = criterion(model(inputs), classes[indices].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(indices)
        history.append(loss_sum / len(classes))
        print(f"{arm} {epoch + 1}/{EPOCHS}: loss {history[-1]:.4f}", flush=True)
    return model, history


@torch.inference_mode()
def infer(model, crops, device):
    model.eval()
    return torch.cat([model(normalize(batch, device)).softmax(1).cpu() for batch in crops.split(BATCH)])


def evaluate_boxes(rows, scores, labels, rule="detector", threshold=0.):
    other = len(labels) - 1
    ranked = iter(zip(*scores.max(dim=1)[::-1], strict=True)) if scores is not None else None
    totals, truth, guesses, correct = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        targets, predictions = row["objects"], row["predictions"]
        matched = {box: target for target, box in match_boxes(predictions, targets).items()}
        truth.update(item["class_id"] for item in targets)
        totals.update(matched=len(matched), predictions=len(predictions), targets=len(targets))
        for index, detection in enumerate(predictions):
            label = detection["class_id"]
            if ranked is not None:
                candidate, confidence = next(ranked)
                if rule == "replace":
                    label = int(candidate) if confidence >= threshold else other
                elif confidence >= threshold:
                    label = int(candidate)
            guesses[label] += 1
            if index not in matched:
                if label != other:
                    totals["named_on_unmatched"] += 1
                continue
            target = targets[matched[index]]["class_id"]
            if target != other:
                totals["localized_named_truth"] += 1
            else:
                totals["localized_other_truth"] += 1
                if label != other:
                    totals["named_on_other"] += 1
            if label != other:
                totals["localized_named_predictions"] += 1
            if label == target:
                correct[label] += 1
    if ranked is not None and next(ranked, None) is not None:
        raise ValueError("Crop scores do not align with prediction boxes")
    hits = sum(correct[index] for index in range(other))
    return {
        "photos": len(rows),
        "named_all_boxes": counts(hits, sum(guesses[index] for index in range(other)), sum(truth[index] for index in range(other))),
        "named_localized_only": counts(hits, totals["localized_named_predictions"], totals["localized_named_truth"]),
        "localization": counts(totals["matched"], totals["predictions"], totals["targets"]),
        "other_errors": {"named": totals["named_on_other"], "localized_other": totals["localized_other_truth"],
                         "named_on_unmatched": totals["named_on_unmatched"]},
        "per_label": {name: counts(correct[index], guesses[index], truth[index]) for index, name in enumerate(labels)},
    }


def compare(baseline, candidate):
    before, after = baseline["named_all_boxes"], candidate["named_all_boxes"]
    f1_gain = (after["f1"] or 0.) - (before["f1"] or 0.)
    precision_delta = (after["precision"] or 0.) - (before["precision"] or 0.)
    extra_other = candidate["other_errors"]["named"] - baseline["other_errors"]["named"]
    passed = (f1_gain >= GATE["minimum_f1_gain"] and precision_delta >= -GATE["maximum_precision_drop"]
              and extra_other <= GATE["maximum_extra_other_errors"])
    return {"passed": passed, "f1_gain": f1_gain, "precision_delta": precision_delta, "extra_other_errors": extra_other}


def select_policy(rows, scores_by_arm, labels):
    baseline = evaluate_boxes(rows, None, labels)
    decisions = []
    for arm, scores in scores_by_arm.items():
        for rule in RULES:
            for threshold in THRESHOLDS:
                metrics = evaluate_boxes(rows, scores, labels, rule, threshold)
                decisions.append({"arm": arm, "rule": rule, "threshold": threshold, "metrics": metrics,
                                  "comparison": compare(baseline, metrics)})
    best = max(decisions, key=lambda row: (row["comparison"]["passed"], row["comparison"]["f1_gain"],
                                          -row["comparison"]["extra_other_errors"], row["comparison"]["precision_delta"]))
    return {"detector": baseline, "selected": best, "grid": decisions}


def frozen_predictions(rows, dataset, device, output):
    if digest_file(DETECTOR) != DETECTOR_SHA:
        raise ValueError("Frozen detector checkpoint changed")
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    detections = yolo_predictions(rows, dataset, str(device), DETECTOR)
    return [dict(row, predictions=boxes) for row, boxes in zip(rows, detections, strict=True)]


def run_training(output, device):
    pilot, manifest = validate_data()
    train = [row for row in manifest if row["split"] == "train"]
    validation = [row for row in manifest if row["split"] == "val"]
    labels = pilot["labels"]
    if digest_file(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("ImageNet initialization changed")
    write_json(output / "protocol.json", {
        "manifest_sha256": pilot["manifest_sha256"], "labels": labels, "seed": SEED, "arms": ARMS, "epochs": EPOCHS,
        "batch": BATCH, "size": SIZE, "device": str(device), "torch": str(torch.__version__), "weights_sha256": WEIGHTS_SHA,
        "detector_sha256": DETECTOR_SHA, "detector_confidence": CONFIDENCE, "match_iou": MATCH_IOU,
        "training_script_sha256": digest_file(Path(__file__)), "thresholds": THRESHOLDS, "rules": RULES, "gate": GATE,
        "training_boxes": Counter(item["source_label"] for row in train for item in row["objects"]),
        "checkpoint_selection": "fixed last epoch for each arm; arm and override threshold chosen on original pilot validation",
    })
    validation = frozen_predictions(validation, DATA, device, output)
    write_json(output / "boxes.json", validation)
    train_crops, targets = cache_crops(train, DATA, "objects")
    val_crops, _ = cache_crops(validation, DATA, "predictions")
    scores, histories, checkpoints = {}, {}, {}
    for arm in ARMS:
        model, histories[arm] = fit(train_crops, targets, labels, arm, device)
        checkpoint = output / f"{arm}.pt"
        torch.save({"labels": labels, "weights": model.cpu().state_dict()}, checkpoint)
        checkpoints[arm] = digest_file(checkpoint)
        scores[arm] = infer(model.to(device), val_crops, device)
    torch.save(scores, output / "crop_scores.pt")
    development = select_policy(validation, scores, labels)
    write_json(output / "development.json", {**development, "loss": histories, "checkpoints_sha256": checkpoints})
    print(json.dumps(development["selected"]["comparison"]), flush=True)


def run_audit(output, trained, device):
    protocol = json.loads((trained / "protocol.json").read_text())
    development = json.loads((trained / "development.json").read_text())
    audit = json.loads((AUDIT / "protocol.json").read_text())
    if (protocol["training_script_sha256"] != digest_file(Path(__file__)) or protocol["gate"] != GATE
            or audit["base_manifest_sha256"] != protocol["manifest_sha256"] or audit["labels"] != protocol["labels"]
            or audit["manifest_sha256"] != digest_file(AUDIT / "validation.json")):
        raise ValueError("Frozen training or audit protocol changed")
    selected = development["selected"]
    arm, rule, threshold = (selected[key] for key in ("arm", "rule", "threshold"))
    checkpoint = trained / f"{arm}.pt"
    if digest_file(checkpoint) != development["checkpoints_sha256"][arm]:
        raise ValueError("Selected classifier checkpoint changed")
    labels = audit["labels"]
    rows = json.loads((AUDIT / "validation.json").read_text())
    for row in rows:
        if digest_file(AUDIT / row["path"]) != row["sha256"]:
            raise ValueError(f"Audit photo changed: {row['id']}")
    write_json(output / "protocol.json", {
        "audit_manifest_sha256": audit["manifest_sha256"], "training_development_sha256": digest_file(trained / "development.json"),
        "classifier_sha256": digest_file(checkpoint), "detector_sha256": DETECTOR_SHA,
        "arm": arm, "rule": rule, "threshold": threshold, "gate": GATE, "device": str(device),
    })
    rows = frozen_predictions(rows, AUDIT, device, output)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["labels"] != labels:
        raise ValueError("Checkpoint class order differs")
    model = build_model(len(labels))
    model.load_state_dict(payload["weights"], strict=True)
    crops, _ = cache_crops(rows, AUDIT, "predictions")
    scores = infer(model.to(device), crops, device)
    baseline = evaluate_boxes(rows, None, labels)
    candidate = evaluate_boxes(rows, scores, labels, rule, threshold)
    comparison = compare(baseline, candidate)
    write_json(output / "boxes.json", rows)
    torch.save(scores, output / "crop_scores.pt")
    write_json(output / "metrics.json", {"detector": baseline, "classifier": candidate, "comparison": comparison,
                                         "passed_both": comparison["passed"] and selected["comparison"]["passed"]})
    print(json.dumps(comparison), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trained", help="Audit an existing trained run instead of fitting a classifier")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    torch.set_num_threads(5)
    device = resolve_device(args.device)
    output.mkdir()
    if args.trained:
        run_audit(output, (ROOT / args.trained).resolve(), device)
    else:
        run_training(output, device)


if __name__ == "__main__":
    main()
