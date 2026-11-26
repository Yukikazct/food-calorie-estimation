"""Compare the released FPB mass head with a frozen context head on the same automatic boxes."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.context_mass import instance_inputs, load_checkpoint
from foodcal.detection import intersection_over_union
from foodcal.fpb import FPBFoodWeightEstimator, sha256_file
from prepare_fpb_instance_mass import atomic_json, parse_label, sha256, source_group

MANIFEST = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
AUDIT = MANIFEST.with_name("independent_verification.json")
CONTEXT = ROOT / "runs/context_mass_v2"
DETECTOR = ROOT / "models/fpb-food-weight"
EXTERNAL = ROOT / "runs/multidomain_food_mass_v1/fpb_official_external"
OUT = ROOT / "runs/fpb_detected_mass_v2"
BLENDS = (0., .25, .5, .75, 1.)
MIN_IOU = .5


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contract(device):
    assets = [Path(__file__), ROOT / "foodcal/fpb.py", ROOT / "foodcal/context_mass.py",
              ROOT / "foodcal/detection.py", ROOT / "scripts/prepare_fpb_instance_mass.py",
              MANIFEST, AUDIT, CONTEXT / "selection.json", CONTEXT / "protocol.json", CONTEXT / "best.pt",
              DETECTOR / "config.json", DETECTOR / "model.safetensors", DETECTOR / "provenance.json",
              EXTERNAL / "protocol.json"]
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in assets}
    audit = read(AUDIT)
    selected = read(CONTEXT / "selection.json")
    receipt = read(EXTERNAL / "protocol.json")
    if (audit["passed"] is not True or audit["official_test_images_used"] is not False
            or audit["manifest_sha256"] != hashes[str(MANIFEST.relative_to(ROOT))]
            or audit["manifest_sha256"] != receipt["local_fpb_records"]
            or selected["checkpoint_sha256"] != hashes[str((CONTEXT / "best.pt").relative_to(ROOT))]
            or selected["validation_gate_passed"] is not True
            or selected["test_used_for_selection"] is not False):
        raise ValueError("Unverified labels, context checkpoint, or external membership protocol")
    return {
        "hashes": hashes, "device": device, "iou_threshold": MIN_IOU, "blends": list(BLENDS),
        "matching": "Maximum cardinality, then maximum total IoU; same official class and IoU >= .5. "
                    "A gram prediction never participates in box matching.",
        "selection": "On project val, rank blend by paired MAE, then by smaller context share. "
                     "Keep FPB unless the selected blend lowers paired MAE by at least 5% and "
                     "also lowers physical-group macro MAE. Always report frozen context-only "
                     "and fixed 50/50 blend as diagnostic arms, even if selection keeps FPB.",
        "scope": "Project val originates in official FPB train and was used in context-head tuning. "
                 "The external role is the separately audited 85-photo official FPB val cohort; "
                 "its exact, decoded, group, mass-vector and near-repeat overlaps with all local FPB "
                 "source photos were excluded. It stays within upstream cuisine/domain and could "
                 "have been used by FPB authors. No project test labels are scored. No deployment.",
        "coverage": "Counts include all post-NMS detections with adapter defaults and all labeled boxes. "
                    "Keep source records with negative grams as geometric annotations only. "
                    "Compare grams on positive measured matches with both estimates. "
                    "For photos with complete valid weights, sum the raw output including unmatched boxes. "
                    "Treat no usable estimates as zero; intermediate blends fall back to a usable head.",
    }


def label_subset(row):
    keys = ("object_index", "source_class_id", "source_class", "bbox", "measured_grams", "measured_grams_decimal")
    return {key: row[key] for key in keys}


def development_rows(names):
    by_image = defaultdict(list)
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == "val":
            by_image[row["image_path"]].append(row)
    if sum(map(len, by_image.values())) != read(AUDIT)["split_instances"]["val"]:
        raise ValueError("Development instances do not agree with audited manifest")
    for path, rows in sorted(by_image.items()):
        row = rows[0]
        raw = (ROOT / row["label_path"]).read_bytes()
        if sha256(raw) != row["label_sha256"]:
            raise ValueError(f"Changed development label: {path}")
        truth = parse_label(raw, names)
        if truth != [label_subset(item) for item in sorted(rows, key=lambda item: item["object_index"])]:
            raise ValueError(f"Development labels do not match the official records: {path}")
        yield {"photo": row["image_source"], "path": path, "sha256": row["image_sha256"],
               "group": row["physical_group_id"], "truth": truth}


def external_rows(names):
    from prepare_fpb_public_readout import git, tree

    manifest_path = EXTERNAL / "photos.json"
    receipt = read(EXTERNAL / "protocol.json")
    if sha256_file(manifest_path) != receipt["photos_sha256"]:
        raise ValueError("Changed external photo manifest")
    rows = read(manifest_path)
    if len(rows) != receipt["kept"] or len({row["group"] for row in rows}) != receipt["kept_groups"]:
        raise ValueError("Wrong external photo or group count")
    index = tree()
    for row in rows:
        if (row["group"] != source_group(row["photo"])
                or row["sha256"] != row["object"]["lfs_sha256"]
                or row["object"]["path"] != "FPB_Dataset/RGB/val/images/" + row["photo"]):
            raise ValueError("Unverified external role or grouping")
        raw = git("cat-file", "blob", index["labels/" + Path(row["label_path"]).name])
        if sha256(raw) != row["label_sha256"]:
            raise ValueError("Changed external label")
        truth = parse_external_labels(raw, names)
        grams = sorted((item["source_class_id"], Decimal(item["measured_grams_decimal"])) for item in truth)
        signature = sorted((int(c), Decimal(g)) for c, g in (part.split(":") for part in row["signature"].split(";")))
        if grams != signature or float(sum(g for _, g in grams)) != row["actual"]:
            raise ValueError("External instance labels do not match its frozen measurement signature")
        yield {key: row[key] for key in ("photo", "path", "sha256", "group")} | {"truth": truth}


def parse_external_labels(raw, names):
    """Retain negative source values for provenance but score only valid measured grams."""
    lines = raw.decode("utf-8").splitlines()
    negatives = {}
    for index, line in enumerate(lines):
        fields = line.split()
        if len(fields) == 6:
            grams = Decimal(fields[-1])
            if grams.is_finite() and grams < 0:
                negatives[index] = format(grams.normalize(), "f")
                fields[-1] = "1"
                lines[index] = " ".join(fields)
    labels = parse_label("\n".join(lines).encode("utf-8"), names)
    for label in labels:
        index = label["object_index"]
        if index in negatives:
            label["measured_grams"] = None
            label["measured_grams_decimal"] = negatives[index]
    return labels


def match(truth, guesses):
    if not truth or not guesses:
        return []
    overlap = np.array([[intersection_over_union(item["bbox"], guess["bbox"])
                         if item["source_class_id"] == guess["source_class_id"] else 0.
                         for guess in guesses] for item in truth])
    allowed = overlap >= MIN_IOU
    # Each feasible edge is worth more than the best possible total IoU change.
    weights = np.where(allowed, overlap + min(overlap.shape) + 1., 0.)
    actual, proposed = linear_sum_assignment(weights, maximize=True)
    return [{"truth": int(i), "guess": int(j), "iou": float(overlap[i, j])}
            for i, j in zip(actual, proposed, strict=True) if allowed[i, j]]


def context_predict(model, image, guesses, device):
    result = [None] * len(guesses)
    inputs, indices = [], []
    for index, guess in enumerate(guesses):
        try:
            inputs.append(instance_inputs(image, guess["bbox"]))
        except ValueError as error:
            if str(error) == "Visible food instance is smaller than four pixels":
                continue
            raise
        indices.append(index)
    if inputs:
        values = model(*(torch.stack(items).to(device) for items in zip(*inputs, strict=True))).cpu().tolist()
        for index, mass in zip(indices, values, strict=True):
            if np.isfinite(mass) and mass > 0:
                result[index] = mass
    return result


@torch.inference_mode()
def infer(role, device):
    detector = FPBFoodWeightEstimator(DETECTOR, device)
    names = {int(index): name for index, name in read(DETECTOR / "config.json")["id2label"].items()}
    model, metadata = load_checkpoint(CONTEXT / "best.pt", device)
    if (metadata["manifest_sha256"] != sha256_file(MANIFEST)
            or metadata["protocol_sha256"] != sha256_file(CONTEXT / "protocol.json")):
        raise ValueError("Context weights did not use the audited source")
    records = development_rows(names) if role == "develop" else external_rows(names)
    rows = []
    for row in records:
        path = ROOT / row["path"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Changed source photo: {path}")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        inference = detector.predict(image)
        guesses = inference["regions"]
        masses = context_predict(model, image, guesses, device)
        for guess, mass in zip(guesses, masses, strict=True):
            guess["context_grams"] = mass
        rows.append({**row, "guesses": guesses, "selection": inference["selection"],
                     "matches": match(row["truth"], guesses)})
        if len(rows) == 1 or len(rows) % 25 == 0:
            print(role, len(rows), "photos scored", flush=True)
    if not rows:
        raise ValueError("No photos to score")
    return rows


def scores(errors, groups):
    values = np.asarray(errors, dtype=np.float64)
    keys = sorted(set(groups))
    converted = np.asarray(groups)
    return {"count": len(values), "groups": len(keys), "mae": float(values.mean()),
            "group_macro_mae": float(np.mean([values[converted == key].mean() for key in keys])),
            "p90": float(np.quantile(values, .9))}


def paired_delta(errors, groups):
    keys = sorted(set(groups))
    converted = np.asarray(groups)
    values = np.asarray(errors, dtype=np.float64)
    sums = np.asarray([values[converted == key].sum() for key in keys])
    counts = np.asarray([(converted == key).sum() for key in keys])
    samples = np.random.default_rng(42).integers(0, len(keys), size=(5000, len(keys)))
    return {"delta_mae": float(values.mean()),
            "delta_mae_group_bootstrap_95": (np.quantile(sums[samples].sum(axis=1) / counts[samples].sum(axis=1),
                                                         [.025, .975]).tolist() if len(keys) > 1 else None)}


def score(rows, blends):
    actual, detections, matched = (sum(len(row[key]) for row in rows) for key in ("truth", "guesses", "matches"))
    by_head = defaultdict(int)
    pair_groups, actual_masses, base_masses, context_masses = [], [], [], []
    for row in rows:
        if row["matches"] != match(row["truth"], row["guesses"]):
            raise ValueError("Saved detection-to-truth assignment does not match protocol")
        for pair in row["matches"]:
            guess = row["guesses"][pair["guess"]]
            fpb, context = guess["grams_estimate"], guess["context_grams"]
            measured = row["truth"][pair["truth"]]["measured_grams"]
            by_head["fpb_matched"] += fpb is not None
            by_head["context_matched"] += context is not None
            if fpb is not None and context is not None and measured is not None:
                pair_groups.append(row["group"])
                actual_masses.append(measured)
                base_masses.append(fpb)
                context_masses.append(context)
        by_head["fpb_all_detections"] += sum(guess["grams_estimate"] is not None for guess in row["guesses"])
        by_head["context_all_detections"] += sum(guess["context_grams"] is not None for guess in row["guesses"])
    if not actual_masses:
        raise ValueError("No matched instances with comparable estimates")
    actual_g, base, context = map(np.asarray, (actual_masses, base_masses, context_masses))
    baseline = np.abs(base - actual_g)
    complete = [row for row in rows if all(item["measured_grams"] is not None for item in row["truth"])]
    complete_groups = [row["group"] for row in complete]
    arms = {}
    for share in blends:
        error = np.abs((1. - share) * base + share * context - actual_g)
        totals = []
        for row in complete:
            mass = 0.
            for guess in row["guesses"]:
                a, b = guess["grams_estimate"], guess["context_grams"]
                if share == 0.:
                    mass += a or 0.
                elif share == 1.:
                    mass += b or 0.
                elif a is None or b is None:
                    mass += (a or b) or 0.
                else:
                    mass += (1. - share) * a + share * b
            totals.append(abs(mass - sum(item["measured_grams"] for item in row["truth"])))
        arms[str(share)] = {"paired": scores(error, pair_groups) | paired_delta(error - baseline, pair_groups),
                            "complete_photo_totals": scores(totals, complete_groups)}
    return {"photos": len(rows), "groups": len({row["group"] for row in rows}),
            "actual_boxes": actual, "detected_boxes": detections, "matched_boxes": matched,
            "false_detections": detections - matched, "missed_boxes": actual - matched,
            "matched_recall": matched / actual, "matched_precision": matched / max(detections, 1),
            "photos_without_detections": sum(not row["guesses"] for row in rows),
            "truncated_photos": sum(row["selection"]["truncated"] for row in rows),
            "boxes_without_positive_source_grams": sum(item["measured_grams"] is None
                                                       for row in rows for item in row["truth"]),
            "photos_without_complete_source_grams": len(rows) - len(complete),
            "valid_grams": dict(by_head), "paired_boxes": len(actual_masses), "arms": arms}


def select(metrics):
    arms = {float(key): value["paired"] for key, value in metrics["arms"].items()}
    share = min(arms, key=lambda value: (arms[value]["mae"], value))
    baseline, trial = arms[0.], arms[share]
    passed = trial["mae"] <= .95 * baseline["mae"] and trial["group_macro_mae"] < baseline["group_macro_mae"]
    return {"best_dev_share": share, "selected_share": share if passed else 0., "passed": passed,
            "external_used_for_selection": False, "deployed": False}


def develop(output, device):
    output.mkdir(parents=True, exist_ok=False)
    protocol = contract(device)
    atomic_json(output / "protocol.json", protocol)
    rows = infer("develop", device)
    atomic_json(output / "development_predictions.json", rows)
    report = score(rows, BLENDS)
    atomic_json(output / "development.json", report)
    selection = select(report) | {
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "development_sha256": sha256_file(output / "development.json"),
        "development_predictions_sha256": sha256_file(output / "development_predictions.json"),
    }
    atomic_json(output / "selection.json", selection)
    print(json.dumps(selection, indent=2), flush=True)


def external(output, device):
    selection = read(output / "selection.json")
    if ((output / "external_predictions.json").exists()
            or read(output / "protocol.json") != contract(device)
            or selection["protocol_sha256"] != sha256_file(output / "protocol.json")
            or selection["development_sha256"] != sha256_file(output / "development.json")
            or selection["development_predictions_sha256"] != sha256_file(output / "development_predictions.json")
            or select(read(output / "development.json"))["selected_share"] != selection["selected_share"]):
        raise ValueError("External role already scored, or frozen development evidence changed")
    rows = infer("external", device)
    atomic_json(output / "external_predictions.json", rows)
    blends = sorted({0., .5, 1., selection["selected_share"]})
    report = score(rows, blends)
    atomic_json(output / "external.json", report | {
        "selection_sha256": sha256_file(output / "selection.json"),
        "predictions_sha256": sha256_file(output / "external_predictions.json"),
    })
    print(json.dumps(report, indent=2), flush=True)


def replay(output):
    selection = read(output / "selection.json")
    development_predictions = output / "development_predictions.json"
    if (selection["protocol_sha256"] != sha256_file(output / "protocol.json")
            or selection["development_sha256"] != sha256_file(output / "development.json")
            or selection["development_predictions_sha256"] != sha256_file(development_predictions)):
        raise ValueError("Changed development evidence")
    development = score(read(development_predictions), BLENDS)
    if development != read(output / "development.json") or any(
            selection[key] != value for key, value in select(development).items()):
        raise ValueError("Development scores or selection cannot be reproduced")
    receipt = {"development": True}
    if (output / "external.json").exists():
        report = read(output / "external.json")
        predictions = output / "external_predictions.json"
        if (report.pop("selection_sha256") != sha256_file(output / "selection.json")
                or report.pop("predictions_sha256") != sha256_file(predictions)
                or report != score(read(predictions), sorted({0., .5, 1., selection["selected_share"]}))):
            raise ValueError("External scores cannot be reproduced")
        receipt["external"] = True
    atomic_json(output / "replay.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "external", "replay"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.phase == "replay":
        replay(args.output)
    else:
        {"develop": develop, "external": external}[args.phase](args.output, args.device)
