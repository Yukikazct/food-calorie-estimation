"""Check supplemental regions against a second localizer and a separate supervised crop classifier."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from audit_tray_region_review import STRATA, freeze, named_report, run
from compare_dish_localizers import geometry
from evaluate_dishseg_pilot import grounding_predictions, match_boxes
from foodcal.detection import intersection_over_union
from foodcal.model import build_model
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from run_dfood_box_distillation import paired_f1_delta
from run_dfood_review_distillation import read, verify
from train_dish_crops import crop_tensor, infer

PREVIOUS = ROOT / "data/processed/tray_region_review_v1"
CROP_RUN = ROOT / "runs/dish_crop_transfer_v1"
MIN_AGREEMENT = .50
MAX_CONTAINMENT = .85


def inside_existing(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    # A fragment contained in another food and a box spanning multiple foods are both suspect.
    return overlap / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])) >= MAX_CONTAINMENT


def verify_boxes(boxes, corroborating, crop_scores, other, min_score):
    original = [box for box in boxes if box["origin"] == "open"]
    extras = [box for box in boxes if box["origin"] != "open"]
    vetted = original.copy()
    decisions = []
    used = set()
    for box, scores in zip(extras, crop_scores, strict=True):
        iou, witness = max(((intersection_over_union(box["bbox"], p["bbox"]), i) for i,p in enumerate(corroborating)
                            if i not in used), default=(0., -1))
        top = int(np.argmax(scores))
        if any(inside_existing(box["bbox"], prior["bbox"]) for prior in vetted):
            action = "contained_or_spanning"
        elif iou < MIN_AGREEMENT:
            action = "no_independent_box"
        else:
            used.add(witness)
            if box["label"] != other and top == box["label"] and scores[top] >= min_score:
                vetted.append(dict(box, shortlist=[top]))
                action = "named"
            else:
                vetted.append(dict(box, label=other, shortlist=[]))
                action = "unnamed"
        decisions.append({"bbox": box["bbox"], "label": box["label"], "crop_scores": scores, "best_iou": iou,
                          "witness_index": witness, "decision": action})
    return vetted, decisions


def per_photo_names(row, boxes, labels):
    matches = match_boxes(boxes, row["objects"])
    truth = [t["source_label"] for t in row["objects"]]
    known = set(labels[:-1])
    correct = sum(truth[t] in known and labels[boxes[i]["label"]] == truth[t] for t,i in matches.items())
    return [correct, sum(b["label"] != len(labels)-1 for b in boxes), sum(t in known for t in truth)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tray_proposal_agreement_v1")
    args = parser.parse_args()
    if args.name in ("", ".", "..") or Path(args.name).name != args.name:
        parser.error("Use a new experiment name")
    dataset, output = ROOT / "data/processed" / args.name, ROOT / "runs" / args.name
    if dataset.exists() or output.exists():
        parser.error("Experiment directory already exists")
    old_index = read(PREVIOUS / "protocol.json")
    previous = [(PREVIOUS / f"{name}.json", old_index["manifests"][name]) for name in STRATA]
    external = ROOT / "data/processed/dfood_box_review_v1"
    previous.append((external / "held_out.json", read(external / "audit_source.json")["manifest_sha256"]))
    freeze(dataset, previous_manifests=previous)
    labels = read(dataset / "protocol.json")["labels"]
    checkpoint = CROP_RUN / "expanded_crops.pt"
    chosen = read(CROP_RUN / "development.json")
    verify(checkpoint, chosen["expanded_checkpoint_sha256"])
    threshold = chosen["selected"]["threshold"]
    ground_dir = ROOT / "models/grounding-dino-tiny"
    for filename, expected in read(CROP_RUN / "protocol.json")["grounding_assets"].items():
        verify(ground_dir / filename, expected)
    output.mkdir()
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"),
               "crop_checkpoint": digest_file(checkpoint), "crop_threshold": threshold, "geometry_iou": MIN_AGREEMENT,
               "containment_limit": MAX_CONTAINMENT, "script_sha256": digest_file(Path(__file__)),
               "baseline_script_sha256": digest_file(ROOT / "scripts/audit_tray_region_review.py"),
               "decision": "Compare unchanged original, unverified supplements, and verified supplements. Deployment requires >=5pp named F1 gain over original in numeric and <=3pp precision loss in either stratum. No calibration on these photos."})
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    torch.set_num_threads(5)
    run(dataset, output / "baseline")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["labels"] != labels:
        raise ValueError("Crop label ordering differs")
    classifier = build_model(len(labels))
    classifier.load_state_dict(state["weights"])
    classifier.to("mps").eval()
    reports = {}
    for name in STRATA:
        rows = read(dataset / f"{name}.json")
        cache = output / "baseline" / name / "regions.jsonl"
        records = [json.loads(line) for line in cache.read_text().splitlines()]
        if [r["id"] for r in records] != [r["id"] for r in rows]:
            raise ValueError("Mismatched image order")
        arms = {"original": [], "unchecked": [], "verified": []}
        totals = Counter()
        with (output / f"{name}_review.jsonl").open("x") as stream:
            for row, rec, grounding in zip(rows, records, grounding_predictions(rows, dataset, "mps"), strict=True):
                boxes = rec["boxes"]
                with Image.open(dataset / row["path"]) as im:
                    crops = [crop_tensor(im, box["bbox"]) for box in boxes if box["origin"] == "detector"]
                scores = infer(classifier, torch.stack(crops), "mps").tolist() if crops else []
                vetted, decisions = verify_boxes(boxes, grounding, scores, len(labels)-1, threshold)
                arms["original"].append([b for b in boxes if b["origin"] == "open"])
                arms["unchecked"].append(boxes)
                arms["verified"].append(vetted)
                totals.update(d["decision"] for d in decisions)
                stream.write(json.dumps({"id": row["id"], "grounding": grounding, "decisions": decisions,
                                         "verified": vetted}, ensure_ascii=False) + "\n")
        scores = {key: np.array([per_photo_names(r,b,labels) for r,b in zip(rows,preds,strict=True)]) for key,preds in arms.items()}
        reports[name] = {key: {"geometry": geometry(rows,preds), "naming": named_report(rows,preds,labels)} for key,preds in arms.items()}
        reports[name]["decisions"] = totals
        reports[name]["paired_verified_f1_delta"] = {key: paired_f1_delta(scores[key], scores["verified"]) for key in ("original","unchecked")}
        write_json(output / f"{name}_metrics.json", reports[name])
    write_json(output / "metrics.json", reports)


if __name__ == "__main__":
    main()
