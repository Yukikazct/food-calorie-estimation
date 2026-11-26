"""Compare frozen automatic localizers on a distinct DFood gram-fitting cohort."""

import argparse
import json
from collections import Counter
from pathlib import Path

from extract_dfood_nonrice_auto_rois import (
    CLIP, MENU, ROOT, SAM_OPTIONS, clip_crop, digest, normalize, plate_source,
    read, regions, semantically_rank, write_new,
)
from study_dfood_nonrice_mask_portions import develop, load_cohorts, paired_interval, plan
from study_dfood_native_region_transfer import RUN as LOCATION_RUN

RUN = ROOT / "runs/dfood_adapted_mask_portions_v1"
PRIOR = ROOT / "runs/dfood_nonrice_auto_roi_v1"
WEIGHTS = LOCATION_RUN / "adapted/weights/last.pt"
OPTIONS = SAM_OPTIONS | {"imgsz": 384, "iou": .7, "max_det": 24}


def settings():
    by_role = load_cohorts()
    native = read(LOCATION_RUN / "assignment.json")
    participants = {r["participant_group"] for r in native["train"]}
    if participants & {r["person"] for r in by_role["development"]}:
        raise ValueError("Localization training and gram development share people")
    by_role["train"] = [r for r in by_role["train"] if r["person"] not in participants]
    inherited = read(PRIOR / "protocol.json")
    for name in ("models/chinese-clip-vit-base-patch16/config.json", "models/chinese-clip-vit-base-patch16/pytorch_model.bin",
                 "models/chinese-clip-vit-base-patch16/vocab.txt"):
        if digest(ROOT / name) != inherited["sha256"][name]:
            raise ValueError("Changed source text/image encoder")
    if digest(WEIGHTS) != read(LOCATION_RUN / "result.json")["weight_sha256"]:
        raise ValueError("Changed adapted checkpoint")
    spec = plan(by_role)
    spec["proposal"] = "Use either original FastSAM proposals or a YOLO11n-seg contour localizer fine-tuned " \
                       "only on separate DFood participants with class-free source masks. Reuse identical " \
                       "proposal geometry filters, ChineseCLIP matching, candidate arms and calibration."
    spec["training_participants_reserved_for_localization"] = sorted(participants)
    spec["localizer_parameters"] = OPTIONS
    spec["source_sha256"].update({str(path.relative_to(ROOT)): digest(path) for path in (
        Path(__file__), WEIGHTS, LOCATION_RUN / "assignment.json", LOCATION_RUN / "result.json",
        PRIOR / "broad_plan.json", PRIOR / "broad_candidates.jsonl", PRIOR / "protocol.json")})
    return by_role, spec


def proposals(admitted, device):
    import torch
    from transformers import BertTokenizerFast, ChineseCLIPModel
    from ultralytics import YOLO

    rows = [r for r in read(PRIOR / "broad_plan.json") if r["photo"] in admitted]
    if len(rows) != len(admitted):
        raise ValueError("The restricted cohort has a photo outside the proposal plan")
    journal = RUN / "adapted_candidates.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r["photo"] for r in previous] != [r["photo"] for r in rows[:len(previous)]]:
        raise ValueError("Candidate journal does not match the frozen cohort")
    if len(previous) == len(rows):
        return
    vocab = {r["id"]: r["name"] for r in read(MENU)["foods"]}
    codes = sorted({food for row in rows for food in row["menu_ids"]})
    code_index = {food: i for i, food in enumerate(codes)}
    torch.set_num_threads(4)
    clip = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).to(device).eval()
    tokenizer = BertTokenizerFast(vocab_file=str(CLIP / "vocab.txt"))
    detector = YOLO(str(WEIGHTS))
    with torch.inference_mode(), journal.open("a") as stream:
        tokens = tokenizer([f"一盘中餐，菜品是{vocab[food]}。" for food in codes], padding=True,
                           return_tensors="pt").to(device)
        text = normalize(clip.text_projection(clip.text_model(**tokens).last_hidden_state[:, 0]))
        for offset in range(len(previous), len(rows), 4):
            group = rows[offset:offset + 4]
            plates = [plate_source(row) for row in group]
            detections = detector.predict([plate[0] for plate in plates], device=device, **OPTIONS)
            for row, (image, ellipse, box, _), inference in zip(group, plates, detections, strict=True):
                candidates, masks = regions(inference, ellipse, box)
                views = [clip_crop(image, prop, mask, box) for prop, mask in zip(candidates, masks, strict=True)]
                names = row["menu_ids"]
                semantically_rank(clip, text, device, code_index, [(prop, names) for prop in candidates], views)
                best = {}
                for food_id in names:
                    key = str(food_id)
                    item = max(candidates, key=lambda p: (p["scores"][key], p["detector_conf"], -p["candidate_id"]), default=None)
                    best[key] = None if item is None else item["candidate_id"]
                keep = {key: row[key] for key in ("photo", "role", "group", "meal", "image_sha256")}
                output = keep | {"plate_bbox_xyxy": box, "candidates": candidates, "best_by_food": best,
                                 "status": "ok" if candidates else "no_candidate"}
                stream.write(json.dumps(output, allow_nan=False) + "\n")
            stream.flush()
            if offset % 32 == 0 or offset + len(group) == len(rows):
                print(f"Adapted regions {offset + len(group)}/{len(rows)}", flush=True)


def compare(outcomes):
    selected = {}
    for name, result in outcomes.items():
        rows = read(RUN / name / "predictions.json")
        arm = result["chosen"]
        selected[name] = {(r["photo"], r["food_id"]): r | {name: r[arm]} for r in rows}
    if selected["fastsam"].keys() != selected["adapted"].keys():
        raise ValueError("The two localizers changed the scoring denominator")
    paired = []
    for key, reference in selected["fastsam"].items():
        candidate = selected["adapted"][key]
        for field in ("person", "meal", "grams", "menu_prior", "dish_median"):
            if reference[field] != candidate[field]:
                raise ValueError("The localizer changed a nonvisual input or control")
        paired.append(candidate | {"fastsam": reference["fastsam"]})
    return paired_interval(paired, "adapted", "fastsam")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    people, protocol = settings()
    protocol["device"] = args.device
    if RUN.exists():
        if read(RUN / "protocol.json") != protocol or (RUN / "result.json").exists():
            raise ValueError("The adapted gram protocol changed or already completed")
    else:
        RUN.mkdir()
        write_new(RUN / "protocol.json", protocol)
    admitted = set().union(*(phase.keys() for phase in protocol["admitted_photos"].values()))
    reference = RUN / "fastsam_candidates.jsonl"
    if not reference.exists():
        with reference.open("x") as stream:
            for line in (PRIOR / "broad_candidates.jsonl").read_text().splitlines():
                if json.loads(line)["photo"] in admitted:
                    stream.write(line + "\n")
    proposals(admitted, args.device)
    report = {}
    for name in ("fastsam", "adapted"):
        path = RUN / name
        path.mkdir(exist_ok=True)
        if not (path / "protocol.json").exists():
            write_new(path / "protocol.json", protocol)
        candidate_file = RUN / f"{name}_candidates.jsonl"
        if not (path / "result.json").exists():
            develop(people, protocol, candidate_file, path)
        result = read(path / "result.json")
        if result["candidate_receipt_sha256"] != digest(candidate_file):
            raise ValueError("Changed localizer prediction record")
        counts = Counter(json.loads(line)["status"] for line in candidate_file.read_text().splitlines())
        report[name] = {key: result[key] for key in ("chosen", "supported_dev_portions", "covered_dev_portions",
                                                   "metrics", "paired_delta_95", "passed")}
        report[name]["proposal_status"] = dict(counts)
    intervals = compare(report)
    write_new(RUN / "result.json", {"localizers": report, "adapted_minus_fastsam_paired_95_g": intervals,
                                    "scope": "Reused development with known menus, no prior final labels read."})


if __name__ == "__main__":
    main()
