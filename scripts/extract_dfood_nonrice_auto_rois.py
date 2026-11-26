"""Freeze class-free DFood plate proposals and rank each by known menu text."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn.functional import normalize
from torchvision.transforms import functional as TF

from study_dfood_reference_photo_delta import FEATURES, HISTORY, MENU, ROLES, ROOT, digest, read, write_new
from foodcal.chinese_portions import CLIP_SHA


AUDIT = ROOT / "runs/dfood_nonrice_source_audit_v1"
TARGETS = AUDIT / "two_review_verified_nonrice.json"
OUT = ROOT / "runs/dfood_nonrice_auto_roi_v1"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
CLIP = ROOT / "models/chinese-clip-vit-base-patch16"
SAM = ROOT / "models/fastsam/FastSAM-s.pt"
SAM_SHA = "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"
COMPONENTS = ROOT / "runs/dfood_plate_fragment_audit_v1/source_components.json"
SPLIT = ROOT / "runs/chinese_portion_study_v1/menu/split_audit.json"
BACKGROUND = (124, 116, 104)
SAM_OPTIONS = {"imgsz": 640, "conf": .4, "iou": .9, "retina_masks": True, "verbose": False, "save": False, "max_det": 100}
MAX_MASKS = 24
TRUE_MASK_FIELDS = {"mask_path", "verified_mask_hash", "candidate_mask_index", "candidate_mask_pixels", "source_rice_index"}


def omit_numbers(source, names):
    for name in names:
        source = re.sub(rf'"{name}"\s*:\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*,', '', source)
        source = re.sub(rf',\s*"{name}"\s*:\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?=\s*\}})', '', source)
        if f'"{name}"' in source:
            raise ValueError(f"Unexpected layout for removed field {name}")
    return source


def target_rows():
    # Remove the weighed scalar before JSON decoding, even during ROI scoring.
    rows = json.loads(omit_numbers(TARGETS.read_text(), ("source_weighed_g",)))
    if len(rows) != 16 or len({r["nutr"] for r in rows}) != 16:
        raise ValueError("Changed double-reviewed target denominator")
    return rows


def source_groups():
    receipt = read(HISTORY / "cohort_receipt.json")
    for path, wanted in receipt["source_metadata_hashes"].items():
        if not path.endswith(".npz") and digest(ROOT / path) != wanted:
            raise ValueError(f"Source identity evidence changed: {path}")
    groups = {photo: root for root, photos in read(COMPONENTS).items() for photo in photos}
    participant_role = {p: role for role, people in read(SPLIT)["participants"].items() for p in people}
    return receipt, groups, participant_role


def broad_photos(receipt):
    # This is the same exact frozen source as load_cohorts, with grams excluded before JSON decoding.
    photos = {}
    for role in ROLES:
        path = HISTORY / f"cohort_{role}.jsonl"
        if digest(path) != receipt["role_artifact_hashes"][path.name]:
            raise ValueError("Frozen cohort source changed")
        for line in omit_numbers(path.read_text(), ("grams",)).splitlines():
            row = json.loads(line)
            record = {"photo": row["id"], "role": role, "group": row["person"], "meal": row["meal"],
                      "component": row["component"], "menu_ids": []}
            current = photos.setdefault(row["id"], record)
            code = row["food_id"]
            if (any(current[k] != record[k] for k in record if k != "menu_ids") or code in current["menu_ids"]):
                raise ValueError("Inconsistent frozen cohort photo")
            current["menu_ids"].append(code)
    return photos


def plate_record(row):
    path = FEATURES / f"{row['photo']}.npz"
    if not path.is_file():
        return row | {"image_sha256": None, "dhash": None, "plate_bbox": None, "plate_feature_sha256": None}
    with np.load(path, allow_pickle=False) as npz:
        box = npz["plate"].tolist() if "plate" in npz else None
        rgb_sha = str(npz["source_sha"])
        dhash = int(str(npz["dhash"]), 16)
    if box is not None and (len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        raise ValueError(f"Invalid frozen plate box: {row['photo']}")
    return row | {"image_sha256": rgb_sha, "dhash": dhash, "plate_bbox": box, "plate_feature_sha256": digest(path)}


def check_group_overlap(records, target_ids, component):
    by_role = {role: [r for r in records.values() if r["role"] == role] for role in ROLES}
    overlaps = []
    for l in by_role["train"]:
        for r in by_role["development"]:
            compared = l["dhash"] is not None and r["dhash"] is not None
            bits = (l["dhash"] ^ r["dhash"]).bit_count() if compared else None
            kinds = [kind for kind, yes in (("participants", l["group"] == r["group"]), ("meals", l["meal"] == r["meal"]),
                                            ("foreground_component", component[l["photo"]] == component[r["photo"]]),
                                            ("exact_sha", l["image_sha256"] and l["image_sha256"] == r["image_sha256"]),
                                            ("dhash_le_5", bits is not None and bits <= 5)) if yes]
            if kinds:
                overlaps.append({"train": l["photo"], "development": r["photo"], "kinds": kinds, "dhash_distance": bits})
    blocked = {r[k] for r in overlaps for k in ROLES}
    return overlaps, blocked, {role: len({r["photo"] for r in by_role[role]} & target_ids) for role in ROLES}


def plan(output):
    receipt, components, roles = source_groups()
    names = {r["id"]: r["name"] for r in read(MENU)["foods"]}
    name_codes = {name: code for code, name in names.items()}
    original_broad = broad_photos(receipt)
    all_rows = {p: plate_record(row) for p, row in original_broad.items()}
    targets, broad = [], []
    target_ids = set()
    for source in target_rows():
        p = source["nutr"]
        record = {"photo": p, "role": source["role"], "group": source["group"], "meal": source["meal"],
                  "component": components[p], "menu_ids": sorted({name_codes[n] for n in source["source_menu_ignoring_mass"]})}
        plate = all_rows.get(p) or plate_record(record)
        if plate["image_sha256"] != source["verified_photo_hash"] or source["food_id"] not in record["menu_ids"]:
            raise ValueError("Blind target doesn't match frozen RGB or menu")
        if p in all_rows and any(plate[k] != record[k] for k in ("role", "group", "meal", "component")):
            raise ValueError("Blind target reused in a different cohort role")
        all_rows.setdefault(p, plate)
        targets.append(plate | record | {"target_id": source["food_id"]})
        target_ids.add(p)
    for photo, row in all_rows.items():
        if row["role"] not in ROLES or roles.get(row["group"]) != row["role"] or components[photo] != row["component"]:
            raise ValueError("Photo outside frozen participant or component role")
        if not all(code in names for code in row["menu_ids"]):
            raise ValueError("Unknown confirmed dish name code")
    overlaps, blocked, _ = check_group_overlap(all_rows, target_ids, components)
    if any(kind in item["kinds"] for item in overlaps for kind in ("participants", "meals", "foreground_component", "exact_sha")):
        raise ValueError("Photo, participant, meal or known foreground crosses roles")
    for photo, original in original_broad.items():
        row = all_rows[photo]
        if row["plate_bbox"] is not None and len(original["menu_ids"]) >= 3:
            broad.append(row | {"menu_ids": sorted(original["menu_ids"])})
    for row in broad + targets:
        row["status"] = "cross_role_near_hash" if row["photo"] in blocked else "planned"
    role_counts = lambda rows: {role: {"photos": sum(r["role"] == role for r in rows),
                                      "people": len({r["group"] for r in rows if r["role"] == role})} for role in ROLES}
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "target_plan.json", targets)
    write_new(output / "broad_plan.json", broad)
    write_new(output / "identity_audit.json", {
        "broad_source": role_counts(list(original_broad.values())), "broad_eligible": role_counts(broad),
        "target": role_counts(targets), "target_identical_photo_in_broad": sorted(target_ids & {r["photo"] for r in broad}),
        "target_same_role_component_in_broad": sorted(r["photo"] for r in targets if any(
            r["component"] == b["component"] and r["role"] == b["role"] for b in broad)),
        "cross_role_matches": overlaps, "all_matched_near_hash_photos_abstained": bool(overlaps),
        "training_source_boundary": "No DFood training or tuning in these two generic public checkpoints. The public pretraining corpora are not exhaustively indexed for raw-image or foreground matching, so unlisted overlap cannot be excluded. The verification here is between local cohorts only.",
    })
    files = [Path(__file__), TARGETS, COMPONENTS, SPLIT, MENU, SAM, CLIP / "pytorch_model.bin", CLIP / "config.json",
             CLIP / "vocab.txt", FEATURES.parent / "feature_protocol.json", HISTORY / "cohort_receipt.json",
             *(HISTORY / f"cohort_{role}.jsonl" for role in ROLES)]
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in files}
    if inputs[str(SAM.relative_to(ROOT))] != SAM_SHA or inputs[str((CLIP / 'pytorch_model.bin').relative_to(ROOT))] != CLIP_SHA:
        raise ValueError("Pretrained artifact differs from its earlier verified digest")
    write_new(output / "protocol.json", {
        "sha256": inputs, "plans": {role: digest(output / f"{role}_plan.json") for role in ("target", "broad")},
        "fastsam_source": "https://github.com/ultralytics/assets/releases/tag/v8.4.0",
        "fastsam_pretraining": "FastSAM authors report training a YOLOv8-seg architecture on approximately 2% of the SA-1B dataset. https://github.com/CASIA-IVA-Lab/FastSAM",
        "clip_source": "https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16",
        "clip_pretraining": "Chinese-CLIP author paper describes about 200 million public Chinese image-text pairs. https://arxiv.org/abs/2211.01335",
        "plate_source": "Frozen Grounding DINO plate/bowl box from existing feature cache. Exact photograph hash and box receipt checked. Native photo crop; ellipse side inset 1% and exterior replaced with RGB 124,116,104. No scale or exterior pixels enter proposals or crops.",
        "proposal": "Fixed pretrained FastSAM-s on ellipse-screened native plate. Keep masks with 0.4%-35% clipped plate area, at least 85% of mask within ellipse, at least 20% rectangle fill. Reject duplicate masks above IoU .85 in detector confidence order. At most 24 proposals.",
        "parameters": SAM_OPTIONS | {"mask_nms_iou": .85, "max_masks": MAX_MASKS},
        "semantics": "Mask all pixels outside each proposal with the same neutral RGB. Tight crop letterboxed to 224 square; use Chinese-CLIP image embedding and Chinese text prompts containing each menu name. Score = cosine(target) - 0.5*max(cosine(other menu dish)); top score then detector confidence then candidate ID. Names are supplied, no weight, true mask, menu quantity or scale is used. No similarity threshold calibrated on either cohort. Scores preserve all menu candidates for independent matching.",
        "heldout_opened": False, "target_label_access": "Source grams removed before decoding. True target mask pixels opened only in score, after proposal output is frozen.",
    })
    print(json.dumps({"target": role_counts(targets), "broad": role_counts(broad), "cross_role_near_hash_matches": len(overlaps)}), flush=True)


def plate_source(row):
    photo = row["photo"]
    if not re.fullmatch(r"\d{6}", photo):
        raise ValueError("Unexpected source photo ID")
    raw = (PHOTOS / f"{photo}.png").read_bytes()
    if sha256(raw).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Frozen photograph changed: {photo}")
    with Image.open(BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    w, h = image.size
    x0, y0, x1, y1 = row["plate_bbox"]
    box = [math.floor(w*x0), math.floor(h*y0), math.ceil(w*x1), math.ceil(h*y1)]
    crop = image.crop(box)
    ellipse = Image.new("L", crop.size)
    cw, ch = crop.size
    xpad, ypad = round(.01*cw), round(.01*ch)
    ImageDraw.Draw(ellipse).ellipse((xpad, ypad, cw-1-xpad, ch-1-ypad), fill=255)
    return Image.composite(crop, Image.new("RGB", crop.size, BACKGROUND), ellipse), np.asarray(ellipse) > 0, box, image.size


def regions(result, plate, box):
    if result.masks is None:
        return [], []
    masks = result.masks.data.cpu().numpy().astype(bool)
    confidence = result.boxes.conf.cpu().numpy()
    plate_area = int(plate.sum())
    proposals, accepted, small = [], [], []
    for i in sorted(range(len(masks)), key=lambda j: (-float(confidence[j]), j)):
        original = masks[i]
        if original.shape != plate.shape:
            raise ValueError("FastSAM output not on native crop grid")
        mask = original & plate
        n = int(mask.sum())
        if not .004 <= n/plate_area <= .35:
            continue
        enclosed = n / int(original.sum())
        if enclosed < .85:
            continue
        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        if n < .20*w*h:
            continue
        reduced = cv2.resize(mask.view(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST).astype(bool)
        if any(np.count_nonzero(reduced & old) > .85*np.count_nonzero(reduced | old) for old in small):
            continue
        accepted.append(mask)
        small.append(reduced)
        proposals.append({"candidate_id": len(proposals), "bbox_xyxy": [x+box[0], y+box[1], x+w+box[0], y+h+box[1]],
                          "area_px": n, "area_frac": n/plate_area, "detector_conf": float(confidence[i]),
                          "clipped_fraction": 1-enclosed})
        if len(proposals) == MAX_MASKS:
            break
    return proposals, accepted


def clip_crop(image, proposal, mask, box):
    x0, y0, x1, y1 = proposal["bbox_xyxy"]
    coords = [x0-box[0], y0-box[1], x1-box[0], y1-box[1]]
    cropped = image.crop(coords)
    cut = Image.fromarray(mask[coords[1]:coords[3], coords[0]:coords[2]].astype(np.uint8)*255)
    view = Image.composite(cropped, Image.new("RGB", cropped.size, BACKGROUND), cut)
    return ImageOps.pad(view, (224, 224), method=Image.Resampling.BICUBIC, color=BACKGROUND)


def semantically_rank(model, text, device, menus, exposures, views):
    chunks = []
    for start in range(0, len(views), 32):
        batch = torch.stack([TF.normalize(TF.to_tensor(im), [.48145466, .4578275, .40821073],
                                          [.26862954, .26130258, .27577711]) for im in views[start:start+32]]).to(device)
        vision = model.vision_model(pixel_values=batch)
        visual = normalize(model.visual_projection(vision.pooler_output))
        chunks.extend((visual @ text.T).float().cpu().numpy())
    for exposure, cosine in zip(exposures, chunks, strict=True):
        proposal, menu = exposure
        values = {str(i): float(cosine[menus[i]]) for i in menu}
        proposal["cosines"] = values
        proposal["scores"] = {code: value - .5*max((v for k, v in values.items() if k != code), default=0.)
                              for code, value in values.items()}


def inference(output, role, device, batch_size):
    from transformers import BertTokenizerFast, ChineseCLIPModel
    from ultralytics import FastSAM

    frozen = read(output / "protocol.json")
    path = output / f"{role}_plan.json"
    if digest(path) != frozen["plans"][role] or any(digest(ROOT / p) != value for p, value in frozen["sha256"].items()):
        raise ValueError("Frozen candidate plan or checkpoint changed")
    rows = read(path)
    journal = output / f"{role}_candidates.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r["photo"] for r in previous] != [r["photo"] for r in rows[:len(previous)]]:
        raise ValueError("Candidate journal does not match frozen plan order")
    if len(previous) == len(rows):
        return
    names = {r["id"]: r["name"] for r in read(MENU)["foods"]}
    all_codes = sorted({code for row in rows for code in row["menu_ids"]})
    menu_index = {code: i for i, code in enumerate(all_codes)}
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).to(device).eval()
    tokenizer = BertTokenizerFast(vocab_file=str(CLIP / "vocab.txt"))
    seg = FastSAM(str(SAM))
    mask_dir = output / "target_candidate_masks"
    if role == "target":
        mask_dir.mkdir(exist_ok=True)
    with torch.inference_mode(), journal.open("a") as stream:
        token = tokenizer([f"一盘中餐，菜品是{names[code]}。" for code in all_codes], padding=True, return_tensors="pt").to(device)
        text = normalize(model.text_projection(model.text_model(**token).last_hidden_state[:, 0]))
        for start in range(len(previous), len(rows), batch_size):
            batch = rows[start:start+batch_size]
            local = {r["photo"]: plate_source(r) for r in batch if r["status"] == "planned" and r["plate_bbox"] is not None}
            results = seg([args[0] for args in local.values()], device=device, **SAM_OPTIONS) if local else []
            by_photo, exposures, views = {}, [], []
            for (photo, (img, ellipse, box, image_size)), result in zip(local.items(), results, strict=True):
                proposals, masks = regions(result, ellipse, box)
                by_photo[photo] = (proposals, int(ellipse.sum()), box, image_size)
                selected = next(r["menu_ids"] for r in batch if r["photo"] == photo)
                exposures.extend((r, selected) for r in proposals)
                views.extend(clip_crop(img, proposal, mask, box) for proposal, mask in zip(proposals, masks, strict=True))
                if role == "target":
                    temp = mask_dir / f"{photo}.pending"
                    packed = [np.packbits(mask, axis=None) for mask in masks]
                    with temp.open("wb") as packed_file:
                        np.savez_compressed(packed_file, packed=packed, shape=ellipse.shape, crop_box=box)
                    temp.replace(mask_dir / f"{photo}.npz")
            semantically_rank(model, text, device, menu_index, exposures, views)
            for row in batch:
                p = row["photo"]
                proposals, plate_area, box, image_size = by_photo.get(p, ([], None, None, None))
                best = {}
                for j in row["menu_ids"]:
                    code = str(j)
                    chosen = max(proposals, key=lambda cand: (cand["scores"][code], cand["detector_conf"], -cand["candidate_id"]), default=None)
                    best[code] = chosen["candidate_id"] if chosen is not None else None
                item = {key: row[key] for key in ("photo", "role", "group", "meal", "component", "image_sha256", "plate_bbox", "menu_ids")}
                status = row["status"] if row["status"] != "planned" else "ok" if proposals else "no_candidate"
                item.update({"status": status, "plate_bbox_xyxy": box, "image_size": image_size, "plate_area_px": plate_area,
                             "candidates": proposals, "best_by_food": best})
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            if start % 24 == 0 or start+len(batch) == len(rows):
                print(f"{role} {start+len(batch)}/{len(rows)}", flush=True)
    write_new(output / f"{role}_receipt.json", {"proposal_sha256": digest(journal), "photos": len(rows), "device": device,
                                                 "batch_size": batch_size, "model_parameters": SAM_OPTIONS})


def score(output):
    path = output / "target_candidates.jsonl"
    receipt = read(output / "target_receipt.json")
    if digest(path) != receipt["proposal_sha256"]:
        raise ValueError("Candidate journal changed before target-mask scoring")
    candidates = {r["photo"]: r for line in path.read_text().splitlines() for r in [json.loads(line)]}
    results = []
    for source in target_rows():
        row = candidates[source["nutr"]]
        key = str(source["food_id"])
        source_path = ROOT / source["mask_path"]
        if digest(source_path) != source["verified_mask_hash"]:
            raise ValueError("Double-reviewed ROI image changed")
        with Image.open(source_path) as annotation:
            actual = np.asarray(annotation) == source["candidate_mask_index"]
        reference_area = int(actual.sum())
        if reference_area != source["candidate_mask_pixels"]:
            raise ValueError("Double-reviewed ROI pixel count changed")
        selected = row["best_by_food"][key]
        ious = []
        if row["candidates"]:
            with np.load(output / "target_candidate_masks" / f"{row['photo']}.npz", allow_pickle=False) as data:
                h, w = data["shape"]
                x0, y0, x1, y1 = data["crop_box"]
                if actual.shape[::-1] != tuple(row["image_size"]) or row["plate_bbox_xyxy"] != [int(k) for k in data["crop_box"]]:
                    raise ValueError("Source ROI and proposal coordinate grids differ")
                inside = actual[y0:y1, x0:x1]
                for proposal, bits in zip(row["candidates"], data["packed"], strict=True):
                    mask = np.unpackbits(bits, count=int(h*w)).reshape(h, w).astype(bool)
                    area = int(mask.sum())
                    if area != proposal["area_px"]:
                        raise ValueError("Packed candidate changed")
                    overlap = int(np.count_nonzero(mask & inside))
                    ious.append(overlap / (area + reference_area - overlap))
        best_iou = max(ious, default=0.)
        selected_iou = ious[selected] if selected is not None else 0.
        results.append({"photo": row["photo"], "role": row["role"], "group": row["group"],
                        "meal": row["meal"], "food_id": source["food_id"], "candidates": len(ious),
                        "selected_candidate": selected, "candidate_mask_ious": ious, "best_iou": best_iou,
                        "selected_iou": selected_iou, "true_roi_area_px": reference_area,
                        "selected_roi_area_px": row["candidates"][selected]["area_px"] if selected is not None else None,
                        "outcome": "selected_match" if selected_iou >= .5 else "wrong_selection" if best_iou >= .5 else "proposal_miss"})
    def summarize(rows):
        return {"photos": len(rows), "people": len({row["group"] for row in rows}),
                "with_any_candidates": sum(bool(r["candidates"]) for r in rows),
                "outcomes_iou_ge_0_5": dict(Counter(r["outcome"] for r in rows)),
                "oracle_best_iou_median": float(np.median([r["best_iou"] for r in rows])),
                "selected_iou_median": float(np.median([r["selected_iou"] for r in rows]))}
    obj = {"target_predictions_sha256": digest(path), "all": summarize(results),
           "by_role": {role: summarize([row for row in results if row["role"] == role]) for role in ROLES},
           "rows": results}
    write_new(output / "target_localization.json", obj)
    print(json.dumps(obj["all"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "target", "broad", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 12:
        parser.error("batch size must be between 1 and 12")
    if args.stage == "plan":
        plan(args.output)
    elif args.stage == "score":
        score(args.output)
    else:
        inference(args.output, args.stage, args.device, args.batch_size)
