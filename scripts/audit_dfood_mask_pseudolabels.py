"""Blind, CPU-only weak naming of exactly shared DFood-TJ measured and segmented frames."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import json
from statistics import mean, median
import zlib

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from prepare_dfood_weighed_masks import ROOT, VERIFIED, setup
from study_personal_weighed_history import MEALS, PARTICIPANTS, PHOTOS, SPLITS, allowed_photos
from foodcal.chinese_portions import CLIP_SHA

OUT = ROOT / "runs/dfood_mask_pseudolabel_audit_v3"
NONRICE = ROOT / "runs/dfood_nonrice_source_audit_v1"
BLIND = NONRICE / "blind_second_review_key_v1/source_key.json"
DOUBLE = NONRICE / "two_review_verified_nonrice.json"
FOREGROUND = ROOT / "runs/dfood_plate_fragment_audit_v1"
MENU = ROOT / "data/processed/chinese_portions_v2/menu.json"
HISTORY = ROOT / "data/processed/dfood_history_inventory_v1/audit.json"
CLIP = ROOT / "models/chinese-clip-vit-base-patch16"
RICE = (0, 15)
PRIORITY_ROLES = ("train", "development")
FOOD_PAD = (0.10, 0.30)
MARGIN = .01
BACKGROUND = (122, 117, 106)
METHODS = ("greedy", "joint", "guarded_joint", "oracle_rice_guard")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def pair_assets(pair, entries, masks):
    def handle(source):
        return VERIFIED / f"seg-{source.header_offset}.png"
    seg, nutr = pair["seg"], pair["nutr"]
    left, meta = [(handle(info), info) for info in (entries[seg], masks[seg])]
    raw = ROOT / f"data/raw/dfood_tj_v3/portion_food_v1/photos/{nutr}.png"
    if not (left[0].is_file() and meta[0].is_file() and raw.is_file()):
        return None
    hashes = []
    for path, record in (left, meta):
        value = path.read_bytes()
        if len(value) != record.file_size or zlib.crc32(value) != record.CRC:
            raise ValueError(f"Archive member changed: {path}")
        hashes.append(digest(path))
    if (raw.stat().st_size != pair["size"] or hashes[0] != digest(raw)):
        raise ValueError("Original RGB bytes do not match both DFood source archives")
    with Image.open(left[0]) as image, Image.open(meta[0]) as mask:
        if image.size != mask.size or mask.mode != "L":
            raise ValueError("DFood RGB and instance mask geometry disagree")
    return {"image_path": str(raw.relative_to(ROOT)), "mask_path": str(meta[0].relative_to(ROOT)),
            "image_sha256": hashes[0], "mask_sha256": hashes[1], "seg_rgb_archive_sha256": hashes[0],
            "seg_id": seg}


def make_tasks(output):
    output.mkdir(parents=True, exist_ok=False)
    assets = [Path(__file__).resolve(), BLIND, SPLITS, MEALS, PARTICIPANTS, PHOTOS, MENU, HISTORY,
              FOREGROUND / "component_audit.json", FOREGROUND / "source_components.json",
              CLIP / "pytorch_model.bin", CLIP / "config.json", CLIP / "vocab.txt", CLIP / "preprocessor_config.json"]
    if digest(CLIP / "pytorch_model.bin") != CLIP_SHA:
        raise ValueError("The checked Chinese-CLIP weights changed")
    history = read(HISTORY)
    version = history["versions"]["V3"]
    if version["license_url"]["code"] != "CC0":
        raise ValueError("Unexpected current release license")
    blind_cards = read(BLIND)
    all_pairs, images, masks, _ = setup()
    index = {row["nutr"]: row for row in all_pairs}
    assert len(index) == len(all_pairs)
    keep = read(FOREGROUND / "component_audit.json")
    if keep["preview"] or not keep["component_disjoint"]:
        raise ValueError("DFood physical food graph was not verified")
    canonical = {key: role for role in PRIORITY_ROLES for key in keep["retained"][role]}
    assigned = {key: role for role, ids in read(SPLITS).items() for key in ids}
    persons = {p: role for role, group in read(PARTICIPANTS)["participants"].items() for p in group}
    roles = {role: {key for key, wanted in assigned.items() if wanted == role} for role in PRIORITY_ROLES}
    group_for = read(MEALS)
    connected = read(FOREGROUND / "source_components.json")
    component = {key: group for group, photos in connected.items() for key in photos}
    named = {row["id"]: row["name"] for row in read(MENU)}
    ids = {r["source"]["nutr"] for r in blind_cards.values()} | (set(canonical) & set(index))
    if not ids <= roles["train"] | roles["development"]:
        raise ValueError("A final or calibration sample was requested")
    measured = {row["id"]: row for row in allowed_photos(ids)}
    candidates, scope = {}, Counter()
    for key in sorted(ids):
        row = measured[key]
        canonical_role = canonical.get(key)
        if canonical_role is not None:
            scope[canonical_role + "/unique_archive_candidate"] += 1
        member = pair_assets(index[key], images, masks) if key in index else None
        if not member:
            if canonical_role is not None:
                scope[canonical_role + "/missing_local_complement"] += 1
            continue
        role = assigned[key]
        person = row["patient_group"]
        meal = group_for[key]
        group = component.get(key)
        if persons.get(person) != role or not meal.startswith(person + "-") or not group:
            raise ValueError("Different participant or meal from independently frozen membership")
        menu_ids = [p["food_id"] for p in row["portions"]]
        if len(menu_ids) != len(set(menu_ids)) or not all(p["grams"] > 0 for p in row["portions"]):
            continue
        if not np.isclose(sum(p["grams"] for p in row["portions"]), row["grams"]):
            raise ValueError("Incomplete weighed menu")
        candidates[key] = member | {"role": role, "person": person, "meal": meal, "component": group,
                                    "menu": {str(c): named[c] for c in menu_ids}, "canonical": canonical_role is not None}
        if canonical_role is not None:
            scope[canonical_role + "/byte_identical_local_rgb_and_mask"] += 1
    # Strict expansion graph excludes even proposed roles inside a source component reused across roles.
    conflicts = {group for group, photos in connected.items() if len({assigned.get(k) for k in photos} - {None}) > 1}
    blind = []
    for anonymous, item in blind_cards.items():
        source = item["source"]
        key = source["nutr"]
        row = candidates[key]
        assert source["verified_photo_hash"] == row["image_sha256"] and source["verified_mask_hash"] == row["mask_sha256"]
        assert source["role"] == row["role"] and row["menu"][str(source["food_id"])] == source["food_name"]
        blind.append({"card": anonymous, "photo": key, "food_id": source["food_id"],
                      "oracle_rice_mask": source["source_rice_index"]})
    eligible_expansion = [
        key for key, row in candidates.items()
        if row["canonical"] and row["component"] not in conflicts and any(int(x) not in RICE for x in row["menu"])
    ]
    keys = {row["photo"] for row in blind} | set(eligible_expansion)
    plan = {
        "scope": "Only existing DFood train and development. Pixel truth is class-agnostic; published nutrition "
                 "rows contribute allowed menu names but no gram values to the CLIP encoder or assignment. "
                 "Mobile/raw IDs, group, role and display order are never model inputs.",
        "provenance": "Use unique original Seg/Nutr archive CRC/size pairs only to find candidates. Verify "
                      "both cached RGB files agree in SHA-256, original member CRC, exact mask geometry and "
                      "retained participant/meal roles. Exclude cross-role foreground groups for all expansion.",
        "adapter": "CPU Chinese-CLIP with two foreground-only neutral crops of each grayscale instance, "
                   "constant padding, class labels only from known active menu. Score greedy, two-view average "
                   "Hungarian, both-view agreement with cosine margins, and an additional oracle rice anchor arm.",
        "weak_gate": "Native instance count must match weighed menu size; each crop setting must agree on "
                     "the full best assignment for the target; each selected edge must be both instance-best and "
                     "menu-best by at least 0.01 on the mean score. A passing edge is a manual verification lead.",
        "blind": "Only the independently prepared public task and source key can enter inference. Prior human "
                 "choice, accepted weights and outcomes are opened in a separate scoring stage after model scores.",
        "size": "Two-view projection is not metric scale. On previously double-reviewed, labeled development "
                "targets with two or more same exact dish training participants, compare plain same-dish median "
                "with weight directly proportional to plate-box-normalized true region area.",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in assets}, "provenance_counts": dict(scope),
        "canonical_conflicting_components": len(conflicts), "crops_context_padding": list(FOOD_PAD),
        "margin": MARGIN, "expandable_photos": len(eligible_expansion), "blind_cards": len(blind),
    }
    write(output / "protocol.json", plan)
    write(output / "tasks.json", {"cards": blind, "expansion": eligible_expansion,
                                  "inputs": {k: candidates[k] for k in sorted(keys)}})
    print("Prepared", len(blind), "blind cards, usable expansion", len(eligible_expansion), flush=True)


def cutouts(info):
    with Image.open(ROOT / info["image_path"]) as source, Image.open(ROOT / info["mask_path"]) as band:
        rgb = np.asarray(source.convert("RGB"))
        mask = np.asarray(band)
    foreground = {}
    for value in np.unique(mask):
        if value == 0:
            continue
        binary = mask == value
        if binary.sum() < 32:
            continue
        y, x = np.where(binary)
        bounds = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        regions = []
        for portion in FOOD_PAD:
            pad = round(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * portion)
            a, b, c, d = max(0, bounds[0] - pad), max(0, bounds[1] - pad), min(rgb.shape[1], bounds[2] + pad), min(rgb.shape[0], bounds[3] + pad)
            flat = np.where(binary[b:d, a:c, None], rgb[b:d, a:c], np.asarray(BACKGROUND, dtype=np.uint8))
            image = ImageOps.contain(Image.fromarray(flat), (224, 224), Image.Resampling.LANCZOS)
            frame = Image.new("RGB", (224, 224), BACKGROUND)
            frame.paste(image, ((224 - image.width) // 2, (224 - image.height) // 2))
            regions.append(frame)
        foreground[int(value)] = regions
    if not foreground:
        raise ValueError("Empty source grayscale mask")
    return foreground


def assignments(matrix):
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return dict(zip(cols.tolist(), rows.tolist()))


def guarded(similarities, blocked=None):
    planes = similarities if blocked is None else similarities[:, blocked[0]][:, :, blocked[1]]
    if planes.shape[1] != planes.shape[2]:
        return {}
    average = planes.mean(axis=0)
    solutions = [assignments(x) for x in planes]
    winners = assignments(average)
    kept = {}
    for name, region in winners.items():
        a = np.delete(average[:, name], region)
        b = np.delete(average[region], name)
        if (all(z.get(name) == region for z in solutions)
                and (not len(a) or average[region, name] - a.max() >= MARGIN)
                and (not len(b) or average[region, name] - b.max() >= MARGIN)):
            if blocked is not None:
                region, name = blocked[0][region], blocked[1][name]
            kept[name] = region
    return kept


def infer(output):
    import torch
    from transformers import BertTokenizerFast, ChineseCLIPImageProcessor, ChineseCLIPModel

    plan, tasks = (read(output / key) for key in ("protocol.json", "tasks.json"))
    assert all(digest(ROOT / fname) == wanted for fname, wanted in plan["source_sha256"].items())
    torch.set_num_threads(4)
    model = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).eval()
    tokenizer = BertTokenizerFast(vocab_file=str(CLIP / "vocab.txt"))
    processor = ChineseCLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    foods = {c: name for photo in tasks["inputs"].values() for c, name in photo["menu"].items()}
    vocab = sorted(foods)
    texts = [t for c in vocab for t in (foods[c], f"一张{foods[c]}的实物照片", f"食堂餐盘里的{foods[c]}")]
    frozen_scores = {}
    with torch.inference_mode():
        encoded = model.text_model(**tokenizer(texts, padding=True, return_tensors="pt")).last_hidden_state[:, 0]
        text_output = torch.nn.functional.normalize(model.text_projection(encoded), dim=-1)
        text_out = torch.nn.functional.normalize(text_output.reshape(len(vocab), 3, -1).mean(1), dim=-1).numpy()
        text_map = dict(zip(vocab, text_out, strict=True))
        for i, (photo, row) in enumerate(tasks["inputs"].items(), 1):
            source = cutouts(row)
            values = list(source)
            images = [image for value in values for image in source[value]]
            vectors = []
            for start in range(0, len(images), 12):
                tensor = processor(images=images[start:start + 12], return_tensors="pt").pixel_values
                vectors.extend(torch.nn.functional.normalize(model.get_image_features(pixel_values=tensor), dim=-1).numpy())
            columns = sorted(row["menu"])
            similarities = np.asarray(vectors).reshape(len(values), len(FOOD_PAD), -1).transpose((1, 0, 2)) @ np.stack(
                [text_map[n] for n in columns]).T
            if not np.isfinite(similarities).all():
                raise ValueError("Invalid Chinese-CLIP model output")
            frozen_scores[photo] = {"instances": values, "food_ids": columns, "view_cosine": similarities.tolist()}
            if i % 20 == 0:
                print("Processed", i, "/", len(tasks["inputs"]), flush=True)
    write(output / "blinded_scores.json", frozen_scores)
    write(output / "score_receipt.json", {"photo_features": len(frozen_scores),
                             "score_sha256": digest(output / "blinded_scores.json"),
                             "protocol_sha256": digest(output / "protocol.json"),
                             "tasks_sha256": digest(output / "tasks.json"), "device": "cpu", "used_grams": False,
                             "read_previous_decisions": False})


def choices(item, oracle=None):
    values = np.asarray(item["view_cosine"])
    names, masks = item["food_ids"], item["instances"]
    average = values.mean(0)
    out = {"greedy": {k: int(np.argmax(average[:, k])) for k in range(len(names))},
           "joint": assignments(average), "guarded_joint": guarded(values)}
    if oracle is not None and oracle in masks:
        remainder = ([i for i, x in enumerate(masks) if x != oracle],
                     [i for i, x in enumerate(names) if int(x) not in RICE])
        out["oracle_rice_guard"] = guarded(values, remainder) if all(remainder) else {}
    else:
        out["oracle_rice_guard"] = {}
    return {arm: {names[k]: masks[v] for k, v in items.items()} for arm, items in out.items()}


def plate_scale(rows):
    lookup, observations = {}, []
    for row in rows:
        key = row["nutr"]
        features = ROOT / f"runs/chinese_portion_study_v1/features/{key}.npz"
        if not features.is_file():
            continue
        with np.load(features, allow_pickle=False) as cache:
            box = cache["plate"]
            w, h = cache["size"]
            if not str(cache["source_sha"]) == row["verified_photo_hash"] or len(box) != 4:
                continue
        with Image.open(ROOT / row["mask_path"]) as annotation:
            region = np.asarray(annotation) == row["candidate_mask_index"]
        pixels = int(region.sum())
        assert pixels == row["candidate_mask_pixels"] and region.shape == (h, w)
        plate = (box[2] - box[0]) * (box[3] - box[1]) * w * h * np.pi / 4
        area = float(pixels / plate)
        if area > 0:
            lookup[key, row["food_id"]] = area
    train = defaultdict(list)
    for row in rows:
        hit = lookup.get((row["nutr"], row["food_id"]))
        if hit and row["role"] == "train":
            train[row["food_id"]].append((row, hit))
    for row in rows:
        if row["role"] != "development":
            continue
        support = train[row["food_id"]]
        hit = lookup.get((row["nutr"], row["food_id"]))
        groups = {r["group"] for r, _ in support}
        if len(groups) < 2 or not hit:
            continue
        assert row["group"] not in groups
        grams = [r["source_weighed_g"] for r, _ in support]
        ratio = median(r["source_weighed_g"] / a for r, a in support)
        observations.append({"photo": row["nutr"], "dish": row["food_name"], "person": row["group"],
                            "grams": row["source_weighed_g"], "same_dish_median": median(grams),
                            "proportional_true_mask_area": ratio * hit, "train_people": len(groups)})
    return {"rows": observations, "people": len({row["person"] for row in observations}),
            "mae": {key: mean(abs(row[key] - row["grams"]) for row in observations)
                    for key in ("same_dish_median", "proportional_true_mask_area")} if observations else {}}


def evaluate(output):
    model_receipt = read(output / "score_receipt.json")
    tasks, matrix = (read(output / name) for name in ("tasks.json", "blinded_scores.json"))
    assert model_receipt["score_sha256"] == digest(output / "blinded_scores.json")
    assert model_receipt["tasks_sha256"] == digest(output / "tasks.json")
    assert model_receipt["protocol_sha256"] == digest(output / "protocol.json")
    # Open the independent decision key only after the model prediction file is immutable.
    both = read(DOUBLE)
    truth = {row["blind_id"]: row for row in both}
    card = {row["card"]: row for row in tasks["cards"]}
    check = list(allowed_photos({r["nutr"] for r in both}))
    by_id = {r["id"]: r for r in check}
    for row in both:
        expected, image = by_id[row["nutr"]], tasks["inputs"][row["nutr"]]
        assert row["verified_photo_hash"] == image["image_sha256"] and row["verified_mask_hash"] == image["mask_sha256"]
        assert [p["grams"] for p in expected["portions"] if p["food_id"] == row["food_id"]] == [row["source_weighed_g"]]
    records = []
    in_prior_review = {(row["photo"], str(row["food_id"])) for row in tasks["cards"]}
    for key, row in truth.items():
        item = card[key]
        candidates = choices(matrix[item["photo"]], item["oracle_rice_mask"])
        records.append({"card": key, "role": row["role"], "food_name": row["food_name"], "truth_mask": row["candidate_mask_index"],
                        "choices": {arm: choice.get(str(item["food_id"])) for arm, choice in candidates.items()}})
    # These weak edges name masks only; grams are deliberately absent until a separate review.
    backlog = []
    for photo in tasks["expansion"]:
        image = tasks["inputs"][photo]
        for food, instance in choices(matrix[photo])["guarded_joint"].items():
            if int(food) not in RICE and (photo, food) not in in_prior_review:
                backlog.append({"photo": photo, "role": image["role"], "person": image["person"], "meal": image["meal"],
                                "food_id": int(food), "name": image["menu"][food], "candidate_mask_index": instance,
                                "image_sha256": image["image_sha256"], "mask_sha256": image["mask_sha256"],
                                "provenance": "automatic proposal only; requires a blind visual confirmation"})
    partitions = {"all": records} | {role: [r for r in records if r["role"] == role] for role in PRIORITY_ROLES}
    results = {role: {arm: {"targets": len(rows), "covered": sum(r["choices"][arm] is not None for r in rows),
                              "exact": sum(r["choices"][arm] == r["truth_mask"] for r in rows)}
                      for arm in METHODS} for role, rows in partitions.items()}
    write(output / "verified_association_predictions.json", records)
    write(output / "manual_review_leads.json", backlog)
    write(output / "result.json", {
        "zero_shot_mask_naming": results, "no_manual_gram_labels_created": True,
        "expansion_weak_edges": len(backlog), "expansion_meals": len({r["meal"] for r in backlog}),
        "expansion_people": len({r["person"] for r in backlog}),
        "expansion_by_role": dict(Counter(r["role"] for r in backlog)),
        "plate_scale_true_mask_baseline": plate_scale(both), "development_covered_people_in_human_gold": 2,
        "score_receipt_sha256": digest(output / "score_receipt.json"), "human_gold_sha256": digest(DOUBLE),
        "final_opened": False, "trained": False,
    })
    print(results, "expansion", len(backlog), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "infer", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"freeze": make_tasks, "infer": infer, "evaluate": evaluate}[args.stage](args.output)
