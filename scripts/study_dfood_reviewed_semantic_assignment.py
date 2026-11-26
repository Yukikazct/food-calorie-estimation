"""Learn menu-to-instance visual prototypes from double-reviewed training regions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from torchvision.transforms import functional as TF
from transformers import ChineseCLIPModel

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
T = RUNS / "dfood_train_assignment_controls_v1"
DEV = RUNS / "dfood_reviewed_development_localization_v1"
B = RUNS / "dfood_train_reviewed_bindings_v1"
GOLD = RUNS / "dfood_development_blind_binding_v1"
OUT = RUNS / "dfood_reviewed_semantic_assignment_v1"
sys.path.insert(0, str(T))

import study as controls
from audit_dfood_mask_pseudolabels import digest, read, write
from extract_dfood_nonrice_auto_rois import CLIP, CLIP_SHA, clip_crop, plate_source
from prepare_dishseg_pilot import difference_hash
from study_dfood_nonrice_mask_portions import MAX_SCORE_DROP, one_to_one

BASE = "one_to_one_035"
MODEL = "train_visual_prototypes"
WEIGHTS = (.05, .10, .20, .40)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def training_data():
    require(digest(B / "confirmed_name_region_only.json") == read(B / "receipt.json")["confirmed_sha256"],
            "Training consensus changed")
    controls.fresh_protocol()
    src = {r["photo"]: r for r in read(T / "train_images.json")}
    labels = [{"photo": r["photo"], "food": str(r["food_id"]), "mask_index": r["source_native_mask_index"],
               "kind": "new_double_review"}
              for r in read(B / "confirmed_name_region_only.json")]
    labels += [r for r in read(T / "train_labels.json") if r["kind"] == "double_review"]
    require(len(labels) == 50 == len({(r["photo"], r["food"]) for r in labels})
            == len({(r["photo"], r["mask_index"]) for r in labels}), "Repeated dish or region reference")
    ids = sorted({r["photo"] for r in labels})
    require(len(ids) == len({src[p]["meal"] for p in ids}) == len({src[p]["component"] for p in ids}) == 23,
            "Training photo identities overlap")
    dhashes = []
    for p in ids:
        s = src[p]
        require(s["role"] == "train" and digest(ROOT / s["image_path"]) == s["image_sha256"]
                and digest(ROOT / s["mask_path"]) == s["mask_sha256"], "Source hashes or role changed")
        with Image.open(ROOT / s["image_path"]) as im:
            dh = difference_hash(im)
        require(all((dh ^ old).bit_count() > 5 for old in dhashes), "Training photos are near-duplicates")
        dhashes.append(dh)
    return {p: src[p] for p in ids}, labels


def encode(model, views):
    with torch.inference_mode():
        batch = torch.stack([TF.normalize(TF.to_tensor(im), [.48145466, .4578275, .40821073],
                                          [.26862954, .26130258, .27577711]) for im in views])
        features = model.vision_model(pixel_values=batch).pooler_output
        return normalize(model.visual_projection(features)).cpu().numpy()


def visual_features(directory, src, references, model):
    """Only training supplies references. All candidate descriptors use frozen RGB foregrounds."""
    preds, receipt = controls.proposed(directory)
    labels = defaultdict(list)
    for r in references:
        labels[r["photo"]].append(r)
    native, candidates = {}, {}
    for p, row in src.items():
        pred = preds[p]
        masks, box = controls.proposal_masks(directory, receipt, pred)
        image, _, crop, size = plate_source(row)
        require(tuple(crop) == box and list(size) == pred["image_size"], "Candidate plate grid changed")
        props = pred["proposals"]
        views = [clip_crop(image, prop, masks[prop["candidate_id"]], box) for prop in props]
        if labels[p]:
            with Image.open(ROOT / row["mask_path"]) as im, Image.open(ROOT / row["image_path"]) as rgb:
                require(im.size == rgb.size == size and im.mode == "L", "Native train region grid changed")
                rgb = rgb.convert("RGB")
                pix = np.asarray(im)
                for lab in labels[p]:
                    m = pix == lab["mask_index"]
                    ys, xs = np.nonzero(m)
                    bounds = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
                    views.append(clip_crop(rgb, {"bbox_xyxy": bounds}, m, (0, 0, *size)))
        vec = encode(model, views) if views else []
        candidates[p] = {r["candidate_id"]: x for r, x in zip(props, vec[:len(props)], strict=True)}
        native.update({(p, lab["food"]): x for lab, x in zip(labels[p], vec[len(props):], strict=True)})
    return preds, native, candidates


def prototypes(labels, native, src, excluded=None):
    # Give each person equal weight within a dish even when they contributed multiple photos.
    by_person = defaultdict(list)
    for r in labels:
        group = src[r["photo"]]["person"]
        if group != excluded:
            by_person[r["food"], group].append(native[r["photo"], r["food"]])
    means = defaultdict(list)
    for (food, group), vecs in by_person.items():
        means[food].append(np.mean(vecs, axis=0))
    return {food: center / np.linalg.norm(center) for food, vecs in means.items()
            for center in [np.mean(vecs, axis=0)]}


def assign(row, vecs, centers, weight):
    props = {}
    for r in row["proposals"]:
        i = r["candidate_id"]
        scores = {food: base + weight * float(vecs[i] @ centers[food]) if food in centers else base
                  for food, base in r["scores"].items()}
        props[i] = r | {"scores": scores}
    best = {food: max(props, key=lambda i: (props[i]["scores"][food], props[i]["detector_conf"], -i), default=None)
            for food in row["best_by_food"]}
    return one_to_one(best, props)[1]


def arm(weight):
    return f"prototype_{weight:.2f}"


def hashes(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def freeze():
    require(MAX_SCORE_DROP == .035 and digest(CLIP / "pytorch_model.bin") == CLIP_SHA, "Matcher or model changed")
    src, labels = training_data()
    paths = [Path(__file__).resolve(), T / "study.py", T / "protocol.json", T / "train_images.json",
             T / "train_labels.json", B / "confirmed_name_region_only.json", B / "receipt.json",
             T / "training_prediction/protocol.json", T / "training_prediction/predictions.json",
             T / "training_prediction/prediction_receipt.json", DEV / "protocol.json", DEV / "predictions.json",
             DEV / "prediction_receipt.json", ROOT / "scripts/study_dfood_nonrice_mask_portions.py",
             ROOT / "scripts/extract_dfood_nonrice_auto_rois.py", CLIP / "pytorch_model.bin", CLIP / "config.json"]
    OUT.mkdir(exist_ok=True)
    write(OUT / "protocol.json", {
        "source_sha256": hashes(paths), "labels": len(labels), "meals": len(src),
        "people": len({x["person"] for x in src.values()}), "weights": WEIGHTS,
        "method": "Frozen masked regional Chinese-CLIP image vectors. Each class uses a unit-norm mean of within-person means "
                  "on two-reviewed training native instances. Per-candidate score = frozen Chinese-CLIP menu score + "
                  "weight times cosine(image, same-food training prototype); zero correction if absent. Recompute original "
                  ".035 menu-wise eligibility after score adjustment and perform original full-menu one-to-one matching.",
        "selection": "Leave out all meals from each train participant, refit prototypes, rank positive weights by person-macro "
                     "hit rate at mask IoU >= .50, then total hits, then smaller weight. Separately report frozen zero-weight "
                     "incumbent. Fit the one selected challenger on all 50 train targets. Seal dev assignments before "
                     "reading the frozen 46-item dev region reference. No weight labels or final records used.",
        "limitations": "The class-agnostic proposal network previously used some training photos. Leave-one-person-out "
                       "applies to semantic learning, not to fitting this frozen proposal generator. Development is reused."})


def select():
    plan = read(OUT / "protocol.json")
    require(all(digest(ROOT / path) == sh for path, sh in plan["source_sha256"].items()), "Source or protocol changed")
    torch.set_num_threads(4)
    model = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).eval()
    src, labels = training_data()
    pred, native, cands = visual_features(T / "training_prediction", src, labels, model)
    people = sorted({r["person"] for r in src.values()})
    folds = {person: prototypes(labels, native, src, person) for person in people}
    match = {}
    for p, r in src.items():
        centers = folds[r["person"]]
        match[p] = {BASE: controls.assign(pred[p], {}, BASE)}
        for w in WEIGHTS:
            match[p][arm(w)] = assign(pred[p], cands[p], centers, w)
    scores = controls.score_labels(T / "training_prediction", src, labels, match)
    for r in scores:
        r["has_cross_person_prototype"] = r["food"] in folds[r["person"]]
    train = {k: controls.summary(scores, k) for k in (BASE, *(arm(w) for w in WEIGHTS))}
    best = min(WEIGHTS, key=lambda w: (-train[arm(w)]["person_macro_hit"],
                                      -train[arm(w)]["outcomes"].get("hit", 0), w))
    lock = OUT / "selection.json"
    write(lock, {"protocol_sha256": digest(OUT / "protocol.json"), "weight": best, "training_oof": train,
                 "cross_person_target_coverage": sum(r["has_cross_person_prototype"] for r in scores),
                 "unique_dishes": len({r["food"] for r in scores}), "prior_review_rows": 9, "new_review_rows": 41,
                 "scores": scores, "development_reference_accessed": False})
    centers = prototypes(labels, native, src)
    allowed = {r["photo"]: r for r in read(DEV / "protocol.json")["inputs"]}
    dev_pred, empty, dev_vecs = visual_features(DEV, allowed, [], model)
    require(not empty and not (allowed.keys() & src.keys()), "Development used shared photos or native masks")
    assignments = {p: {BASE: controls.assign(dev_pred[p], {}, BASE),
                       MODEL: assign(dev_pred[p], dev_vecs[p], centers, best)} for p in allowed}
    write(OUT / "locked_development_assignments.json", assignments)
    write(OUT / "prediction_receipt.json", {
        "known_train_dishes": sorted(centers, key=int), "protocol_sha256": digest(OUT / "protocol.json"),
        "selection_sha256": digest(lock), "assignments_sha256": digest(OUT / "locked_development_assignments.json"),
        "development_proposal_sha256": digest(DEV / "predictions.json"),
        "development_review_or_grams_read_in_selection_or_prediction": False})
    print("Chosen train-only weight", best, train, flush=True)


def score():
    params = read(OUT / "prediction_receipt.json")
    require(all(digest(p) == params[key] for p, key in (
        (OUT/"selection.json", "selection_sha256"), (OUT/"locked_development_assignments.json", "assignments_sha256"),
        (OUT/"protocol.json", "protocol_sha256"), (DEV/"predictions.json", "development_proposal_sha256"))),
        "Sealed training selection or development predictions changed")
    gold = GOLD / "reconciliation/confirmed_name_region_only.json"
    src = {r["nutr"]: r for r in read(GOLD / "private/native_assets.json")}
    require(digest(gold) == read(GOLD / "reconciliation/receipt.json")["confirmed_sha256"], "Dev consensus changed")
    truth = read(gold)
    require(len(truth) == 46 and all(r["role"] == "development" for r in truth), "Wrong development cohort")
    labels = [{"photo": r["photo"], "food": str(r["food_id"]), "mask_index": r["source_native_mask_index"],
               "kind": "development"} for r in truth]
    scores = controls.score_labels(DEV, src, labels, read(OUT / "locked_development_assignments.json"))
    for r in scores:
        r["has_train_prototype"] = r["food"] in params["known_train_dishes"]
    report = {k: controls.summary(scores, k) for k in (BASE, MODEL)}
    require(report[BASE]["outcomes"] == {"hit": 35, "wrong_region": 7, "proposal_miss": 3, "unassigned": 1},
            "Original same-denominator comparator did not reproduce")
    covered = {str(known): {k: controls.summary([r for r in scores if r["has_train_prototype"] == known], k)
                            for k in (BASE, MODEL)} for known in (True, False)}
    write(OUT / "result.json", {
        "prediction_receipt_sha256": digest(OUT / "prediction_receipt.json"), "reference_sha256": digest(gold),
        "source": "Frozen repeated-development double-reviewed region-only labels",
        "targets": len(scores), "people": len({r["person"] for r in scores}),
        "meals": len({r["meal"] for r in truth}),
        "same_target_summary": report, "by_prototype_availability": covered,
        "paired_transitions": dict(Counter((r["status"][BASE] + " -> " + r["status"][MODEL]) for r in scores)),
        "unassigned_including_proposal_misses": {k: sum(r["chosen"][k] is None for r in scores) for k in (BASE, MODEL)},
        "median_iou": {k: float(np.median([r["iou"][k] for r in scores])) for k in (BASE, MODEL)},
        "scores": scores})
    print(report, covered, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "select", "score"))
    {"freeze": freeze, "select": select, "score": score}[parser.parse_args().phase]()
