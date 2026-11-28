"""Replay the frozen DFood plate guard on licensed public external photos."""

import argparse
from pathlib import Path
from statistics import mean

from prepare_named_rgb_mass import ROOT, digest, read, write_new
from study_dfood_plate_domain import GALLERY, MENU, OUTPUT, gallery, similarities


REGIONAL = ROOT / "data/processed/regional_dishes_commons_v2/photos.json"
REGIONAL_LABELS = ROOT / "runs/regional_dishes_v2/prospective.json"
RICE = ROOT / "data/processed/lefood_rice_pairs_v1/photos.json"
RICE_LABELS = RICE.with_name("answer_key.json")
SOURCES = {
    REGIONAL: "037e8a95d0db2cee22eef56d4080415765dff331f362f0207be25c0c351c0c11",
    REGIONAL_LABELS: "86b51d7e2f86d3ea2ec8e77a865f81a6355990d2ca3111ced02c77a81169f34b",
    RICE: "10cedf6a30373c4326166e4befabfb6948084b051c6d3961d5a0ff06ffaeef89",
    RICE_LABELS: "2ed4e3a86020ee8f82fe30296196ef8e543f417fba970c9e2d65cc05fe3e54bb",
}
NEGATIVE_TYPES = {"Cheesecakes", "Coffee cups", "Hamburgers", "Pizza Margherita"}
EXACT_TARGETS = {"回锅肉", "春卷", "糖醋排骨", "西红柿炒鸡蛋"}
ROLE_COUNTS = {"commons_negative": 21, "commons_weak_target": 6, "lefood_rice": 78}


def verify_sources():
    for path, expected in SOURCES.items():
        if digest(path) != expected:
            raise ValueError(f"Audited external source changed: {path}")


def build_manifest(include_rice):
    """Use the source labels only to identify the predeclared cohorts."""
    verify_sources()
    prospective = {r["page"]: r for r in read(REGIONAL) if r["split"] == "prospective"}
    labels = {r["page"]: r for r in read(REGIONAL_LABELS)["photos"]}
    if len(prospective) != 104 or prospective.keys() != labels.keys():
        raise ValueError("Regional prospective identities changed")
    manifest, answers = [], {}
    for page, row in sorted(prospective.items()):
        label = labels[page]
        control = label["control"]
        target = label["dish"]
        if control in NEGATIVE_TYPES:
            role = "commons_negative"
        elif control == "Steamed rice":
            role, target = "commons_weak_target", "米饭"
        elif control is None and target in EXACT_TARGETS:
            role = "commons_weak_target"
        else:
            continue
        photo = f"commons:{page}"
        manifest.append({
            "role": role, "photo": photo, "group": row["artist_group"],
            **{k: row[k] for k in ("path", "sha256", "source_url", "license", "license_url", "artist")},
        })
        answers[photo] = {"target": target, "subject": control or target}
    if include_rice:
        for key, row in sorted(read(RICE).items()):
            served = row["served"]
            manifest.append({
                "role": "lefood_rice", "photo": f"lefood:{key}", "group": row["physical_pair_group"],
                "path": served["image_path"], "sha256": served["image_sha256"],
                "source_url": "https://doi.org/10.17632/cchsk79jkt.1", "license": "CC BY 4.0",
            })
    for role, expected in ROLE_COUNTS.items():
        if role == "lefood_rice" and not include_rice:
            continue
        if sum(row["role"] == role for row in manifest) != expected:
            raise ValueError(f"Frozen {role} denominator changed")
    return manifest, answers


def predict(output, selection_path, include_rice):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    import torch

    from infer_dfood_set_prediction import OUTPUT as SET_MODEL, PlateFeatures
    from predict_dfood_web_preview import preview_rows
    from study_dfood_set_prediction import load_models

    selection = read(selection_path)
    guard_code = ROOT / "scripts/study_dfood_plate_domain.py"
    if digest(GALLERY) != selection["gallery_sha256"] or digest(guard_code) != selection["code_sha256"]:
        raise ValueError("Frozen domain selection inputs differ")
    manifest, _ = build_manifest(include_rice)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    bank, people = gallery()
    with np.load(GALLERY, allow_pickle=False) as packed:
        codes, masses = packed["codes"], packed["grams"]
    spec, net, base, blend, confidence = load_models(SET_MODEL)
    if codes.tolist() != spec["codes"]:
        raise ValueError("Baseline label order changed")
    menu = {r["id"]: r for r in read(MENU)}
    features = PlateFeatures()
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "manifest.json", manifest)
    protocol = {
        "scope": "External domain guard only. Public photo sources are not used for fitting, training or reselecting the guard.",
        "commons_negative": "Measure suggestions on clearly out-of-menu primary subjects. Source tags are not exhaustive component labels.",
        "commons_weak_target": "Evaluate one source-named target; unannotated co-occurring foods cannot be scored.",
        "lefood_rice": "One weighed served white rice plate per public source pair, no leftover image, fixed tripod geometry, no participant IDs.",
        "selection_sha256": digest(selection_path), "guard_threshold": selection["threshold"],
        "code_sha256": digest(Path(__file__)), "gallery_sha256": digest(GALLERY),
        "source_sha256": {str(p.relative_to(ROOT)): h for p, h in SOURCES.items()},
        "baseline_model_sha256": digest(SET_MODEL / "model.json"),
    }
    write_new(output / "protocol.json", protocol)
    predictions = []
    for index, row in enumerate(manifest, start=1):
        path = ROOT / row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Photo checksum changed: {row['photo']}")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        extracted = features.extract(image)
        score = None
        dishes = []
        if extracted is not None:
            _, regions, mask, whole = extracted
            with torch.inference_mode():
                probabilities = blend * net.probabilities(regions, mask, whole) + (1 - blend) * base(regions, mask, whole).sigmoid()
            vector = whole[0].numpy()
            rank = np.argsort(-(vector @ bank.T), kind="stable")
            dishes = preview_rows(codes, probabilities[0].numpy(), confidence, rank, masses, people, menu, False)["candidates"]
            score = similarities(vector, bank, people)
        accepted = score is not None and score >= selection["threshold"]
        predictions.append({
            **{k: row[k] for k in ("photo", "group", "role", "sha256")},
            "located": extracted is not None, "similarity": score, "guard_accept": accepted,
            "baseline": dishes, "guard": dishes if accepted else [],
        })
        if index % 10 == 0 or index == len(manifest):
            print(f"Replayed {index}/{len(manifest)} public photos ({row['role']})", flush=True)
    write_new(output / "predictions.json", predictions)
    freeze(output, "prediction_lock.json", ("protocol.json", "manifest.json", "predictions.json"))


def freeze(output, lock, filenames):
    write_new(output / lock, {name: digest(output / name) for name in filenames})


def score(output):
    verify_sources()
    for name, expected in read(output / "prediction_lock.json").items():
        if digest(output / name) != expected:
            raise ValueError(f"External prediction lock broken: {name}")
    rows = read(output / "predictions.json")
    expected_manifest, answers = build_manifest(any(r["role"] == "lefood_rice" for r in rows))
    if expected_manifest != read(output / "manifest.json"):
        raise ValueError("Scoring cohort differs from public manifest")
    if [r["photo"] for r in rows] != [row["photo"] for row in expected_manifest]:
        raise ValueError("Prediction photos differ from public manifest")
    if any(r["role"] == "lefood_rice" for r in rows):
        answer_key = read(RICE_LABELS)
        for row in (r for r in rows if r["role"] == "lefood_rice"):
            value = answer_key[row["photo"].split(":", 1)[1]]
            if value["served_sha256"] != row["sha256"] or value["source_name"] != "Nasi":
                raise ValueError("LeFood scored row differs from the photographed serving")
            answers[row["photo"]] = {"target": "米饭", "weighed_g": value["served_weight_g"]}
    details = [{**r, **answers[r["photo"]]} for r in rows]
    report = {}
    for role in dict.fromkeys(row["role"] for row in rows):
        members = [r for r in details if r["role"] == role]
        metrics = {
            "photos": len(members), "capture_groups": len({r["group"] for r in members}),
            "located": sum(r["located"] for r in members),
            "guard_accept": sum(r["guard_accept"] for r in members),
        }
        for arm in ("baseline", "guard"):
            rows_with_target = [
                (r, item) for r in members for item in r[arm] if item["name"] == r["target"]
            ]
            results = {
                "photos_with_suggestions": sum(bool(r[arm]) for r in members),
                "suggested_items": sum(len(r[arm]) for r in members),
            }
            if role != "commons_negative":
                results["named_target_hits"] = len(rows_with_target)
            if role == "lefood_rice":
                errors = [abs(r["weighed_g"] - item["estimated_g"]) for r, item in rows_with_target]
                seen = {r["photo"] for r, _ in rows_with_target}
                if len(seen) != len(rows_with_target):
                    raise ValueError("Duplicate rice prediction on a single serving")
                errors_including_misses = errors + [r["weighed_g"] for r in members if r["photo"] not in seen]
                results.update({
                    "other_suggestions": results["suggested_items"] - len(seen),
                    "rice_mae_g_if_present": mean(errors) if errors else None,
                    "rice_mae_g_miss_as_zero": mean(errors_including_misses),
                })
            metrics[arm] = results
        report[role] = metrics
    write_new(output / "scored_rows.json", details)
    write_new(output / "metrics.json", report)
    freeze(output, "score_lock.json", ("prediction_lock.json", "scored_rows.json", "metrics.json"))
    for role, metrics in report.items():
        print(role, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT / "external")
    parser.add_argument("--selection", type=Path, default=OUTPUT / "selection.json")
    parser.add_argument("--commons-only", action="store_true")
    args = parser.parse_args()
    if args.phase == "predict":
        predict(args.output, args.selection, not args.commons_only)
    else:
        score(args.output)
