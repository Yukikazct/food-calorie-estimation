"""Evaluate and replay a fixed DFood-TJ ensemble using the three CUDA study checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

import study_dfood_gpu_capacity as capacity
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo

from foodcal.chinese_portions import PlateLocator, plate_box
from foodcal.dino_patch_features import encode_single_rgb_batch
from foodcal.public_dfood_preview import NUTRITION_SOURCE, ellipse_view, read_photo, redact_scale, reference_masses


ROOT = capacity.ROOT
DATA = capacity.DATA
SEEDS = (26112615, 26112616, 26112617)
CAPACITY_RUNS = (
    ROOT / "runs/dfood_gpu_capacity_20261209",
    ROOT / "runs/dfood_gpu_capacity_20261209_seed26112616",
    ROOT / "runs/dfood_gpu_capacity_20261209_seed26112617",
)
GALLERY = ROOT / "runs/dfood_energy_public_676/gallery.npz"
ROLES = ("development", "calibration")
PLATE_DETECTOR = ROOT / "models/grounding-dino-tiny"
REGRESSION_MIN_PEOPLE = 8
REGRESSION_PENALTY = .10
REGRESSION_SHARE = .50
RULES = {
    "incumbent_small": ("small", .50, False),
    "base_single": ("first", .50, False),
    "base_ensemble": ("ensemble", .50, False),
    "base_ensemble_recall": ("ensemble", .45, False),
    "base_ensemble_regression": ("ensemble", .50, True),
}
CANDIDATES = tuple(RULES)[2:]


def load_sources():
    """Check that all input checkpoints share the published split and crop protocol."""
    paths = (
        Path(__file__).resolve(), Path(capacity.__file__).resolve(),
        DATA / "manifest.json", DATA / "train_truth.json", DATA / "evaluation_truth.json",
        DATA / "menu.json", GALLERY, GALLERY.parent / "model.json",
        capacity.CROPS / "receipt.json", capacity.INCUMBENT / "predictions.json",
        capacity.INCUMBENT / "prediction_lock.json", capacity.MASSES / "full_menu_grams.json",
        capacity.MASSES / "prediction_lock.json", ROOT / "foodcal/dfood_set.py",
        ROOT / "foodcal/dino_patch_features.py", ROOT / "foodcal/public_dfood_preview.py",
        ROOT / "foodcal/chinese_portions.py", PLATE_DETECTOR / "provenance.json",
    )
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    capacity.encoder_assets()
    base_gallery_spec = read(GALLERY.parent / "model.json")
    if digest(GALLERY) != base_gallery_spec["assets_sha256"][GALLERY.name]:
        raise ValueError("The published Small gallery changed")
    for seed, directory in zip(SEEDS, CAPACITY_RUNS, strict=True):
        protocol = read(directory / "protocol.json")
        receipt = read(directory / "training.json")
        lock = read(directory / "prediction_lock.json")
        if (protocol["seed"] != seed or protocol["threshold"] != .50
                or protocol["counts_by_role"] != {"train": 418, "development": 89, "calibration": 69}
                or protocol["base_upstream"] != capacity.BASE_SOURCE
                or digest(directory / "training.json") != lock["training_sha256"]
                or digest(directory / "predictions.json") != lock["sha256"]):
            raise ValueError(f"Invalid CUDA model source: {directory}")
        for path, expected in protocol["source_sha256"].items():
            source = ROOT / path.replace("\\", "/")
            if source == Path(capacity.__file__).resolve() and digest(source) != expected:
                source = directory / source.name
                hashes[source.relative_to(ROOT).as_posix()] = digest(source)
            if digest(source) != expected:
                raise ValueError(f"Original CUDA source changed: {path}")
        for size in ("small", "base"):
            for kind in ("region", "set"):
                path = directory / f"{size}-{kind}.safetensors"
                if digest(path) != receipt[size]["head_sha256"][kind]:
                    raise ValueError(f"Frozen head changed: {path}")
                hashes[path.relative_to(ROOT).as_posix()] = digest(path)
        for filename in ("protocol.json", "training.json", "prediction_lock.json", "predictions.json"):
            path = directory / filename
            hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    return base_gallery_spec["codes"], hashes


def load_heads(size, directory, classes):
    width = 384 if size == "small" else 768
    models = {kind: capacity.head_model(kind, classes, width) for kind in ("region", "set")}
    for kind, model in models.items():
        model.load_state_dict(load_file(str(directory / f"{size}-{kind}.safetensors")))
        model.eval()
    return models


def base_scores(crops, classes):
    tokens, _, _ = capacity.extract(capacity.DINO_BASE, crops, None)
    per_seed = np.stack([capacity.menu_scores(load_heads("base", directory, classes), tokens)
                         for directory in CAPACITY_RUNS])
    return per_seed[0], per_seed.mean(axis=0)


def fit_mass_model(vectors, grams, people):
    """Fit participant-balanced ridge models for the log weight of each measured dish."""
    dimension = vectors.shape[1]
    coefficients = np.zeros((dimension, grams.shape[1]), dtype=np.float64)
    intercepts = np.zeros(grams.shape[1], dtype=np.float64)
    support = np.zeros(grams.shape[1], dtype=bool)
    for column in range(grams.shape[1]):
        observed = grams[:, column] > 0
        participants, counts = np.unique(people[observed], return_counts=True)
        if len(participants) < REGRESSION_MIN_PEOPLE:
            continue
        weights = 1 / counts[np.searchsorted(participants, people[observed])]
        weights /= weights.mean()
        x, y = vectors[observed].astype(np.float64), np.log(grams[observed, column].astype(np.float64))
        x_mean = np.average(x, axis=0, weights=weights)
        y_mean = np.average(y, weights=weights)
        centered = (x - x_mean) * np.sqrt(weights)[:, None]
        residual = (y - y_mean) * np.sqrt(weights)
        kernel = centered @ centered.T + REGRESSION_PENALTY * np.eye(len(y))
        weight = centered.T @ np.linalg.solve(kernel, residual)
        coefficients[:, column] = weight
        intercepts[column] = y_mean - x_mean @ weight
        support[column] = True
    return coefficients, intercepts, support


def adjusted_masses(stock, vectors, model):
    coefficients, intercepts, support = model
    combined = stock.copy()
    estimate = np.exp(np.clip(vectors @ coefficients[:, support] + intercepts[support], 0., np.log(5000.)))
    combined[:, support] = (1 - REGRESSION_SHARE) * stock[:, support] + REGRESSION_SHARE * estimate
    return combined


def proposals(codes, scores, masses, threshold):
    return [{"food_id": codes[i], "estimated_g": float(masses[i]), "score": float(scores[i])}
            for i in np.argsort(-scores, kind="stable") if scores[i] >= threshold and masses[i] > 0]


def compare(output):
    """Read weighed answers only after all evaluation forecasts have been locked."""
    forecasts_path = output / "predictions.json"
    lock = read(output / "prediction_lock.json")
    if digest(forecasts_path) != lock["predictions_sha256"]:
        raise ValueError("The evaluation prediction lock changed")
    rows = read(forecasts_path)
    truth, density, truth_sha = weighed_references(
        {"truth": str(DATA / "evaluation_truth.json")}, rows, read(DATA / "menu.json")
    )
    for row in rows:
        row["errors"] = {arm: evaluate_photo(truth[row["photo"]], items, density)
                         for arm, items in row["proposals"].items()}
    with (output / "per_meal.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("role", "photo", "person", "arm", *COLUMNS))
        writer.writeheader()
        for row in rows:
            for arm, values in row["errors"].items():
                writer.writerow({key: row[key] for key in ("role", "photo", "person")} | {"arm": arm} | values)
    summaries = {}
    for role in ROLES:
        summaries[role] = {}
        for arm in tuple(RULES)[1:]:
            paired = [{"person": row["person"], "errors": {
                "baseline": row["errors"]["incumbent_small"], "energy_weighted": row["errors"][arm]
            }} for row in rows if row["role"] == role]
            summary = summarize_cohort(paired)
            candidate = summary["metrics"].pop("energy_weighted")
            summary["metrics"][arm] = candidate
            summary["gate"]["no_extra_misses"] = candidate["missed"] <= summary["metrics"]["baseline"]["missed"]
            summary["eligible"] = all(summary["gate"].values())
            summaries[role][arm] = summary
    eligible = [name for name in CANDIDATES if summaries["development"][name]["eligible"]]
    chosen = min(eligible, key=lambda name: (
        summaries["development"][name]["metrics"][name]["meal_mae_kcal"], CANDIDATES.index(name)
    )) if eligible else None
    passed = bool(chosen and summaries["calibration"][chosen]["eligible"])
    write_new(output / "metrics.json", {"cohorts": summaries, "truth_sha256": truth_sha})
    selection = {
        "development_choice": chosen, "calibration_passed": passed,
        "selected": chosen if passed else "incumbent_small",
        "protocol_sha256": digest(output / "protocol.json"),
        "prediction_lock_sha256": digest(output / "prediction_lock.json"),
        "metrics_sha256": digest(output / "metrics.json"),
        "mass_model_sha256": digest(output / "mass_model.npz"),
    }
    write_new(output / "selection.json", selection)
    print(json.dumps(selection, ensure_ascii=False), flush=True)


def evaluate(output):
    codes, hashes = load_sources()
    cohorts = capacity.original.load_dataset(DATA)
    train = cohorts["train"]
    rows = [row for role in ROLES for row in cohorts[role]]
    old_masses, incumbent = capacity.existing_masses(rows, codes)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "purpose": "Test equal score weighting of existing Base seeds and participant-balanced log-gram ridge.",
        "protocol": "Fit mass ridge on training only. Rank eligible variants on development only by meal kcal MAE "
                    "and predeclared arm order. Confirm that one choice on calibration before replaying new photos.",
        "gates": "Against the frozen ellipse incumbent on each cohort, lower kcal MAE with no increase in "
                 "inclusive mass error or missed dishes. Use the incumbent if calibration rejects the choice.",
        "counts": {"train": 418, "development": 89, "calibration": 69},
        "seeds": SEEDS, "rules": RULES,
        "ridge": {"min_people": REGRESSION_MIN_PEOPLE, "penalty": REGRESSION_PENALTY, "share": REGRESSION_SHARE},
        "source_sha256": hashes,
    })
    boxes, _ = capacity.source_boxes(cohorts)
    row_names = list(RULES)
    crops, _ = capacity.prepare_views(rows, boxes)
    first, mean = base_scores(crops, len(codes))
    vectors = capacity.original.encode(rows, "cpu")[-1].numpy()
    train_codes, train_grams = capacity.original.load_training_truth(DATA, train)
    with np.load(GALLERY, allow_pickle=False) as gallery:
        people = np.asarray([row["group"] for row in train])
        if (train_codes != codes or not np.array_equal(train_grams, gallery["grams"])
                or not np.array_equal(people, gallery["people"])
                or set(gallery["people"]) & {row["group"] for row in rows}):
            raise ValueError("The training gallery does not match the frozen cohorts")
        model = fit_mass_model(gallery["vectors"], gallery["grams"], people)
        reestimated = np.stack([reference_masses(query, gallery["vectors"], gallery["grams"], people)
                               for query in vectors])
    if not np.array_equal(reestimated, old_masses):
        raise ValueError("Inference does not reproduce the frozen Small mass estimates")
    np.savez_compressed(output / "mass_model.npz", coefficients=model[0], intercepts=model[1], support=model[2])
    adjusted = adjusted_masses(old_masses, vectors, model)
    prior_base = {row["photo"]: row["proposals"]["base_small"]
                  for row in read(CAPACITY_RUNS[0] / "predictions.json")}
    records = []
    for i, row in enumerate(rows):
        all_proposals = {"incumbent_small": incumbent[row["photo"]]["proposals"]["plate_crop"]}
        for arm in row_names[1:]:
            model_type, threshold, use_adjusted = RULES[arm]
            score = first[i] if model_type == "first" else mean[i]
            mass = adjusted[i] if use_adjusted else old_masses[i]
            all_proposals[arm] = proposals(codes, score, mass, threshold)
        base = [{k: item[k] for k in ("food_id", "estimated_g")} for item in all_proposals["base_single"]]
        if base != prior_base[row["photo"]]:
            raise ValueError(f"The first Base checkpoint did not reproduce photo {row['photo']}")
        records.append({key: row[key] for key in ("photo", "meal", "role", "image_sha256")}
                       | {"person": row["group"], "proposals": all_proposals})
    write_new(output / "predictions.json", records)
    write_new(output / "prediction_lock.json", {
        "predictions_sha256": digest(output / "predictions.json"),
        "protocol_sha256": digest(output / "protocol.json"),
        "mass_model_sha256": digest(output / "mass_model.npz"),
    })
    compare(output)


def sealed(run):
    selection = read(run / "selection.json")
    for key, name in (("protocol_sha256", "protocol.json"), ("prediction_lock_sha256", "prediction_lock.json"),
                      ("metrics_sha256", "metrics.json"), ("mass_model_sha256", "mass_model.npz")):
        if digest(run / name) != selection[key]:
            raise ValueError(f"The frozen candidate {name} changed")
    codes, hashes = load_sources()
    if hashes != read(run / "protocol.json")["source_sha256"] or selection["selected"] not in RULES:
        raise ValueError("Frozen inference sources or selection changed")
    return codes, selection


@torch.inference_mode()
def predict(run, photos, output, include_controls):
    codes, selection = sealed(run)
    locator = PlateLocator(model_dir=PLATE_DETECTOR, device="cpu")
    rows, crop_tensors, full_images = [], [], []
    for photo in photos:
        try:
            image, sha = read_photo(photo)
        except (OSError, ValueError) as error:
            rows.append({"image_path": str(photo), "error": str(error)})
            continue
        box = plate_box(image, locator)
        view = ellipse_view(image, box) if box is not None else image
        crop_tensors.append(capacity.letterbox_tensor(redact_scale(view)))
        full_images.append(redact_scale(image))
        rows.append({"image_path": str(photo), "image_sha256": sha, "plate_box": box})
    if crop_tensors:
        crops = torch.stack(crop_tensors)
        cpu_encoder = capacity.original.verified_encoder("cpu")
        vectors = np.concatenate([encode_single_rgb_batch(full_images[i:i+8], cpu_encoder, "cpu")[:, 0]
                                  for i in range(0, len(full_images), 8)]).astype(np.float32)
        with np.load(GALLERY, allow_pickle=False) as gallery:
            stock = np.stack([reference_masses(vector, gallery["vectors"], gallery["grams"], gallery["people"])
                              for vector in vectors])
        with np.load(run / "mass_model.npz", allow_pickle=False) as file:
            adjusted = adjusted_masses(stock, vectors, (file["coefficients"], file["intercepts"], file["support"]))
        arms = {"selected": selection["selected"]}
        if include_controls:
            arms |= {"incumbent_small": "incumbent_small", "base_single": "base_single"}
            if selection["development_choice"] and not selection["calibration_passed"]:
                arms["development_only_candidate"] = selection["development_choice"]
        model_types = {RULES[name][0] for name in arms.values()}
        scores = {}
        if "small" in model_types:
            tokens, _, _ = capacity.extract(capacity.original.ENCODER, crops, None)
            scores["small"] = capacity.menu_scores(load_heads("small", CAPACITY_RUNS[0], len(codes)), tokens)
        if model_types & {"first", "ensemble"}:
            scores["first"], scores["ensemble"] = base_scores(crops, len(codes))
        menu = {row["id"]: row for row in read(DATA / "menu.json")}
        for i, row in enumerate(row for row in rows if "error" not in row):
            row["predictions"] = {}
            for name, arm in arms.items():
                model_type, threshold, use_adjusted = RULES[arm]
                masses = adjusted if use_adjusted else stock
                items = proposals(codes, scores[model_type][i], masses[i], threshold)
                for item in items:
                    entry = menu[item["food_id"]]
                    density = entry["kcal_per_100g"]
                    item.update(name=entry["name"], name_en=entry["name_en"], kcal_per_100g_reference=density,
                                estimated_kcal=item["estimated_g"] * density / 100)
                row["predictions"][name] = {
                    "arm": arm, "candidates": items,
                    "candidate_sum_kcal": sum(item["estimated_kcal"] for item in items) if items else None,
                }
    payload = {
        "scope": "DFood-TJ Chinese dish vocabulary and recipe reference; photo estimates require confirmation.",
        "nutrition_source": NUTRITION_SOURCE, "confirmation_required": True,
        "selection_sha256": digest(run / "selection.json"), "selected": selection["selected"], "rows": rows,
    }
    if output:
        write_new(output, payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("evaluate")
    experiment.add_argument("--output", type=Path, required=True)
    inference = commands.add_parser("predict")
    inference.add_argument("--run", type=Path, required=True)
    inference.add_argument("--output", type=Path)
    inference.add_argument("--include-controls", action="store_true")
    inference.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Load the project's CUDA PyTorch runtime before running this study")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.command == "evaluate":
        evaluate(args.output.resolve())
    else:
        predict(args.run.resolve(), args.photos, args.output, args.include_controls)


if __name__ == "__main__":
    main()
