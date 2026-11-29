"""Train and evaluate an energy-weighted DFood dish head on the original study assets."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.dfood_set import energy_loss_weights, error_by_dish, ranked_errors, set_loss
from score_dfood_energy_loss import (
    MENU, PHASES, digest, read, score_predictions, seal_predictions, utc, write_new as put,
)


OUTPUT = ROOT / "runs/dfood_energy_loss_v1"
BASELINE = ROOT / "runs/dfood_set_prediction_v1"
INCUMBENT = ROOT / "runs/dfood_region_bag_cli_v1"
GALLERY = INCUMBENT / "references.npz"
SINGLE = ROOT / "runs/dfood_single_dish_views_v1"
AUXILIARY = ROOT / "runs/dfood_singleton_supervision_v1"
COHORTS = PHASES["development"]
SETTINGS = ("four_hidden_exemplars", 56, .5, .5)


def inputs():
    return (
        Path(__file__), ROOT / "foodcal/dfood_set.py", ROOT / "scripts/study_dfood_set_prediction.py",
        MENU, BASELINE / "model.json", BASELINE / "head.safetensors", BASELINE / "both_locked.json",
        *(BASELINE / role / "predictions.json" for role in COHORTS),
        INCUMBENT / "head.safetensors", GALLERY,
        SINGLE / "crop_receipt.json", AUXILIARY / "train_pairs.json",
        ROOT / "runs/dfood_region_bags_calibration_v1/freeze.json",
    )


def train_weighted_head(config, rows, fit, tensors, native, extra, epochs, weights):
    # Keep the historically sealed training script byte-for-byte for old studies.
    from study_dfood_set_prediction import CONFIGS, SEED, SetDishHead, exemplars

    regions, mask, whole, labels = tensors
    targets = [np.flatnonzero(row) for row in labels.numpy()]
    people = Counter(rows[i]["group"] for i in fit)
    sampling = np.asarray([1. / people[rows[i]["group"]] for i in fit])
    sampling /= sampling.sum()
    sources = exemplars(config, rows, fit, tensors, native, extra)
    sampler = np.random.default_rng(SEED)
    auxiliary_sampler = np.random.default_rng(SEED + 10)
    torch.manual_seed(SEED)
    model = SetDishHead(labels.shape[1], CONFIGS[config][0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.025)

    def auxiliary_loss():
        indices = [auxiliary_sampler.choice(len(vec), size=64 // len(sources)) for vec, _ in sources]
        features = torch.cat([vec[idx] for (vec, _), idx in zip(sources, indices, strict=True)])
        answers = torch.cat([lab[idx] for (_, lab), idx in zip(sources, indices, strict=True)])
        return F.cross_entropy(model.category(features * 15), answers)

    for _ in range(32):
        optimizer.zero_grad(set_to_none=True)
        auxiliary_loss().backward()
        optimizer.step()
    for _ in range(epochs):
        for start in range(0, len(fit), 40):
            batch = sampler.choice(fit, size=min(40, len(fit) - start), replace=True, p=sampling)
            logits, valid = model(regions[batch], mask[batch], whole[batch])
            loss = set_loss(logits, valid, [targets[i] for i in batch], weights) + .30 * auxiliary_loss()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def fit(output):
    directory = output / "energy_weighted"
    if directory.exists():
        raise ValueError(f"Choose a new historical output directory: {directory}")
    paths = inputs()
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Restore historical study assets or run the public-data comparison. "
                                "Missing: " + ", ".join(missing))
    from study_dfood_set_prediction import data, run_fold, single_data, train_head
    from study_named_rgb_mass import priors, retrieval

    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    existing = read(BASELINE / "model.json")
    if tuple(existing["settings"]) != SETTINGS:
        raise ValueError("The historical baseline settings differ from the planned control")
    torch.set_num_threads(2)
    train, dev, codes, grams, whole, folds, tensors, native = data()
    if list(codes) != existing["codes"] or len(folds) != 4:
        raise ValueError("Historical training labels or participant folds differ")
    labels = {row["id"]: row["kcal_per_100g"] for row in read(MENU)}
    density = np.asarray([labels[code] for code in codes], dtype=np.float64)
    extra = (*single_data(codes), read(AUXILIARY / "train_pairs.json"))
    config, epoch, share, threshold = SETTINGS
    diagnostics = np.zeros((len(codes), 4), dtype=np.float64)
    fold_reports = []
    for held in folds:
        fitting = np.asarray([i for i, row in enumerate(train) if row["validation_group"] not in held])
        check = np.asarray([i for i, row in enumerate(train) if row["validation_group"] in held])
        if {train[i]["group"] for i in fitting} & {train[i]["group"] for i in check}:
            raise ValueError("Participant crossed a training fold")
        weights = energy_loss_weights(grams[fitting], density)
        base = run_fold(train, fitting, check, tensors, native, True, [36])[36]
        masses = retrieval(whole[:, None], grams, train + dev, fitting, check, priors(grams, fitting))["nearest_9"]
        report = {}
        original, _ = train_head(config, train, fitting, check, tensors, native, extra, [epoch])
        candidate = train_weighted_head(config, train, fitting, tensors, native, extra, epoch, weights)
        with torch.inference_mode():
            weighted = candidate.probabilities(*(tensor[check] for tensor in tensors[:3])).numpy()
        weighted[:, ~tensors[3][fitting].any(dim=0).numpy().astype(bool)] = 0.
        for arm, probabilities in (("baseline", original[epoch]), ("energy_weighted", weighted)):
            scores = base * (1 - share) + probabilities * share
            predicted = masses * (scores >= threshold)
            actual = grams[check]
            delta = (predicted - actual).astype(np.float64)
            if arm == "baseline":
                diagnostics += error_by_dish(predicted, actual, density)
            report[arm] = {
                "inclusive_g_per_portion": float(np.abs(delta).sum() / (actual > 0).sum()),
                "meal_mae_kcal": float(np.abs(delta @ (density / 100)).mean()),
            }
        fold_reports.append({"meals": len(check), "class_weights": weights.tolist(), "metrics": report})
        print(f"Completed fitting fold {len(fold_reports)}/{len(folds)}", flush=True)

    fitting = np.arange(len(train))
    weights = energy_loss_weights(grams[fitting], density)
    challenger = train_weighted_head(config, train, fitting, tensors, native, extra, epoch, weights)
    directory.mkdir(parents=True, exist_ok=False)
    put(directory / "protocol.json", {"utc": utc(), "settings": SETTINGS, "sha256": hashes,
                                      "comparison": "Historical baseline; matched positive set loss weighted, "
                                                    "with fixed matching and background cost."})
    put(directory / "selection.json", {"frozen_settings": SETTINGS, "folds": fold_reports,
                                       "codes": codes, "final_class_weights": weights.tolist(),
                                       "baseline_errors_ranked_by_missed_kcal": ranked_errors(codes, diagnostics)})
    save_file(challenger.state_dict(), str(directory / "head.safetensors"))
    put(directory / "model.json", {
        "utc": utc(), "head_sha256": digest(directory / "head.safetensors"),
        "protocol_sha256": digest(directory / "protocol.json"),
        "selection_sha256": digest(directory / "selection.json"),
        "baseline_model_sha256": hashes[(BASELINE / "model.json").relative_to(ROOT).as_posix()],
        "codes": codes, "settings": SETTINGS, "fitting_meals": len(train),
        "fitting_people": len({row["group"] for row in train}),
        "base_sha256": digest(INCUMBENT / "head.safetensors"), "gallery_sha256": digest(GALLERY),
    })


@torch.inference_mode()
def predict(output):
    from evaluate_dfood_dish_reporting import menu_identity, ordered_proposals
    from replay_dfood_augmented_menu import cached_views, masses_for
    from study_dfood_set_prediction import data, load_models

    directory = output / "energy_weighted"
    protocol = directory / "protocol.json"
    if digest(protocol) != read(directory / "model.json")["protocol_sha256"]:
        raise ValueError("Challenger protocol changed after fitting")
    if any(digest(ROOT / path) != sha for path, sha in read(protocol)["sha256"].items()):
        raise ValueError("Historical input changed after fitting")
    torch.set_num_threads(2)
    train, dev, _, _, _, _, tensors, _ = data()
    cal, *cal_features = cached_views()
    features = {"development": (dev, [x[len(train):] for x in tensors[:3]]),
                "calibration": (cal, cal_features)}
    lock = read(BASELINE / "both_locked.json")
    with np.load(GALLERY, allow_pickle=False) as gallery:
        grams, people = gallery["grams"], gallery["people"]
        gallery_codes = gallery["codes"]
        support = np.asarray([min(9, len(set(people[grams[:, i] > 0]))) for i in range(len(gallery_codes))])
    fitting_people = {row["group"] for row in train}
    if set(people) != fitting_people:
        raise ValueError("Reference gallery participants and fitting participants differ")
    a, b = (load_models(model) for model in (BASELINE, directory))
    for models in (a, b):
        if tuple(models[0]["settings"]) != SETTINGS or models[0]["codes"] != gallery_codes.tolist():
            raise ValueError("A/B must share dish codes and inference settings")
    if any(a[0][field] != b[0][field] for field in ("base_sha256", "gallery_sha256")):
        raise ValueError("A/B must share the WSDDN head and reference gallery")
    _, _, share, threshold = SETTINGS
    predictions = []
    for role, (rows, descriptors) in features.items():
        previous = BASELINE / role / "predictions.json"
        if digest(previous) != lock[role] or {row["group"] for row in rows} & fitting_people:
            raise ValueError(f"Invalid historical identities for {role}")
        codes, masses = masses_for(descriptors[-1])
        if not np.array_equal(codes, gallery_codes):
            raise ValueError("Dish codes changed during mass lookup")
        base_scores = a[2](*descriptors).sigmoid().numpy()
        scores = {
            name: base_scores * (1 - share) + models[1].probabilities(*descriptors).numpy() * share
            for name, models in (("baseline", a), ("energy_weighted", b))
        }
        for i, (row, expected) in enumerate(zip(rows, read(previous), strict=True)):
            photo, person, meal = row["photo"], row["group"], row["meal"]
            if (photo, person, meal) != (expected["photo"], expected["person"], expected["meal"]):
                raise ValueError(f"Historical meal identity changed: {photo}")
            located = row.get("plate_bbox", True) is not None
            arms = {
                name: ordered_proposals(codes, values[i], masses[i], support,
                                        {"rule": "baseline", "threshold": threshold}) if located else []
                for name, values in scores.items()
            }
            if menu_identity(arms["baseline"]) != menu_identity(expected["suggestions"]["set_prediction"]):
                raise ValueError(f"Historical baseline failed to reproduce: {photo}")
            predictions.append({"role": role, "photo": photo, "person": person, "meal": meal,
                                "image_path": row["path"], "image_sha256": row["image_sha256"],
                                "component": row.get("component"), "proposals": arms})
    seal_predictions(output / "evaluation", predictions, {
        "model_sha256": digest(directory / "model.json"),
        "baseline_model_sha256": digest(BASELINE / "model.json"),
        "protocol_sha256": digest(protocol),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.step == "fit":
        fit(args.output)
    elif args.step == "predict":
        predict(args.output)
    else:
        score_predictions(args.output / "evaluation")
