"""Run a controlled DFood-TJ study from public assets when historical weights are absent."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.dfood_set import RegionBags, SetDishHead, energy_loss_weights, error_by_dish, ranked_errors, set_loss
from foodcal.dfood_visual import possible_lcd
from foodcal.dino_patch_features import encode_single_rgb_batch
from score_dfood_energy_loss import (
    ARMS, PHASES, digest, read, require_development_gate, score_predictions, seal_predictions, write_new,
)


DATA = ROOT / "data/processed/dfood_energy_public_v1"
OUTPUT = ROOT / "runs/dfood_energy_public_v1"
ENCODER = ROOT / "models/dinov2-small"
ENCODER_HASHES = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}
SEED = 26112615
THRESHOLD = .50
REGION_EPOCHS = 36
SET_EPOCHS = 56


def load_dataset(root):
    manifest = read(root / "manifest.json")
    rows = manifest["rows"]
    if any(len({row[key] for row in rows}) != len(rows) for key in ("photo", "meal", "image_sha256")):
        raise ValueError("Public manifest must contain distinct capture IDs and photos")
    roles = ("train", "development", "calibration", "heldout")
    cohorts = {role: [row for row in rows if row["role"] == role] for role in roles}
    people = [{row["group"] for row in cohort} for cohort in cohorts.values()]
    if (set(row["role"] for row in rows) != set(roles)
            or sum(map(len, people)) != len(set.union(*people)) or len(people[0]) < 4
            or min(map(len, people[1:])) < 2):
        raise ValueError("Expected four participant-separated cohorts with sufficient donors")
    if digest(root / "menu.json") != manifest["source"]["menu_sha256"]:
        raise ValueError("Public recipe menu changed after preparation")
    return cohorts


def verified_encoder(device):
    from transformers import AutoModel

    for name, expected in ENCODER_HASHES.items():
        if digest(ENCODER / name) != expected:
            raise ValueError(f"DINOv2 asset digest differs: {name}")
    return AutoModel.from_pretrained(ENCODER, local_files_only=True, use_safetensors=True).to(device).eval()


def encode(rows, device):
    encoder = verified_encoder(device)
    tokens = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = []
            for row in rows[start:start + 8]:
                path = ROOT / row["path"]
                if digest(path) != row["image_sha256"]:
                    raise ValueError(f"Public photo changed: {row['photo']}")
                with Image.open(path) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                pixels = np.array(image)
                pixels[possible_lcd(pixels)] = (122, 117, 106)
                batch.append(Image.fromarray(pixels))
            tokens.append(encode_single_rgb_batch(batch, encoder, device).astype(np.float32))
            if start % 32 == 0 or start + 8 >= len(rows):
                print(f"Encoded {min(start + 8, len(rows))}/{len(rows)} public RGB photos", flush=True)
    features = torch.from_numpy(np.concatenate(tokens))
    regions = features[:, 1:]
    return regions, torch.ones(regions.shape[:2], dtype=torch.bool), features[:, 0]


def load_training_truth(dataset, rows):
    truth_rows = read(dataset / "train_truth.json")
    truth = {item["id"]: item for item in truth_rows}
    if len(truth) != len(truth_rows) or set(truth) != {row["photo"] for row in rows}:
        raise ValueError("Training truth and frozen training photos disagree")
    codes = sorted({part["food_id"] for item in truth_rows for part in item["portions"]})
    lookup = {code: column for column, code in enumerate(codes)}
    grams = np.zeros((len(rows), len(codes)), dtype=np.float32)
    for i, row in enumerate(rows):
        weighed = truth[row["photo"]]
        if weighed["patient_group"] != row["group"]:
            raise ValueError("Training participant differs from manifest")
        for part in weighed["portions"]:
            col, amount = lookup[part["food_id"]], part["grams"]
            if grams[i, col] or not np.isfinite(amount) or amount <= 0:
                raise ValueError("Expected distinct measured portions with positive grams")
            grams[i, col] = amount
    return codes, grams


def fit_heads(features, grams, people, fit, density):
    labels = torch.from_numpy(grams > 0).float()
    targets = [np.flatnonzero(row) for row in grams]
    weights = energy_loss_weights(grams[fit], density)
    counts = Counter(people[fit])
    sample = np.asarray([1 / counts[people[i]] for i in fit])
    sample /= sample.sum()

    def train(name):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        common = name == "region"
        model = RegionBags(len(density)) if common else SetDishHead(len(density), 4)
        if common:
            with torch.no_grad():
                model.whole.bias.copy_(torch.logit((labels[fit].sum(0) + .5) / (len(fit) + 1)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003 if common else .0025,
                                      weight_decay=.02 if common else .025)
        size = 48 if common else 40
        for _ in range(REGION_EPOCHS if common else SET_EPOCHS):
            for start in range(0, len(fit), size):
                ids = rng.choice(fit, size=min(size, len(fit) - start), replace=True, p=sample)
                result = model(*(feature[ids] for feature in features))
                if common:
                    loss = F.binary_cross_entropy_with_logits(result, labels[ids])
                else:
                    logits, valid = result
                    loss = set_loss(logits, valid, [targets[i] for i in ids],
                                    weights if name == "energy_weighted" else None)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return model.eval()

    return {name: train(name) for name in ("region", *ARMS)}, weights


@torch.inference_mode()
def infer(heads, features, gallery_vec, gallery_grams, people):
    region = heads["region"](*features).sigmoid().numpy()
    scores = {arm: (region + heads[arm].probabilities(*features).numpy()) * .5 for arm in ARMS}
    ranked = np.argsort(-(features[-1].numpy() @ gallery_vec.T), axis=1, kind="stable")
    masses = np.zeros((len(ranked), gallery_grams.shape[1]), dtype=np.float32)
    for i, order in enumerate(ranked):
        for j in range(gallery_grams.shape[1]):
            donors = order[gallery_grams[order, j] > 0]
            if donors.size:
                _, first = np.unique(people[donors], return_index=True)
                masses[i, j] = np.median(gallery_grams[donors[np.sort(first)[:9]], j])
    return scores, masses


def protocol_files(dataset):
    return [
        Path(__file__), ROOT / "foodcal/dfood_set.py", ROOT / "foodcal/dfood_visual.py",
        ROOT / "foodcal/dino_patch_features.py", ROOT / "foodcal/context_mass.py",
        dataset / "manifest.json", dataset / "menu.json", dataset / "train_truth.json", dataset / "audit.json",
    ]


def fit(dataset, output, device):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    hashes = {str(path): digest(path) for path in protocol_files(dataset)}
    rows = load_dataset(dataset)["train"]
    codes, grams = load_training_truth(dataset, rows)
    menu = {row["id"]: row["kcal_per_100g"] for row in read(dataset / "menu.json")}
    density = np.asarray([menu[code] for code in codes])
    people = np.asarray([row["group"] for row in rows])
    features = encode(rows, device)
    by_volume = sorted(set(people), key=lambda person: (-np.count_nonzero(people == person), person))
    diagnostics = np.zeros((len(codes), 4), dtype=np.float64)
    folds = []
    for i in range(4):
        check = np.flatnonzero(np.isin(people, by_volume[i::4]))
        train = np.flatnonzero(~np.isin(people, by_volume[i::4]))
        heads, weights = fit_heads(features, grams, people, train, density)
        scores, masses = infer(heads, tuple(value[check] for value in features), features[-1][train].numpy(),
                               grams[train], people[train])
        actual = grams[check]
        metrics = {}
        for arm in ARMS:
            predicted = masses * (scores[arm] >= THRESHOLD)
            if arm == "baseline":
                diagnostics += error_by_dish(predicted, actual, density)
            diff = (predicted - actual).astype(np.float64)
            metrics[arm] = {"meal_mae_kcal": float(np.abs(diff @ (density / 100)).mean()),
                            "inclusive_g_per_portion": float(np.abs(diff).sum() / (actual > 0).sum())}
        folds.append({"meals": len(check), "participants": by_volume[i::4],
                      "class_weights": weights.tolist(), "metrics": metrics})
        print(f"Completed public fitting fold {i + 1}/4", flush=True)
    heads, weights = fit_heads(features, grams, people, np.arange(len(rows)), density)
    output.mkdir(parents=True, exist_ok=False)
    for name, model in heads.items():
        save_file(model.state_dict(), str(output / f"{name}.safetensors"))
    np.savez_compressed(output / "gallery.npz", vectors=features[-1].numpy(), grams=grams, people=people)
    write_new(output / "model.json", {
        "scope": "New public DFood-TJ splits and DINOv2 grid patch regions",
        "seed": SEED, "threshold": THRESHOLD, "region_epochs": REGION_EPOCHS, "set_epochs": SET_EPOCHS,
        "kcal_loss_weight_range": [.5, 2.], "device": device, "versions": {"torch": torch.__version__,
        "numpy": np.__version__, "opencv": cv2.__version__, "python": sys.version.split()[0]},
        "encoder_sha256": ENCODER_HASHES, "codes": codes, "train_meals": len(rows),
        "train_people": len(set(people)), "class_weights": weights.tolist(), "inputs_sha256": hashes,
        "assets_sha256": {path.name: digest(path) for path in output.iterdir()},
    })
    write_new(output / "training_folds.json", {"class_ids": codes, "folds": folds,
              "baseline_errors_ranked_by_missed_kcal": ranked_errors(codes, diagnostics)})


def predict(dataset, output, device, phase):
    cohorts = load_dataset(dataset)
    roles = PHASES[phase]
    model_path = output / "model.json"
    spec = read(model_path)
    if (spec["inputs_sha256"] != {str(path): digest(path) for path in protocol_files(dataset)}
            or any(digest(output / file) != sha for file, sha in spec["assets_sha256"].items())):
        raise ValueError("Model or training inputs changed after fitting")
    development = output / "evaluation"
    directory = development if phase == "development" else output / "heldout"
    if directory.exists():
        raise ValueError(f"Prediction directory already exists: {directory}")
    provenance = {"scope": spec["scope"], "model_sha256": digest(model_path)}
    if phase == "heldout":
        require_development_gate(development, provenance)
    rows = [row for role in roles for row in cohorts[role]]
    expected = {role: (len(cohorts[role]), len({r["group"] for r in cohorts[role]}), None) for role in roles}
    heads = {"region": RegionBags(len(spec["codes"])),
             **{arm: SetDishHead(len(spec["codes"]), 4) for arm in ARMS}}
    for name, head in heads.items():
        head.load_state_dict(load_file(str(output / f"{name}.safetensors")))
        head.eval()
    with np.load(output / "gallery.npz", allow_pickle=False) as gallery:
        scores, masses = infer(heads, encode(rows, device), gallery["vectors"], gallery["grams"], gallery["people"])
    predictions = []
    for i, row in enumerate(rows):
        arms = {}
        for arm in ARMS:
            order = np.argsort(-scores[arm][i], kind="stable")
            arms[arm] = [{"food_id": spec["codes"][j], "estimated_g": float(masses[i, j]),
                          "score": float(scores[arm][i, j])} for j in order
                         if scores[arm][i, j] >= spec["threshold"] and masses[i, j] > 0]
        predictions.append({"role": row["role"], "photo": row["photo"], "person": row["group"],
                            "meal": row["meal"], "image_path": row["path"], "image_sha256": row["image_sha256"],
                            "proposals": arms})
    truth = dataset / ("evaluation_truth.json" if phase == "development" else "heldout_truth.json")
    seal_predictions(directory, predictions, provenance,
                     phase=phase, development=development if phase == "heldout" else None,
                     expected=expected, truth=truth, menu=dataset / "menu.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "predict", "score", "predict-heldout", "score-heldout"))
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dataset, output = args.dataset.resolve(), args.output.resolve()
    phase = "heldout" if args.step.endswith("-heldout") else "development"
    if args.step == "fit":
        fit(dataset, output, args.device)
    elif args.step.startswith("predict"):
        predict(dataset, output, args.device, phase)
    else:
        directory = output / ("heldout" if phase == "heldout" else "evaluation")
        report = score_predictions(directory, phase=phase, development=output / "evaluation" if phase == "heldout" else None)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
