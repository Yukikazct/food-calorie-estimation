"""Compare independent dish scores with the fixed set-head baseline on public DFood-TJ."""

import argparse
from collections import Counter
import csv
import itertools
from pathlib import Path
import sys

import cv2
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_dfood_energy_public as study
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo


DATASET = ROOT / "data/processed/dfood_energy_public_676"
BASELINE = ROOT / "runs/dfood_energy_public_676"
OUTPUT = ROOT / "runs/dfood_independent_dishes_v1"
SCOPES = ("development", "calibration")
EPOCHS = 56
THRESHOLDS = (.2, .25, .3, .35, .4, .45, .5)
GRID = tuple(itertools.product(("bce", "balanced_bce"), (.5, 1.), THRESHOLDS))


class IndependentDishes(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.local = nn.Linear(384, classes, bias=False)
        self.whole = nn.Linear(384, classes)

    def forward(self, regions, mask, whole):
        evidence = self.local(regions * 15).masked_fill(~mask[:, :, None], -torch.inf)
        evidence = evidence.topk(min(4, regions.shape[1]), dim=1).values
        finite = torch.isfinite(evidence)
        pooled = evidence.masked_fill(~finite, 0).sum(1) / finite.sum(1).clamp_min(1)
        return self.whole(whole * 18) + pooled


def train_independent(features, grams, people, fitting, loss):
    targets = torch.from_numpy(grams > 0).float()
    counts = Counter(people[fitting])
    weights = np.asarray([1 / counts[people[i]] for i in fitting])
    weights /= weights.sum()
    freq = targets[fitting].sum(0)
    positive = ((len(fitting) - freq + .5) / (freq + .5)).sqrt().clamp(min=1, max=4)
    if loss == "bce":
        positive.fill_(1.)
    torch.manual_seed(study.SEED)
    rng = np.random.default_rng(study.SEED)
    model = IndependentDishes(grams.shape[1])
    with torch.no_grad():
        model.whole.bias.copy_(torch.logit((freq + .5) / (len(fitting) + 1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.025)
    for _ in range(EPOCHS):
        for start in range(0, len(fitting), 40):
            batch = rng.choice(fitting, size=min(40, len(fitting) - start), replace=True, p=weights)
            logits = model(*(feature[batch] for feature in features))
            objective = F.binary_cross_entropy_with_logits(logits, targets[batch], pos_weight=positive)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
    return model.eval()


def counts(scores, mass, actual, density, threshold):
    predicted = mass * (scores >= threshold)
    error = (predicted - actual).astype(np.float64)
    return np.asarray([
        np.abs(error @ (density / 100)).sum(), np.abs(error).sum(),
        np.count_nonzero((actual > 0) & (predicted == 0)),
        np.count_nonzero((actual == 0) & (predicted > 0)),
    ], dtype=np.float64)


def measure(totals, meals, portions):
    return {"meal_mae_kcal": float(totals[0] / meals), "inclusive_g": float(totals[1] / portions),
            "missed": int(totals[2]), "extra": int(totals[3])}


def freeze(dataset, baseline, output):
    required = [Path(__file__), ROOT / "scripts/score_dfood_energy_loss.py", *study.protocol_files(dataset),
                baseline / "model.json", baseline / "baseline.safetensors", baseline / "region.safetensors",
                baseline / "gallery.npz"]
    hashes = {str(path): digest(path) for path in required}
    model = read(baseline / "model.json")
    original = {str(path): digest(path) for path in study.protocol_files(dataset)}
    if (model["inputs_sha256"] != original
            or any(digest(baseline / file) != sha for file, sha in model["assets_sha256"].items())):
        raise ValueError("This baseline was not trained on the frozen public cohort")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "data": str(dataset), "baseline": str(baseline), "inputs_sha256": hashes,
        "baseline_threshold": study.THRESHOLD, "epochs": EPOCHS, "grid": GRID,
        "scope": "Same DINOv2 patch tokens, RGB photos and nine-participant weighed mass gallery. "
                 "Compare the existing region/set fusion with an independent top-four-patch MIL head. "
                 "Freeze loss, share and thresholds before fitting and never tune against evaluation labels.",
        "selection": "Fit and evaluate within the original four training-participant folds. "
                     "Require lower meal kcal MAE, no higher inclusive grams and no extra misses on pooled folds. "
                     "Rank eligible candidates by kcal, inclusive grams, misses, and then grid order. "
                     "Apply the same selection to the baseline-only threshold grid as a mechanism control. "
                     "If neither method qualifies, report only their training-fold results.",
        "external_gate": "Require lower kcal MAE, no higher inclusive grams and no extra misses in "
                         "development and calibration separately. No adjustment based on either evaluation cohort.",
    })


def locked(output):
    protocol = read(output / "protocol.json")
    if any(digest(Path(path)) != sha for path, sha in protocol["inputs_sha256"].items()):
        raise ValueError("A frozen study input changed")
    return protocol, Path(protocol["data"]), Path(protocol["baseline"])


def fit(output, device):
    _, dataset, _ = locked(output)
    if (output / "selection.json").exists():
        raise ValueError("The frozen study was already fitted")
    rows = study.load_dataset(dataset)["train"]
    codes, grams = study.load_training_truth(dataset, rows)
    menu = {row["id"]: row["kcal_per_100g"] for row in read(dataset / "menu.json")}
    density = np.asarray([menu[code] for code in codes])
    people = np.asarray([row["group"] for row in rows])
    by_volume = sorted(set(people), key=lambda person: (-np.count_nonzero(people == person), person))
    features = study.encode(rows, device)
    base_total = np.zeros(4)
    threshold_totals = {cutoff: np.zeros(4) for cutoff in THRESHOLDS}
    totals = {config: np.zeros(4) for config in GRID}
    for i in range(4):
        check = np.flatnonzero(np.isin(people, by_volume[i::4]))
        training = np.flatnonzero(~np.isin(people, by_volume[i::4]))
        query = tuple(feature[check] for feature in features)
        heads, _ = study.fit_heads(features, grams, people, training, density)
        scores, mass = study.infer(heads, query, features[-1][training].numpy(), grams[training], people[training])
        baseline = scores["baseline"]
        base_total += counts(baseline, mass, grams[check], density, study.THRESHOLD)
        for cutoff in THRESHOLDS:
            threshold_totals[cutoff] += counts(baseline, mass, grams[check], density, cutoff)
        for loss in ("bce", "balanced_bce"):
            candidate = train_independent(features, grams, people, training, loss)
            with torch.inference_mode():
                raw = candidate(*query).sigmoid().numpy()
            for config in (config for config in GRID if config[0] == loss):
                _, share, threshold = config
                totals[config] += counts(baseline * (1 - share) + raw * share, mass, grams[check], density, threshold)
        print(f"Completed independent-head fitting fold {i+1}/4", flush=True)
    n_portions = int(np.count_nonzero(grams))
    def select(grid):
        passing = [setting for setting, value in grid.items() if value[0] < base_total[0]
                   and value[1] <= base_total[1] and value[2] <= base_total[2]]
        return min(passing, key=lambda setting: tuple(grid[setting][:3])) if passing else None

    chosen, threshold_only = select(totals), select(threshold_totals)
    if chosen is not None:
        final = train_independent(features, grams, people, np.arange(len(rows)), chosen[0])
        save_file(final.state_dict(), str(output / "independent.safetensors"))
    write_new(output / "selection.json", {
        "protocol_sha256": digest(output / "protocol.json"),
        "train_meals": len(rows), "portions": n_portions, "baseline": measure(base_total, len(rows), n_portions),
        "selected": chosen, "head_sha256": digest(output / "independent.safetensors") if chosen else None,
        "selected_threshold_only": threshold_only,
        "threshold_only": [{"threshold": cutoff, **measure(values, len(rows), n_portions)}
                           for cutoff, values in threshold_totals.items()],
        "candidates": [{"settings": setting, **measure(values, len(rows), n_portions)}
                       for setting, values in totals.items()],
    })
    print(f"Selected independent-head configuration: {chosen}. Threshold-only control: {threshold_only}", flush=True)


@torch.inference_mode()
def predict(output, device):
    _, dataset, baseline = locked(output)
    selection = read(output / "selection.json")
    chosen, threshold_only = selection["selected"], selection["selected_threshold_only"]
    if chosen is None and threshold_only is None:
        raise ValueError("Neither method achieved the locked training-fold criteria")
    if (selection["protocol_sha256"] != digest(output / "protocol.json")
            or (chosen is not None and selection["head_sha256"] != digest(output / "independent.safetensors"))):
        raise ValueError("The trained head or its protocol changed")
    cohorts = study.load_dataset(dataset)
    rows = [row for scope in SCOPES for row in cohorts[scope]]
    spec = read(baseline / "model.json")
    size = len(spec["codes"])
    heads = {"region": study.RegionBags(size), "baseline": study.SetDishHead(size, 4)}
    for name, model in heads.items():
        model.load_state_dict(load_file(str(baseline / f"{name}.safetensors")))
        model.eval()
    heads["energy_weighted"] = heads["baseline"]
    features = study.encode(rows, device)
    with np.load(baseline / "gallery.npz", allow_pickle=False) as gallery:
        scores, mass = study.infer(heads, features, gallery["vectors"], gallery["grams"], gallery["people"])
    previous = scores["baseline"]
    policy = {"baseline": (previous, study.THRESHOLD)}
    if threshold_only is not None:
        policy["threshold_only"] = (previous, threshold_only)
    if chosen is not None:
        _, share, threshold = chosen
        model = IndependentDishes(size)
        model.load_state_dict(load_file(str(output / "independent.safetensors")))
        adjusted = previous * (1 - share) + model.eval()(*features).sigmoid().numpy() * share
        policy["independent"] = (adjusted, threshold)
    forecasts = []
    for i, row in enumerate(rows):
        arms = {}
        for name, (probabilities, cutoff) in policy.items():
            arms[name] = [{"food_id": spec["codes"][j], "estimated_g": float(mass[i, j])}
                          for j in np.argsort(-probabilities[i], kind="stable")
                          if probabilities[i, j] >= cutoff and mass[i, j] > 0]
        forecasts.append({"role": row["role"], "photo": row["photo"], "person": row["group"],
                          "meal": row["meal"], "image_path": row["path"], "image_sha256": row["image_sha256"],
                          "proposals": arms})
    write_new(output / "predictions.json", forecasts)
    write_new(output / "prediction_lock.json", {"prediction_sha256": digest(output / "predictions.json"),
                                                "selection_sha256": digest(output / "selection.json")})


def score(output):
    _, dataset, baseline = locked(output)
    lock = read(output / "prediction_lock.json")
    if (lock["prediction_sha256"] != digest(output / "predictions.json")
            or lock["selection_sha256"] != digest(output / "selection.json")):
        raise ValueError("Predictions or their training selection changed")
    rows = read(output / "predictions.json")
    baseline_results = baseline / "evaluation"
    baseline_path = baseline_results / "predictions.json"
    baseline_lock = read(baseline_results / "score_lock.json")
    if (digest(baseline_path) != read(baseline_results / "prediction_lock.json")["predictions_sha256"]
            or digest(baseline_results / "prediction_lock.json") != baseline_lock["prediction_lock_sha256"]
            or digest(dataset / "evaluation_truth.json") != baseline_lock["truth_sha256"]):
        raise ValueError("Expanded baseline forecasts changed after scoring")
    published = {row["photo"]: row["proposals"]["baseline"] for row in read(baseline_path)}
    arms = tuple(rows[0]["proposals"])
    for row in rows:
        if digest(ROOT / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"Source image changed: {row['photo']}")
        original = [{key: item[key] for key in ("food_id", "estimated_g")} for item in published[row["photo"]]]
        if row["proposals"]["baseline"] != original:
            raise ValueError(f"The frozen control did not reproduce for {row['photo']}")
        if set(row["proposals"]) != set(arms):
            raise ValueError("Forecasts differ in the evaluated arms")
    truth, densities, truth_hash = weighed_references(
        {"truth": str(dataset / "evaluation_truth.json")}, rows, read(dataset / "menu.json"),
    )
    per_meal = []
    for row in rows:
        errors = {arm: evaluate_photo(truth[row["photo"]], row["proposals"][arm], densities) for arm in arms}
        per_meal.append(row | {"errors": errors})
    result = {}
    for role in SCOPES:
        result[role] = {}
        for arm in arms[1:]:
            # Reuse the paired scorer's internal A/B fields, then give the tested arm its actual name.
            legacy_rows = [row | {"errors": {"baseline": row["errors"]["baseline"],
                                             "energy_weighted": row["errors"][arm]}}
                           for row in per_meal if row["role"] == role]
            metrics = summarize_cohort(legacy_rows)
            metrics["metrics"][arm] = metrics["metrics"].pop("energy_weighted")
            metrics["paired_candidate_minus_baseline_95"] = metrics.pop("paired_weighted_minus_baseline_95")
            metrics["gate"]["no_extra_misses"] = metrics["metrics"][arm]["missed"] <= metrics["metrics"]["baseline"]["missed"]
            metrics["eligible"] = all(metrics["gate"].values())
            result[role][arm] = metrics
    identity = ("role", "photo", "person", "meal")
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=[*identity, "arm", *COLUMNS])
        table.writeheader()
        for row in per_meal:
            for arm in arms:
                table.writerow({key: row[key] for key in identity} | {"arm": arm} | row["errors"][arm])
    eligible = {arm: all(result[role][arm]["eligible"] for role in SCOPES) for arm in arms[1:]}
    write_new(output / "metrics.json", {"cohorts": result, "eligible": eligible,
                                        "prediction_sha256": lock["prediction_sha256"], "truth_sha256": truth_hash})
    write_new(output / "score_lock.json", {
        "metrics_sha256": digest(output / "metrics.json"),
        "per_meal_sha256": digest(output / "per_meal.csv"),
        "prediction_lock_sha256": digest(output / "prediction_lock.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "fit", "predict", "score"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    output = args.output.resolve()
    if args.step == "freeze":
        freeze(args.dataset.resolve(), args.baseline.resolve(), output)
    elif args.step == "fit":
        fit(output, args.device)
    elif args.step == "predict":
        predict(output, args.device)
    else:
        score(output)


if __name__ == "__main__":
    main()
