"""Learn a DFood reference-photo distance from measured portions using held-person kernel regression."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_named_rgb_mass import digest, read, write_new
from replay_dfood_photo_to_meal import read_inputs
from score_dfood_photo_menus import main as score_development

SET = ROOT / "runs/dfood_set_prediction_v1"
GALLERY = ROOT / "runs/dfood_region_bag_cli_v1/references.npz"
OUTPUT = ROOT / "runs/dfood_metric_portions_v1"
EPOCHS = (4, 12, 32)
READOUTS = ("mean", "median")
BASE = "nine_person_median"


@dataclass
class Pairs:
    query: torch.Tensor
    peer: torch.Tensor
    similarity: torch.Tensor
    weight_g: torch.Tensor
    valid: torch.Tensor

    def weights(self, embedding):
        logits = 12 * self.similarity
        if embedding is not None:
            difference = embedding[self.query, None] - embedding[self.peer]
            logits = logits - difference.square().sum(-1)
        return logits.masked_fill(~self.valid, -1.e9).softmax(dim=1)

    def predict(self, embedding, readout):
        weights = self.weights(embedding)
        if readout == "mean":
            return (weights * self.weight_g).sum(dim=1)
        order = self.weight_g.argsort(dim=1)
        # Interpolate successive midpoints of the weighted empirical distribution.
        # Padding sorts first at zero weight and cannot cross the 50% point.
        mass = self.weight_g.gather(1, order)
        weights = weights.gather(1, order)
        centers = weights.cumsum(1) - .5 * weights
        low = ((centers <= .5) & (weights > 0)).sum(1)
        first = (weights == 0).cumprod(1).sum(1)
        upper = (low + first).clamp(max=mass.shape[1]-1)
        lower = torch.maximum(upper-1, first).clamp(max=mass.shape[1]-1)
        i = torch.arange(len(upper))
        fraction = ((.5-centers[i, lower]) / (centers[i, upper]-centers[i, lower]).clamp_min(1.e-8)).clamp(0, 1)
        return torch.lerp(mass[i, lower], mass[i, upper], fraction)


def make_pairs(features, grams, rows, fit, targets):
    people = np.array([r["group"] for r in rows])
    clusters = np.array([r.get("validation_group", r["group"]) for r in rows])
    query = np.array([idx for idx, _ in targets])
    keys = sorted(set(query))
    cosines = features[keys] @ features[fit].T
    orders = np.argsort(-cosines, axis=1, kind="stable")
    order_by_query = dict(zip(keys, fit[orders], strict=True))
    width = len(set(people[fit]))
    idx = np.zeros((len(targets), width), np.int64)
    values = np.zeros_like(idx, dtype=np.float32)
    valid = np.zeros_like(idx, dtype=bool)
    baseline = np.empty(len(targets))
    train_grams = grams[fit]
    fallback = np.median(train_grams[train_grams > 0])
    for n, (q, dish) in enumerate(targets):
        rank = order_by_query[q]
        usable = rank[(people[rank] != people[q]) & (clusters[rank] != clusters[q]) & (grams[rank, dish] > 0)]
        _, positions = np.unique(people[usable], return_index=True)
        refs = usable[np.sort(positions)]
        if not len(refs):
            # No same-food support for this fold. Both methods receive the same fallback.
            idx[n, 0], values[n, 0], valid[n, 0] = q, fallback, True
            baseline[n] = fallback
            continue
        idx[n, :len(refs)] = refs
        values[n, :len(refs)] = grams[refs, dish]
        valid[n, :len(refs)] = True
        baseline[n] = np.median(values[n, :min(9, len(refs))])
    similarity = np.einsum("ij,ikj->ik", features[query], features[idx])
    return Pairs(*(torch.from_numpy(a) for a in (query,idx,similarity,values,valid))), baseline


def train_projection(features, pairs, targets, weights, epochs):
    torch.manual_seed(20261126)
    x = torch.from_numpy(features)
    projection = torch.nn.Linear(x.shape[1], 6, bias=False)
    optim = torch.optim.AdamW(projection.parameters(), lr=.008, weight_decay=.04)
    snapshots = {}
    for epoch in range(1, max(epochs)+1):
        embedding = projection(x * 8.)
        pred = pairs.predict(embedding, "mean")
        loss = (F.smooth_l1_loss(pred, targets, beta=5., reduction="none") * weights).sum()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if epoch in epochs:
            snapshots[epoch] = projection.weight.detach().clone()
    return snapshots


def views(params, x, pairs, readout):
    emb = F.linear(torch.from_numpy(x) * 8., params) if params is not None else None
    return pairs.predict(emb, readout).numpy()


def positive_targets(grams, indices):
    return [(int(i), int(c)) for i in indices for c in np.flatnonzero(grams[i] > 0)]


def fit_distance(x, grams, rows, fit, epochs):
    train = positive_targets(grams, fit)
    pairs, _ = make_pairs(x, grams, rows, fit, train)
    counts = Counter(rows[i]["group"] for i,_ in train)
    weights = np.array([.5 / len(train) + .5/(len(counts)*counts[rows[i]["group"]]) for i,_ in train], np.float32)
    targets = torch.tensor([grams[i,c] for i,c in train])
    return train_projection(x, pairs, targets, torch.from_numpy(weights), epochs)


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), GALLERY, SET/"model.json", SET/"both_locked.json",
               ROOT/"runs/named_rgb_grams_v1/dfood/protocol.json", ROOT/"runs/dfood_photo_to_meal_v1/images_only.json",
               ROOT/"runs/dfood_local_reference_neighbors_v1/protocol.json", Path(__file__).with_name("score_dfood_photo_menus.py")]
    write_new(out/"protocol.json", {
        "source": "https://proceedings.mlr.press/v2/weinberger07a.html",
        "adaptation": "MLKR learns an image distance by leave-out kernel regression. Use DINO whole-plate descriptors, "
            "one raw-cosine nearest same-dish image per other fitting participant, and remove the query training cluster. "
            "Gaussian weights combine original cosine (logit 12*cos) and a learned rank-six squared distance. "
            "Fit by Huber loss on grams equally weighted by half portions and half participants. No query identity feature.",
        "selection": "Select epoch (4/12/32) and pooled mean/interpolated median by portion MAE then participant-equal MAE in "
            "the four original training-person folds. Choose the fixed cosine kernel readout by the same rule as ablation. "
            "No training support uses the same pooled fitting median in every arm. Baseline is nine-peer median.",
        "evaluation": "Freeze predictions before scoring. Historical development only, all 89 images/all measured portions. "
            "Retain frozen set-detector dish names and scores; the only intervention is reported positive grams. "
            "Compare inclusive gram error, matched gram error and meal kcal error with per-person paired uncertainty. "
            "No final test or historical calibration photo/tables used. No selection or refit on development.",
        "seed":20261126, "hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources}})


def check(out):
    spec = read(out/"protocol.json")
    if any(digest(ROOT/key) != value for key,value in spec["hashes"].items()):
        raise ValueError("A registered study input changed")


def prepare():
    train, dev, codes, grams, x, folds = read_inputs()
    for key in ("group", "meal", "component", "photo", "image_sha256"):
        if {r[key] for r in train} & {r[key] for r in dev}:
            raise ValueError(f"Cross-role identity overlap in {key}")
    with np.load(GALLERY, allow_pickle=False) as cache:
        if (not np.array_equal(x[:len(train)], cache["vec"].astype(np.float32)) or
                not np.array_equal(grams[:len(train)],cache["grams"]) or list(cache["codes"]) != codes or
                list(cache["people"]) != [r["group"] for r in train]):
            raise ValueError("Training inputs differ from the frozen deployed gallery")
    return train, dev, codes, grams, x, folds


def training(out):
    check(out)
    train, _, _, g, x, folds = prepare()
    x, g = x[:len(train)], g[:len(train)]
    records = []
    for fold, held in enumerate(folds):
        fitting = np.array([r["validation_group"] not in held for r in train])
        fit, valid = np.flatnonzero(fitting), np.flatnonzero(~fitting)
        if {train[i]["group"] for i in fit} & {train[i]["group"] for i in valid}:
            raise ValueError("A participant crossed the validation fold")
        targets = positive_targets(g, valid)
        pairs, base = make_pairs(x,g,train,fit,targets)
        predictions = {BASE:base}
        models = fit_distance(x,g,train,fit,EPOCHS)
        for epoch,params in [(0,None), *models.items()]:
            for readout in READOUTS:
                predictions[f"{epoch}_{readout}"] = views(params,x,pairs,readout)
        for k,(i,c) in enumerate(targets):
            records.append({"fold":fold, "row":i, "dish_column":c, "person":train[i]["group"], "actual_g":float(g[i,c]),
                            "estimates":{mode:float(v[k]) for mode,v in predictions.items()}})
    if len(records) != np.count_nonzero(g):
        raise ValueError("Training cross-validation did not cover all measured portions")
    summary = {}
    for mode in records[0]["estimates"]:
        by_person = defaultdict(list)
        for r in records:
            by_person[r["person"]].append(abs(r["estimates"][mode]-r["actual_g"]))
        summary[mode] = {"mae_g":float(np.mean([e for group in by_person.values() for e in group])),
                         "person_mae_g":float(np.mean([np.mean(v) for v in by_person.values()]))}
    def select(modes):
        return min(modes, key=lambda m:(summary[m]["mae_g"], summary[m]["person_mae_g"], m))
    selected = select(m for m in summary if m != BASE and not m.startswith("0_"))
    ablation = select(m for m in summary if m.startswith("0_"))
    write_new(out/"fold_predictions.json",records)
    epoch = int(selected.split("_")[0])
    params = fit_distance(x,g,train,np.arange(len(train)),(epoch,))[epoch]
    with (out/"projection.npy").open("xb") as fp:
        np.save(fp,params.numpy(),allow_pickle=False)
    write_new(out/"selection.json", {"chosen":selected,"kernel_control":ablation,"summary":summary,"portions":len(records),
        "fold_predictions_sha256":digest(out/"fold_predictions.json"),"projection_sha256":digest(out/"projection.npy"),
        "protocol_sha256":digest(out/"protocol.json")})
    print("Training selection", selected, summary[selected], ablation, summary[ablation], "baseline", summary[BASE], flush=True)


def predict(out):
    check(out)
    state = read(out/"selection.json")
    if digest(out/"projection.npy") != state["projection_sha256"] or digest(out/"protocol.json") != state["protocol_sha256"]:
        raise ValueError("Selected distance changed")
    trained, dev, codes, g, x, _ = prepare()
    deployed = SET/"development/predictions.json"
    if digest(deployed) != read(SET/"both_locked.json")["development"]:
        raise ValueError("The frozen detector predictions changed")
    old = read(deployed)
    if [r["photo"] for r in old] != [r["photo"] for r in dev]:
        raise ValueError("Development worklist differs")
    targets = [(len(trained)+i,codes.index(p["food_id"])) for i,row in enumerate(old) for p in row["suggestions"]["set_prediction"]]
    pairs, base = make_pairs(x,g,trained+dev,np.arange(len(trained)),targets)
    params = torch.from_numpy(np.load(out/"projection.npy",allow_pickle=False))
    predictions = {BASE:base, "cosine_kernel":views(None,x,pairs,state["kernel_control"].split("_")[1]),
                   "learned_kernel":views(params,x,pairs,state["chosen"].split("_")[1])}
    rows, n = [], 0
    for old_row in old:
        names = old_row["suggestions"]["set_prediction"]
        arms = {a:[] for a in predictions}
        for p in names:
            if base[n] != p["estimated_g"]:
                raise ValueError("Nine-person baseline differs from deployed predictions")
            for arm,values in predictions.items():
                arms[arm].append(p | {"estimated_g":float(values[n])})
            n += 1
        rows.append(old_row | {"suggestions":arms})
    write_new(out/"predictions.json",rows)
    write_new(out/"prediction_receipt.json",{"sha256":digest(out/"predictions.json"),"selection":digest(out/"selection.json"),
                                            "frozen_detector_output":digest(deployed)})


def score(out):
    check(out)
    if digest(out/"selection.json") != read(out/"prediction_receipt.json")["selection"]:
        raise ValueError("The training selection changed after predictions were sealed")
    score_development(out)
    saved = read(out/"metrics.json")["metrics"]
    if saved[BASE] != read(SET/"development/metrics.json")["metrics"]["set_prediction"]:
        raise ValueError("Baseline scores did not replay")
    errors = read(out/"meal_errors.json")
    people = sorted({r["person"] for r in errors[BASE]})
    sample = np.random.default_rng(20261126).integers(0,len(people),(4000,len(people)))
    intervals = {}
    for arm in ("cosine_kernel","learned_kernel"):
        sums = np.array([[sum(r["matched_error_g"] for r in errors[arm] if r["person"] == p) -
                          sum(r["matched_error_g"] for r in errors[BASE] if r["person"] == p),
                          sum(r["matched"] for r in errors[BASE] if r["person"] == p)] for p in people])
        draws = sums[sample].sum(1)
        intervals[arm] = np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
    write_new(out/"verification.json", {"frozen_detector_metrics_reproduced":True, "unchanged_names":all(
        all([d["food_id"] for d in v] == [d["food_id"] for d in row["suggestions"][BASE]] for v in row["suggestions"].values())
        for row in read(out/"predictions.json")), "matched_grams_delta_95":intervals, "metrics_sha256":digest(out/"metrics.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("freeze","training","predict","score"))
    cli.add_argument("--output",type=Path,default=OUTPUT)
    args = cli.parse_args()
    torch.set_num_threads(2)
    {"freeze":freeze,"training":training,"predict":predict,"score":score}[args.step](args.output)
