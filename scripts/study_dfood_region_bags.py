"""Learn a target region from meal-level dish lists and training-only named region crops."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare_named_rgb_mass import ROOT, digest, read, write_new
from replay_dfood_photo_to_meal import OUT as BASE, read_inputs
from study_dfood_region_menu_fusion import EXP, DOUBLE, OLD, FEATURE, geometry, review_records
from study_named_rgb_mass import priors, retrieval


OUT = ROOT / "runs/dfood_region_bags_v1"
EPOCHS = (12, 36, 72)
THRESHOLDS = (.15, .25, .35, .45, .55)
SEED = 20261126


def freeze():
    deps = [Path(__file__), Path(__file__).with_name("score_dfood_photo_menus.py"), BASE / "prediction_receipt.json",
            FEATURE / "native_receipt.json", FEATURE / "automatic_receipt.json",
            *(p / "receipt.json" for p in (EXP, DOUBLE, OLD))]
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "protocol.json", {"source": "https://arxiv.org/abs/1511.02853",
        "method": "WSDDN-inspired region competition: learn category and selection logits on each proposal, multiply the "
        "per-region class softmax with per-class proposal softmax, then sum per class. Add an image-context branch for "
        "missed proposals. Independently named native train masks supervise the same region category head. "
        "Compare weak-only and weak + named crops at three fixed epochs. Only outer training folds select architecture, "
        "threshold and epoch by minimum total dish-by-dish absolute grams divided by all true portions; tie break by micro-F1. "
        "All mass predictions use the existing fixed same-dish nine-person recipe. A control receives the shipped research "
        "whole-image logistic model's sealed proposals. Preserve absent dishes and extra dishes as zero on the matching side. "
        "Score only historical development, and do not deploy learned weights. Dev dish lists are unavailable to inference. "
        "The class-free detector had earlier seen a subset of training people. Native exemplars of each held fold are excluded.",
        "epochs": EPOCHS, "thresholds": THRESHOLDS, "seed": SEED,
        "hashes": {str(p.relative_to(ROOT)):digest(p) for p in deps}})


def data():
    train, dev, codes, grams, whole, folds = read_inputs()
    photos = train + dev
    regs = geometry("automatic", [r["photo"] for r in photos])
    maximum = max(len(row["ids"]) for row in regs.values())
    values = np.zeros((len(photos), maximum, 384), np.float32)
    valid = np.zeros(values.shape[:2], bool)
    for i, photo in enumerate(photos):
        v = regs[photo["photo"]]["vectors"]
        values[i, :len(v)] = v
        valid[i, :len(v)] = True
    reviewed = review_records()
    native = geometry("native", [p for p, *_ in reviewed])
    examples, groups, labels = [], [], []
    dev_people = {p["group"] for p in dev}
    for p, person, food, region in reviewed:
        if person in dev_people:
            raise ValueError("Reference from a development participant")
        if food not in codes:
            continue
        pos = np.flatnonzero(native[p]["ids"] == region)
        if len(pos):
            examples.append(native[p]["vectors"][pos.item()])
            groups.append(person)
            labels.append(codes.index(food))
    return train, dev, codes, grams, whole, folds, (torch.from_numpy(values), torch.from_numpy(valid),
            torch.from_numpy(whole), torch.from_numpy(grams > 0).float()), (
            torch.tensor(np.stack(examples),dtype=torch.float32), np.asarray(groups), torch.tensor(labels))


class RegionBags(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.category = nn.Linear(384, classes + 1)
        self.selection = nn.Linear(384, classes)
        self.whole = nn.Linear(384, classes)
        self.local_strength = nn.Parameter(torch.ones(classes))

    def forward(self, regions, mask, whole):
        local = self.category(regions * 15).softmax(-1)[:, :, :-1]
        priority = self.selection(regions * 15).masked_fill(~mask[:, :, None], -1e4)
        evidence = (local * priority.softmax(1) * mask[:, :, None]).sum(1)
        # Center absence of region evidence on the initial uniform class prior.
        ratio = torch.log1p(evidence * (evidence.shape[-1] + 1)) - np.log(2.)
        return self.whole(whole * 18) + self.local_strength * ratio


def run_fold(train, fit, check, tensors, native, use_review, epochs):
    regions, mask, whole, labels = tensors
    vectors, groups, targets = native
    eligible = np.isin(groups, [train[i]["group"] for i in fit])
    x = vectors[eligible]
    y = targets[eligible]
    torch.manual_seed(SEED)
    model = RegionBags(labels.shape[1])
    freq = (labels[fit].sum(0) + .5) / (len(fit) + 1)
    with torch.no_grad():
        model.whole.bias.copy_(torch.logit(freq))
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
    persons = Counter(train[i]["group"] for i in fit)
    probs = np.array([1/persons[train[i]["group"]] for i in fit])
    gen = np.random.default_rng(SEED)
    scores = {}
    for epoch in range(1, max(epochs) + 1):
        for start in range(0, len(fit), 48):
            batch = gen.choice(fit, size=min(48, len(fit)-start), replace=True, p=probs/probs.sum())
            logits = model(regions[batch], mask[batch], whole[batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch])
            if use_review:
                chosen = gen.choice(len(x), size=48)
                loss = loss + .12 * F.cross_entropy(model.category(x[chosen] * 15), y[chosen])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        if epoch in epochs:
            with torch.inference_mode():
                scores[epoch] = model(regions[check], mask[check], whole[check]).sigmoid().numpy()
    return scores


def predict():
    protocol = read(OUT / "protocol.json")
    if any(digest(ROOT / p) != h for p, h in protocol["hashes"].items()):
        raise ValueError("Frozen inputs changed")
    torch.set_num_threads(2)
    train, dev, codes, gram, whole, folds, tensors, native = data()
    photo = train + dev
    aggregate = {}
    per_fold = []
    for number, held in enumerate(folds):
        fit = np.array([i for i,r in enumerate(train) if r["validation_group"] not in held])
        check = np.array([i for i,r in enumerate(train) if r["validation_group"] in held])
        mass = retrieval(whole[:,None,:], gram, photo, fit, check, priors(gram,fit))["nearest_9"]
        truth = gram[check]
        for supervised in (False, True):
            cand = run_fold(train, fit, check, tensors, native, supervised, EPOCHS)
            for epoch, score in cand.items():
                for threshold in THRESHOLDS:
                    included = score >= threshold
                    error = float(np.abs(mass * included - truth).sum())
                    tp = int(np.count_nonzero(included & (truth > 0)))
                    key = (supervised, epoch, threshold)
                    vals = np.array([error, (truth>0).sum(), tp, included.sum()])
                    aggregate[key] = aggregate.get(key, np.zeros(4)) + vals
                    per_fold.append({"fold":number,"config":list(key),"sums":vals.tolist()})
        print("finished training fold",number,flush=True)
    def order(pair):
        error,n,tp,proposed = pair[1]
        return error/n, -2*tp/(n+proposed), pair[0]
    best, values = min(aggregate.items(),key=order)
    chosen_review, epoch, threshold = best
    write_new(OUT / "selection.json", {"best":list(best),"train_fold_error_g_per_true_portion": values[0]/values[1],
        "train_f1":2*values[2]/(values[1]+values[3]), "named_native_examples":len(native[1]), "per_fold":per_fold})
    fit = np.arange(len(train))
    check = np.arange(len(train),len(photo))
    scores = run_fold(train,fit,check,tensors,native,chosen_review,[epoch])[epoch]
    pred = retrieval(whole[:,None,:], gram, photo, fit, check, priors(gram,fit))["nearest_9"]
    prior = BASE/"predictions.json"
    if digest(prior)!=read(BASE/"prediction_receipt.json")["sha256"]:
        raise ValueError("Original photo-only control changed")
    incumbent = {r["photo"]:r["suggestions"]["train_selected"] for r in read(prior)}
    rows = []
    for i,r in enumerate(dev):
        bag = [{"food_id":codes[j],"estimated_g":float(pred[i,j]),"score":float(scores[i,j])}
               for j in np.argsort(-scores[i],kind="stable") if scores[i,j]>=threshold]
        rows.append({"photo":r["photo"],"person":r["group"],"meal":r["meal"],"suggestions":{
            "whole_image":incumbent[r["photo"]],"region_bags":bag}})
    write_new(OUT/"predictions.json",rows)
    write_new(OUT/"prediction_receipt.json",{"sha256":digest(OUT/"predictions.json"),"selection":digest(OUT/"selection.json")})
    print("selected",best,"predicted meals",len(rows),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","predict"))
    (freeze if cli.parse_args().phase=="freeze" else predict)()
