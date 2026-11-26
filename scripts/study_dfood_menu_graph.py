"""Adjust a frozen visual recognizer with a train-only tree of dish co-occurrences."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import expit, logit
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_named_rgb_mass import digest, read, write_new
from replay_dfood_augmented_menu import cached_views, masses_for, proposals, score
from study_dfood_region_bags import OUT as BASE, data, run_fold
from study_named_rgb_mass import priors, retrieval

OUT = ROOT / "runs/dfood_menu_graph_v1"
STRENGTHS = (0., .25, .5, .75, 1.)
THRESHOLDS = (.35, .45, .5, .55, .6, .65)


def freeze():
    paths = (Path(__file__), BASE / "protocol.json", BASE / "selection.json", BASE / "prediction_receipt.json",
             Path(__file__).with_name("replay_dfood_augmented_menu.py"), Path(__file__).with_name("score_dfood_photo_menus.py"))
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "protocol.json", {
        "motivation": "Multi-label image recognition with graph convolutional networks models label dependencies. "
                      "Here only the co-occurrence idea is reused. Estimate a Chow-Liu maximum-mutual-information spanning "
                      "tree from fitting meals, equal-weight participants, smooth each 2x2 pair table with half-counts. "
                      "Multiply visual Bernoulli potentials by tempered pair-to-independent odds and compute exact tree marginals. "
                      "This is a tree likelihood correction, not an ML-GCN or DETR replication.",
        "sources": ["https://openaccess.thecvf.com/content_CVPR_2019/html/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.html",
                    "https://doi.org/10.1109/TIT.1968.1054142"],
        "selection": "Use the previously chosen supervised WSDDN 36-epoch architecture. Four existing training folds select strength and "
                     "threshold by inclusive gram error, then micro F1, then weaker correction. Strength zero includes the frozen incumbent. "
                     "Use an unaltered nine-person portion stage. Publish only the fitting-selected graph on 89 reused development meals "
                     "and, if its fitting error beats the incumbent, the previously used 69 calibration meals. No final-role labels.",
        "strengths": STRENGTHS, "thresholds": THRESHOLDS, "hashes": {str(p.relative_to(ROOT)): digest(p) for p in paths}})


def graph(labels, people):
    count = Counter(people)
    weights = np.array([1. / count[p] for p in people])
    weights *= len(weights) / weights.sum()
    positives = labels.T @ weights
    both = (labels.T * weights) @ labels
    tables = np.empty((*both.shape, 2, 2), dtype=float)
    tables[:, :, 1, 1] = both
    tables[:, :, 1, 0] = positives[:, None] - both
    tables[:, :, 0, 1] = positives[None, :] - both
    tables[:, :, 0, 0] = weights.sum() - positives[None, :] - positives[:, None] + both
    joint = (tables + .5) / (weights.sum() + 2)
    relation = np.log(joint / (joint.sum(axis=2, keepdims=True) * joint.sum(axis=3, keepdims=True)))
    information = (joint * relation).sum(axis=(2, 3))
    np.fill_diagonal(information, 0)
    edges = minimum_spanning_tree(-information).tocoo()
    neighbors = [[] for _ in range(len(positives))]
    for i, j in zip(edges.row, edges.col, strict=True):
        neighbors[i].append(j)
        neighbors[j].append(i)
    parent = {0: None}
    order = [0]
    for i in order:
        for j in neighbors[i]:
            if j not in parent:
                parent[j] = i
                order.append(j)
    if len(order) != len(positives):
        raise ValueError("Disconnected dish graph")
    return relation, parent, order


def marginals(probabilities, tree, strength):
    if not strength:
        return probabilities
    relation, parent, order = tree
    logits = logit(np.clip(probabilities.astype(float), 1.e-7, 1. - 1.e-7))
    totals = logits.copy()
    def message(source, target, odds):
        pair = strength * relation[source, target]
        return np.logaddexp(pair[0, 1], pair[1, 1] + odds) - np.logaddexp(pair[0, 0], pair[1, 0] + odds)
    upward = {}
    for child in reversed(order[1:]):
        i = parent[child]
        upward[child] = message(child, i, totals[:, child])
        totals[:, i] += upward[child]
    for child in order[1:]:
        i = parent[child]
        totals[:, child] += message(i, child, totals[:, i] - upward[child])
    return expit(totals)


def train():
    spec = read(OUT / "protocol.json")
    if any(digest(ROOT / path) != expected for path, expected in spec["hashes"].items()):
        raise ValueError("Graph scoring or inputs changed")
    torch.set_num_threads(2)
    train_rows, dev, codes, grams, vectors, folds, tensors, native = data()
    rows = train_rows + dev
    sums = defaultdict(lambda: np.zeros(4))
    epoch = 36
    for idx, held in enumerate(folds):
        fit = np.array([i for i, row in enumerate(train_rows) if row["validation_group"] not in held])
        check = np.array([i for i, row in enumerate(train_rows) if row["validation_group"] in held])
        tree = graph(grams[fit] > 0, [rows[i]["group"] for i in fit])
        visual = run_fold(train_rows, fit, check, tensors, native, True, [epoch])[epoch]
        weight = retrieval(vectors[:, None, :], grams, rows, fit, check, priors(grams, fit))["nearest_9"]
        actual = grams[check]
        for strength in STRENGTHS:
            prob = marginals(visual, tree, strength)
            for t in THRESHOLDS:
                present = prob >= t
                sums[(strength, t)] += [np.abs(weight * present - actual).sum(), (actual > 0).sum(),
                                       np.count_nonzero(present & (actual > 0)), present.sum()]
        print("completed training fold", idx, flush=True)
    def quality(key):
        err, n, hits, found = sums[key]
        return (err / n, -2 * hits / (n + found), key)
    chosen = min(sums, key=quality)
    base = (0., .55)
    if abs(quality(base)[0] - read(BASE / "selection.json")["train_fold_error_g_per_true_portion"]) > 1.e-4:
        raise ValueError("Training baseline differs")
    write_new(OUT / "selection.json", {"chosen": chosen, "all_folds": {str(k): quality(k)[:2] for k in sums},
              "chosen_training_g": quality(chosen)[0], "incumbent_training_g": quality(base)[0]})
    fit = np.arange(len(train_rows))
    check = np.arange(len(train_rows), len(rows))
    tree = graph(grams[fit] > 0, [rows[i]["group"] for i in fit])
    visual = run_fold(train_rows, fit, check, tensors, native, True, [epoch])[epoch]
    old = read(BASE / "predictions.json")
    weights = retrieval(vectors[:, None, :], grams, rows, fit, check, priors(grams, fit))["nearest_9"]
    record(OUT, dev, old, codes, weights, visual, tree, chosen)
    if quality(chosen)[0] < quality(base)[0]:
        from evaluate_dfood_region_bags_calibration import OUT as CAL
        from infer_dfood_region_bags import OUT as BUNDLE
        from safetensors.torch import load_file
        from study_dfood_region_bags import RegionBags
        cal, regions, mask, whole = cached_views()
        cal_codes, cal_weights = masses_for(whole)
        if list(cal_codes) != codes:
            raise ValueError("Calibration label order differs")
        model = RegionBags(len(codes))
        model.load_state_dict(load_file(str(BUNDLE / "head.safetensors")))
        with torch.inference_mode():
            cal_visual = model.eval()(regions, mask, whole).sigmoid().numpy()
        folder = OUT / "calibration"
        folder.mkdir()
        record(folder, cal, read(CAL / "predictions.json"), codes, cal_weights, cal_visual, tree, chosen)


def record(directory, rows, baseline, codes, weights, visual, tree, chosen):
    lookup = {r["photo"]: r["suggestions"]["region_bags"] for r in baseline}
    prob = marginals(visual, tree, chosen[0])
    result = []
    for i, r in enumerate(rows):
        seen = lookup[r["photo"]]
        eligible = "plate_bbox" not in r or r["plate_bbox"] is not None
        control = proposals(codes, weights[i], visual[i], .55) if eligible else []
        if [(g["food_id"], g["estimated_g"]) for g in control] != [(g["food_id"], g["estimated_g"]) for g in seen]:
            raise ValueError("Frozen control did not reproduce")
        result.append({"photo": r["photo"], "person": r["group"], "meal": r["meal"],
                       "suggestions": {"incumbent": seen, "menu_graph": proposals(codes, weights[i], prob[i], chosen[1]) if eligible else []}})
    write_new(directory / "predictions.json", result)
    write_new(directory / "prediction_receipt.json", {"sha256": digest(directory / "predictions.json"), "selection": digest(OUT / "selection.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "score"))
    phase = parser.parse_args().phase
    if phase == "freeze":
        freeze()
    elif phase == "train":
        train()
    else:
        from score_dfood_photo_menus import main
        main(OUT)
        if (OUT / "calibration").is_dir():
            score(OUT / "calibration")
