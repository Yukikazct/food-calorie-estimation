"""Fit a narrow tofu verifier without changing detector geometry or the global label set."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from prepare_dishseg_pilot import stable_key
from train_dish_crop_growth import GROWTH, checked_rows, load_previous, metrics, partition
from train_dish_crops import (DATA, DETECTOR_SHA, EPOCHS, ROOT, WEIGHTS, WEIGHTS_SHA, build_model, cache_crops, digest_file, fit,
                             frozen_predictions, infer, resolve_device, validate_data, write_json)


AUDIT = ROOT / "data/processed/dish_tofu_audit_v1"
TOFU = "Vegetarian-Tofu"
CONFUSERS = ("Vegetarian-BeanSprouts", "Vegetarian-Eggplant")
HARD = frozenset((*CONFUSERS, "Vegetarian-BeanSprouts-Greens", "Vegetarian-Chili-Eggplant", "Staple-Noodles",
                  "Staple-Vermicelli", "Vegetarian-ChineseCabbage-Vermicelli", "MeatOnly-Bloodcurd",
                  "Vegetarian-ShiitakeMushroom", "Staple-Flatbread"))
BINARY = ("other", "tofu")
MIN_POSITIVES = 20
MIN_RECALL_GAIN = .06
MAX_PRECISION_DROP = .03
MAX_NAMED_F1_DROP = .02
PROMOTE = (.65, .72, .8, .86, .91, .95, .98)
VETO = (0., .15, .25)
BASE_MIN = (.025, .08, .15)


def samples(original, extra, focus):
    positives, negatives = [], []
    roots = {str(DATA): original, str(GROWTH): extra}
    for root, rows in roots.items():
        for row in rows:
            for index, item in enumerate(row["objects"]):
                label = item["source_label"]
                record = (root, row, index)
                if label == TOFU:
                    positives.append(record)
                elif "tofu" not in label.casefold():
                    negatives.append(record)
    limit = 3 * len(positives)
    if not positives or len(negatives) < limit:
        raise ValueError("Not enough clean positive or negative source labels")
    order = lambda record: stable_key(f"tofu-check/{record[1]['id']}/{record[2]}")
    negatives.sort(key=order)
    hard_ids = []
    if focus:
        hard_ids = [index for index, (_, row, item) in enumerate(negatives) if row["objects"][item]["source_label"] in HARD]
        hard_ids = hard_ids[:limit * 2 // 3]
    reserved = set(hard_ids)
    easy_ids = [index for index in range(len(negatives)) if index not in reserved][:limit - len(reserved)]
    picks = {root: {} for root in roots}
    n_hard = 0
    for root, row, index in sorted(positives + [negatives[index] for index in hard_ids + easy_ids], key=order):
        item = row["objects"][index]
        n_hard += item["source_label"] in HARD
        picks[root].setdefault(row["id"], {**row, "objects": []})["objects"].append(
            {**item, "class_id": int(item["source_label"] == TOFU), "box_index": index})
    cubes, labels = zip(*(cache_crops(list(rows.values()), Path(root), "objects") for root, rows in picks.items()), strict=True)
    return torch.cat(cubes), torch.cat(labels), {"positives": len(positives), "negatives": limit, "hard": n_hard,
               "cases": {root: [{"id": row["id"], "box_indices": [item["box_index"] for item in row["objects"]]}
                                for row in rows.values()] for root, rows in picks.items()}}


def specialist_scores(base, specialist, labels, base_cut, promote, veto, base_min):
    other, tofu = labels.index("other_dish"), labels.index(TOFU)
    confidence, initial = base.max(dim=1)
    initial = torch.where(confidence >= base_cut, initial, other)
    confusable = initial == other
    for name in CONFUSERS:
        confusable |= initial == labels.index(name)
    promoted = (specialist >= promote) & (base[:, tofu] >= base_min) & confusable
    rejected = (initial == tofu) & (specialist < veto)
    result = torch.where(promoted, tofu, torch.where(rejected, other, initial))
    return one_hot(result, len(labels))


def review(before, after):
    baseline, candidate = before["overall"], after["overall"]
    old_tofu, new_tofu = baseline["per_label"][TOFU], candidate["per_label"][TOFU]
    precision_delta = (new_tofu["precision"] or 0.) - (old_tofu["precision"] or 0.)
    recall_delta = (new_tofu["recall"] or 0.) - (old_tofu["recall"] or 0.)
    f1_delta = (candidate["named_all_boxes"]["f1"] or 0.) - (baseline["named_all_boxes"]["f1"] or 0.)
    supported = old_tofu["targets"] >= MIN_POSITIVES
    passed = (supported and recall_delta >= MIN_RECALL_GAIN and precision_delta >= -MAX_PRECISION_DROP
              and f1_delta >= -MAX_NAMED_F1_DROP)
    return {"passed": passed, "supported": supported, "tofu_precision_delta": precision_delta,
            "tofu_recall_delta": recall_delta, "named_f1_delta": f1_delta}


def select(rows, labels, base, scores, base_cut):
    groups = partition(rows)
    reference = metrics(rows, groups, labels, base, "replace", base_cut)
    grid = []
    for name, values in scores.items():
        for promote in PROMOTE:
            for veto in VETO:
                for base_min in BASE_MIN:
                    converted = specialist_scores(base, values, labels, base_cut, promote, veto, base_min)
                    report = metrics(rows, groups, labels, converted, "replace")
                    grid.append({"arm": name, "policy": (promote, veto, base_min), "report": report, "comparison": review(reference, report)})
    best = max(grid, key=lambda item: (item["comparison"]["passed"],
                                      item["comparison"]["tofu_precision_delta"] >= -MAX_PRECISION_DROP,
                                      item["comparison"]["named_f1_delta"] >= -MAX_NAMED_F1_DROP,
                                      item["comparison"]["tofu_recall_delta"], item["comparison"]["named_f1_delta"]))
    return reference, best, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", default=str(AUDIT))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    audit = (ROOT / args.audit).resolve()
    torch.set_num_threads(5)
    device = resolve_device(args.device)
    pilot, manifest = validate_data()
    labels = pilot["labels"]
    growth = json.loads((GROWTH / "protocol.json").read_text())
    locked = json.loads((audit / "protocol.json").read_text())
    if (growth["base_manifest_sha256"] != pilot["manifest_sha256"] or locked["base_manifest_sha256"] != pilot["manifest_sha256"]
            or locked["prior_manifests"]["dish_crop_growth_v1/additional.json"] != growth["sha256"]["additional.json"]
            or locked["labels"] != labels or digest_file(WEIGHTS) != WEIGHTS_SHA):
        raise ValueError("Training data, audit or initialization changed")
    original = [row for row in manifest if row["split"] == "train"]
    extra = checked_rows(GROWTH / "additional.json", growth["sha256"]["additional.json"], GROWTH)
    if not {row["group"] for row in extra} <= set(pilot["train_groups"]):
        raise ValueError("Additional train photos use a held-out prefix")
    base, (base_rule, base_cut), base_sha = load_previous(labels, device)
    if base_rule != "replace":
        raise ValueError("Base classifier policy changed")
    output.mkdir()
    write_json(output / "protocol.json", {"data_sha256": digest_file(audit / "protocol.json"), "device": str(device),
               "script_sha256": digest_file(Path(__file__)), "base_sha256": base_sha, "base_cut": base_cut,
               "detector_sha256": DETECTOR_SHA, "weights_sha256": WEIGHTS_SHA, "epochs": EPOCHS,
               "recipe_script_sha256": digest_file(Path(fit.__code__.co_filename)), "target": TOFU, "hard_negatives": sorted(HARD),
               "ambiguous_variants": "Other source labels containing tofu are not used as binary negatives",
               "minimum_support": MIN_POSITIVES, "minimum_recall_gain": MIN_RECALL_GAIN, "maximum_precision_drop": MAX_PRECISION_DROP,
               "maximum_named_f1_drop": MAX_NAMED_F1_DROP, "promote_grid": PROMOTE, "veto_grid": VETO, "base_min_grid": BASE_MIN})
    development = frozen_predictions([row for row in manifest if row["split"] == "val"], DATA, device, output)
    dev_crops, _ = cache_crops(development, DATA, "predictions")
    base_dev = infer(base, dev_crops, device)
    dev_scores, arms = {}, {}
    for name in ("mixed_negatives", "hard_negatives"):
        crops, classes, counts = samples(original, extra, name == "hard_negatives")
        model, loss = fit(crops, classes, BINARY, "frozen_plain", device)
        del crops, classes
        dev_scores[name] = infer(model, dev_crops, device)[:, 1]
        checkpoint = output / f"{name}.pt"
        torch.save(model.cpu().state_dict(), checkpoint)
        arms[name] = {**counts, "loss": loss, "sha256": digest_file(checkpoint)}
    reference, selected, grid = select(development, labels, base_dev, dev_scores, base_cut)
    write_json(output / "development.json", {"base": reference, "selected": selected, "grid": grid, "training": arms})
    print(f"Locked {selected['arm']} policy {selected['policy']}: {selected['comparison']}", flush=True)
    model = build_model(len(BINARY))
    checkpoint = output / f"{selected['arm']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    audits = {}
    for key in ("prefixed", "numeric"):
        rows = checked_rows(audit / f"{key}.json", locked["strata"][key]["sha256"], audit)
        if {row["group"] for row in rows} & set(pilot["train_groups"]):
            raise ValueError("Audit photos overlap train prefixes")
        rows = frozen_predictions(rows, audit, device, output)
        crops, _ = cache_crops(rows, audit, "predictions")
        scores, tofu = infer(base, crops, device), infer(model, crops, device)[:, 1]
        converted = specialist_scores(scores, tofu, labels, base_cut, *selected["policy"])
        groups = partition(rows)
        before = metrics(rows, groups, labels, scores, "replace", base_cut)
        after = metrics(rows, groups, labels, converted, "replace")
        audits[key] = {"base": before, "specialist": after, "comparison": review(before, after),
                       "detector": metrics(rows, groups, labels)}
        write_json(output / f"{key}_boxes.json", rows)
        torch.save({"base": scores, "tofu": tofu}, output / f"{key}_scores.pt")
        print(key, audits[key]["comparison"], flush=True)
    write_json(output / "metrics.json", {"strata": audits,
               "passed_all": selected["comparison"]["passed"] and all(audit["comparison"]["passed"] for audit in audits.values())})


if __name__ == "__main__":
    main()
