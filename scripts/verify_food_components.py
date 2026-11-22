"""Independently reconstruct measured group targets and saved model metrics.

Uses Decimal source parsing and direct arithmetic, not the preparer's grouping
function or trainer's metric implementation. A few full RGB reruns verify the
feature-cache path; this is not an independent canteen evaluation.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch

from foodcal.components import load_component_checkpoint
from foodcal.mass import mass_transform


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(data_dir):
    protocol = json.loads((data_dir / "protocol.json").read_text())
    for source in protocol["sources"]:
        require(digest(source["path"]) == source["sha256"], "Original ingredient/manifest source changed")
    require(digest(data_dir / "records.jsonl") == protocol["records_sha256"], "Records changed")
    require(digest(data_dir / "taxonomy.json") == protocol["taxonomy_sha256"], "Taxonomy changed")
    original = {row["dish_id"]: row for row in csv.DictReader(open(protocol["sources"][0]["path"]))}
    records = [json.loads(line) for line in (data_dir / "records.jsonl").read_text().splitlines()]
    require(len(records) == len(original) == len({row["dish_id"] for row in records}), "Lost/duplicate meal IDs")
    taxonomy = json.loads((data_dir / "taxonomy.json").read_text())
    groups = [row["id"] for row in taxonomy["food_groups"]]
    source_rows = {}
    for source in protocol["sources"][1:]:
        for row in csv.reader(open(source["path"])):
            require(row[0] not in source_rows, "Duplicate original meal ID")
            source_rows[row[0]] = row
    train_ids, names = set(), {}
    grouped_splits, image_splits = {}, {}
    anomalies = 0
    for row in records:
        old = original[row["dish_id"]]
        for key in ("dish_id", "image_path", "sha256", "split", "official_split", "group_id", "capture_session"):
            require(row[key] == old[key], "Changed existing split/image/source group")
        for table, key in ((grouped_splits, row["group_id"]), (image_splits, row["sha256"])):
            require(key not in table or table[key] == row["split"], "Duplicate/group crossed data splits")
            table[key] = row["split"]
        raw = source_rows[row["dish_id"]]
        measured = [Decimal(0) for _ in groups]
        require(Decimal(raw[2]) == Decimal(str(row["total_mass_grams"])), "Wrong total grams")
        raw_ingredients = []
        for start in range(6, len(raw), 7):
            identifier, name, value = raw[start:start + 3]
            grams = Decimal(value)
            require(grams.is_finite() and grams >= 0, "Invalid original measured grams")
            names.setdefault(identifier, name)
            require(names[identifier] == name, "Inconsistent source ID/name")
            entry = taxonomy["ingredient_mapping"].get(identifier)
            group = entry["group_id"] if entry is not None else "other"
            if entry is not None:
                require(entry["name"] == name, "Wrong mapping name")
            if row["split"] == "train":
                train_ids.add(identifier)
            measured[groups.index(group)] += grams
            raw_ingredients.append((identifier, name, grams))
        require(len(raw_ingredients) == len(row["ingredients"]), "Lost ingredient block")
        for raw_item, item in zip(raw_ingredients, row["ingredients"]):
            require(raw_item[:2] == (item["id"], item["name"])
                    and abs(raw_item[2] - Decimal(str(item["grams"]))) < Decimal("0.00001"), "Changed original ingredient mass")
        require(len(row["masses_grams"]) == len(measured), "Wrong group vector")
        require(all(abs(float(a) - b) < .00001 for a, b in zip(measured, row["masses_grams"])), "Wrong group gram aggregation")
        component_sum = sum(measured)
        require(abs(float(component_sum) - row["component_mass_sum_grams"]) < .00001, "Wrong target share denominator")
        difference = component_sum - Decimal(raw[2])
        require(abs(float(difference) - row["balance_difference_grams"]) < .00001, "Changed mass balance")
        anomalies += abs(difference) > Decimal("0.01")
    require(train_ids == set(taxonomy["ingredient_mapping"]), "Taxonomy includes IDs not observed in train")
    return records, groups, {"records": len(records), "groups": len(groups),
                             "splits": dict(Counter(row["split"] for row in records)),
                             "training_ingredient_ids": len(train_ids), "balance_anomalies": anomalies,
                             "all_raw_ingredient_grams_reconstructed": True,
                             "original_splits_and_groups_preserved": True}


def check_predictions(path, rows, groups, threshold, mean_shares):
    saved = np.load(path, allow_pickle=False)
    require(set(saved["dish_ids"].tolist()) == set(rows), "Prediction IDs differ from fixed split")
    identifiers = saved["dish_ids"].tolist()
    require(len(identifiers) == len(set(identifiers)), "Duplicate prediction rows")
    truth = np.asarray([rows[key]["masses_grams"] for key in identifiers], dtype=np.float64)
    np.testing.assert_allclose(saved["measured_grams"], truth, atol=.00001, rtol=0)
    shares = np.asarray(saved["predicted_shares"], dtype=np.float64)
    totals = np.asarray(saved["predicted_total_grams"], dtype=np.float64)
    require(shares.shape == truth.shape and np.isfinite(shares).all() and (shares >= 0).all(), "Invalid shares")
    np.testing.assert_allclose(shares.sum(1), 1., atol=.00001, rtol=0)
    predicted = shares * totals[:, None]
    baseline = np.asarray(mean_shares)[None, :] * totals[:, None]
    np.testing.assert_allclose(saved["predicted_grams"], predicted, atol=.001, rtol=0)
    np.testing.assert_allclose(saved["baseline_grams"], baseline, atol=.001, rtol=0)
    errors = [math.fsum(abs(float(a) - float(b)) for a, b in zip(p, t)) for p, t in zip(predicted, truth)]
    base_errors = [math.fsum(abs(float(a) - float(b)) for a, b in zip(p, t)) for p, t in zip(baseline, truth)]
    tp = fp = fn = 0
    for share, measured in zip(shares, truth):
        for group, estimate, grams in zip(groups, share, measured):
            if group == "other":
                continue
            positive, guessed = grams >= 5, estimate >= threshold
            tp += bool(positive and guessed)
            fp += bool(not positive and guessed)
            fn += bool(positive and not guessed)
    return {"count": len(truth), "group_l1_mae_grams": math.fsum(errors) / len(errors),
            "baseline_group_l1_mae_grams": math.fsum(base_errors) / len(base_errors),
            "display_presence": {"tp": tp, "fp": fp, "fn": fn, "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn)}}, identifiers, shares, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/nutrition5k_components_v1")
    parser.add_argument("--run", default="runs/food_components_v1")
    parser.add_argument("--checkpoint", default="models/food_components/best.pt")
    parser.add_argument("--output", default="runs/food_components_v1/independent_verification.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data_dir, run = Path(args.data), Path(args.run)
    records, groups, data_evidence = reconstruct(data_dir)
    model, metadata = load_component_checkpoint(args.checkpoint)
    require(digest(args.checkpoint) == digest(run / "best.pt"), "Deployment differs from frozen selection")
    train = np.asarray([row["masses_grams"] for row in records if row["split"] == "train"], dtype=np.float64)
    mean = (train / train.sum(1, keepdims=True)).mean(0)
    np.testing.assert_allclose(mean, metadata["train_mean_shares"], atol=1e-10, rtol=0)
    for key, filename in (("records_sha256", "records.jsonl"), ("taxonomy_sha256", "taxonomy.json")):
        require(metadata[key] == digest(data_dir / filename), "Checkpoint target source differs")
    cache = torch.load("runs/food_mass_v1/features.pt", weights_only=True, map_location="cpu")
    require(set(cache["splits"]) == {"train", "val"}, "Test features found in training cache")
    indices = {key: n for n, key in enumerate(cache["dish_ids"])}
    metrics, reruns = {}, []
    for split, filename in (("val", "validation_predictions.npz"), ("test", "test_predictions.npz")):
        rows = {row["dish_id"]: row for row in records if row["split"] == split}
        stats, ids, shares, totals = check_predictions(run / filename, rows, groups, metadata["display_share_threshold"], mean)
        metrics[split] = stats
        if split == "val":
            require(abs(stats["group_l1_mae_grams"] - metadata["validation"]["group_l1_mae_grams"]) < .001, "Saved validation score differs")
            x = cache["features"][[indices[key] for key in ids]].float()
            with torch.inference_mode():
                fresh_totals, fresh_shares = model.decompose_features(x)
            np.testing.assert_allclose(fresh_totals.numpy(), totals, atol=.001, rtol=0)
            np.testing.assert_allclose(fresh_shares.numpy(), shares, atol=.00001, rtol=0)
        for n in (0, len(ids) // 2, len(ids) - 1):
            row = rows[ids[n]]
            require(digest(row["image_path"]) == row["sha256"], "Rerun RGB source changed")
            with Image.open(row["image_path"]) as image, torch.inference_mode():
                total, share = model(mass_transform()(image).unsqueeze(0))
            np.testing.assert_allclose(total.numpy()[0], totals[n], atol=.001, rtol=0)
            np.testing.assert_allclose(share.numpy()[0], shares[n], atol=.00001, rtol=0)
            reruns.append({"dish_id": ids[n], "split": split, "total_grams": float(total[0])})
    report = {"passed": True, "scope": "Independent source/target reconstruction, train/val/test IDs, train-only mean share baseline, saved metric arithmetic, all validation cached-feature predictions, six original RGB reruns. Does not establish ordinary Chinese dish or instance mass accuracy.",
              "data": data_evidence, "metrics": metrics, "rgb_reruns": reruns,
              "deployment_selection": "Validation only; final test reported without changing model or threshold",
              "checkpoint_sha256": digest(args.checkpoint), "verifier_sha256": digest(__file__)}
    target = Path(args.output)
    require(not target.exists(), "Preserve existing independent verification; choose another output")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
