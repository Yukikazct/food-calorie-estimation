"""Recompute coverage, same-dish gram errors and train-only baselines for direct VLM outputs."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median

from benchmark_direct_vlm_mass import ARMS, ECUST_NAMES, OUT, ROOT, digest, dump, normalize_name, parse, read, references


def group_medians(observations):
    by_group = defaultdict(list)
    for group, name, g in observations:
        by_group[group, name].append(g)
    by_class = defaultdict(list)
    for (_, name), values in by_group.items():
        by_class[name].append(median(values))
    return {name: median(values) for name, values in by_class.items()}, median([v for values in by_class.values() for v in values])


def summed_portions(rows):
    counted = defaultdict(float)
    for name, grams in rows:
        counted[normalize_name(name)] += float(grams)
    if not counted or any(not math.isfinite(v) or v <= 0 for v in counted.values()):
        raise ValueError("Invalid measured target")
    return dict(counted)


def ground_truth():
    photos, names, splits, meals, records = references()
    dfood = {i: summed_portions((names[p["food_id"]], p["grams"]) for p in row["portions"]) for i, row in photos.items()}
    dtrain = [(meals[i], name, grams) for i in splits["train"] for name, grams in dfood[i].items()]
    observations = defaultdict(list)
    groups = {}
    roles = {}
    for r in records:
        i = Path(r["image_path"]).name
        observations[i].append((ECUST_NAMES[r["class_name"]], float(r["measured_grams"])))
        if groups.setdefault(i, r["physical_group_id"]) != r["physical_group_id"] or roles.setdefault(i, r["split"]) != r["split"]:
            raise ValueError("ECUST image identity spans splits or physical groups")
    ecust = {i: summed_portions(p) for i,p in observations.items()}
    etrain = [(groups[i], name, grams) for i in ecust if roles[i] == "train" for name,grams in ecust[i].items()]
    return {"dfood": dfood, "ecust": ecust}, {"dfood": group_medians(dtrain), "ecust": group_medians(etrain)}


def indexed(path):
    return {(r["source"], r["id"], r["arm"]): r for r in [json.loads(line) for line in path.read_text().splitlines()]}


def score_cards(plan, predictions, truth, baselines, protocol_hash):
    rows, cards = [], []
    for sample in plan["sample"]:
        source, i = sample["source"], sample["id"]
        target = truth[source][i]
        if set(target) != {normalize_name(n) for n in sample["names"]}:
            raise ValueError("Label names and frozen oracle inputs differ")
        for arm in ARMS:
            result = predictions[source, i, arm]
            if result["protocol_sha256"] != protocol_hash or result["parsed"] != parse(result["raw"]):
                raise ValueError("Prediction journal and protocol/parser do not match")
            values = defaultdict(list)
            for item in result["parsed"]["items"]:
                values[item["name"]].append(item["grams"])
            common = {"source": source, "id": i, "arm": arm, "cluster": sample["cluster"], "group": sample["group"]}
            cards.append({**common, "schema_valid": result["parsed"]["schema_valid"], "reported_dishes": len(values),
                          "matched_names": len(set(values) & set(target)), "unknown_names": sorted(set(values)-set(target)),
                          "negative_rice": "米饭" not in target, "says_rice": "米饭" in values,
                          "false_rice_weight": "米饭" not in target and any(v is not None for v in values.get("米饭", [])),
                          "seconds": result["seconds"]})
            trained, global_prior = baselines[source]
            for name, actual in sorted(target.items()):
                returned = values.get(name, [])
                pred = returned[0] if len(returned) == 1 else None
                rows.append({**common, "dish": name, "actual": actual, "predicted": pred,
                             "status": "estimated" if pred is not None else "ambiguous" if len(returned)>1 else "abstained" if returned else "unmatched",
                             "class_median": trained.get(name, global_prior), "global_median": global_prior,
                             "class_seen_in_training": name in trained})
    return rows, cards


def mean_or_none(values):
    return mean(values) if values else None


def errors(rows, key, truth="actual"):
    if not rows:
        return None
    differences = [r[key] - r[truth] for r in rows]
    absolute = [abs(delta) for delta in differences]
    return {"n": len(rows), "mae": mean(absolute), "median_absolute_error": median(absolute),
            "mean_signed_error": mean(differences), "wape": sum(absolute) / sum(r[truth] for r in rows),
            "within_25_grams": sum(v <= 25 for v in absolute) / len(rows),
            "within_25_percent": sum(err <= .25 * r[truth] for err,r in zip(absolute, rows)) / len(rows)}


def paired_cluster_delta(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["cluster"]].append(abs(r["predicted"]-r["actual"]) - abs(r["class_median"]-r["actual"]))
    diffs = [mean(values) for _,values in sorted(grouped.items())]
    if not diffs:
        return None
    rng = random.Random(42)
    bootstrap = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return {"clusters": len(diffs), "mean_delta_vlm_minus_class_median_grams": mean(diffs),
            "95pct_percentile_cluster_bootstrap": [bootstrap[49], bootstrap[1949]] if len(diffs)>1 else None}


def summarize(rows, cards):
    paired = [r for r in rows if r["predicted"] is not None]
    matched = sum(c["matched_names"] for c in cards)
    n_reported = sum(c["reported_dishes"] for c in cards)
    return {"photos": len(cards), "clusters": len({r["cluster"] for r in rows}), "measured_dishes": len(rows),
            "matched_weight_count": len(paired), "weight_coverage": len(paired) / len(rows) if rows else None,
            "refusals_and_misses": dict(Counter(r["status"] for r in rows)), "invalid_schema_photos": sum(not c["schema_valid"] for c in cards),
            "source_dish_name_precision": matched/n_reported if n_reported else None, "source_dish_name_recall": matched/len(rows) if rows else None,
            "unmatched_output_names": sum(len(c["unknown_names"]) for c in cards), "reported_dishes": n_reported,
            "vlm_paired": errors(paired, "predicted"), "class_median_same_pairs": errors(paired, "class_median"),
            "global_median_same_pairs": errors(paired, "global_median"), "class_median_all": errors(rows, "class_median"),
            "global_median_all": errors(rows, "global_median"), "unseen_training_classes_targets": sum(not r["class_seen_in_training"] for r in rows),
            "paired_cluster_delta": paired_cluster_delta(paired), "mean_inference_seconds": mean_or_none([c["seconds"] for c in cards])}


def rice_results(rows, cards):
    prior_file = ROOT / "runs/open_rice_weighed_v1/predictions.jsonl"
    deployed = {r["image"]: r for r in [json.loads(s) for s in prior_file.read_text().splitlines()] if r["role"] == "held_out"}
    report = {"production_journal_sha256": digest(prior_file)}
    for arm in ARMS:
        positives = [r for r in rows if r["source"] == "dfood" and r["arm"] == arm and r["dish"] == "米饭"]
        dcards = [c for c in cards if c["source"] == "dfood" and c["arm"] == arm]
        negative = [c for c in dcards if c["negative_rice"]]
        point = [r for r in positives if r["predicted"] is not None]
        same = []
        support = 0
        for r in positives:
            p = deployed[r["id"]]
            if p["rice_grams"] != r["actual"] or p["participant"] != r["cluster"] or p["meal"] != r["group"]:
                raise ValueError("Published production rice comparison target differs")
            hints = p["matched_rice_grams"]
            if len(hints) == 1:
                support += 1
                if r["predicted"] is not None:
                    same.append({**r, "deployed": hints[0]})
        report[arm] = {"positive_images": len(positives), "negative_images": len(negative), "vlm_paired": errors(point,"predicted"),
                       "weight_coverage": len(point)/len(positives), "negative_predicting_rice": sum(c["says_rice"] for c in negative),
                       "negative_reporting_rice_grams": sum(c["false_rice_weight"] for c in negative),
                       "class_median_same_pairs": errors(point,"class_median"), "class_median_all": errors(positives,"class_median"),
                       "production_positive_weight_count": support, "intersection_n": len(same), "intersection_vlm": errors(same,"predicted"),
                       "intersection_deployed": errors(same,"deployed"), "intersection_class_median": errors(same,"class_median")}
    return report


def report(out, truth, baselines):
    protocol_file = out / "protocol.json"
    plan = read(protocol_file)
    raw = out / "predictions.jsonl"
    predictions = indexed(raw)
    if len(predictions) != len(plan["sample"]) * len(ARMS) or len(raw.read_text().splitlines()) != len(predictions):
        raise ValueError("Prediction jobs incomplete or duplicated")
    rows, cards = score_cards(plan, predictions, truth, baselines, digest(protocol_file))
    results = {}
    for source in sorted({r["source"] for r in rows}):
        results[source] = {arm: summarize([r for r in rows if r["arm"] == arm and r["source"] == source],
                                           [c for c in cards if c["arm"] == arm and c["source"] == source]) for arm in ARMS}
    metrics = {"protocol_sha256": digest(protocol_file), "predictions_sha256": digest(raw), "sources": results,
               "alias_policy": "Exact names and published aliases only. Related unlisted expressions and granularity mismatches can lower automatic matching.",
               "uncertainty": "Descriptive 2000-resample cluster percentile interval on participant- or physical-group-balanced paired MAE differences. Negative favors VLM.",
               "scope": "Given_names supplies source-correct dishes and cannot represent automatic classification. This pretrained model's original image-level pretraining membership is not known. Grams are benchmark outputs, not verified calories."}
    if "dfood" in results:
        metrics["rice"] = rice_results(rows, cards)
    dump(out / "paired_dishes.json", rows)
    dump(out / "recognition.json", cards)
    dump(out / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    print(json.dumps({source:{arm:(s["matched_weight_count"], s["measured_dishes"], s["vlm_paired"]["mae"] if s["vlm_paired"] else None)
                              for arm,s in rows.items()} for source,rows in report(OUT, *ground_truth())["sources"].items()}, indent=2))
