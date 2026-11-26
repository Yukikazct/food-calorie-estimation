"""Score observed plain-rice weight outputs against the frozen same-image set."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean
from unicodedata import normalize


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/market_comparison_20261125"
LOCAL = ROOT / "runs/open_rice_weighed_v1/predictions.jsonl"
ROUTE = "existing_single_rgb_image"
WEIGHT_BASES = ("single_rgb_auto", "default", "manual", "unknown")
STATUSES = ("processed", "input_unsupported", "processing_failed", "not_tested")
RICE_NAMES = {"米饭", "米飯", "白饭", "白飯", "白米饭", "白米飯", "rice", "plain rice", "white rice",
              "cooked white rice", "steamed white rice", "steamed rice"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows, key):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an object for each indexed record")
        value = row.get(key)
        if not isinstance(value, str) or not value.strip() or value in result:
            raise ValueError(f"Missing or duplicate {key}: {value!r}")
        result[value] = row
    return result


def is_valid_grams(value, *, allow_zero=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value >= 0 if allow_zero else value > 0))


def load_cases(worklist, answer_key):
    work, answers = read_json(worklist), read_json(answer_key)
    if work["capture_route"] != ROUTE or answers["capture_route"] != ROUTE or work["source"] != answers["source"]:
        raise ValueError("Worklist and answer key must describe the same single-RGB benchmark")
    cases = indexed(work["cases"], "case_id")
    references = indexed(answers["cases"], "case_id")
    if not cases or cases.keys() != references.keys():
        raise ValueError("Worklist and answer key must contain exactly the same case IDs")
    indexed(cases.values(), "image_sha256")
    for case_id, case in cases.items():
        if digest(ROOT / case["image"]) != case["image_sha256"]:
            raise ValueError(f"Source image SHA-256 changed: {case_id}")
        reference = references[case_id]
        grams = reference["reference_rice_grams"]
        if not is_valid_grams(grams, allow_zero=True):
            raise ValueError(f"Invalid reference grams: {case_id}")
        case["reference_rice_grams"] = grams
        case["local_matched_rice_grams"] = reference["local_matched_rice_grams"]
    return cases


def local_predictions(cases, journal):
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    held_out = indexed((row for row in rows if row["role"] == "held_out"), "image_sha256")
    if held_out.keys() != {case["image_sha256"] for case in cases.values()}:
        raise ValueError("Local inference journal does not cover exactly the frozen held-out photos")
    observations = {}
    for case_id, case in cases.items():
        row = held_out[case["image_sha256"]]
        if (row["image"] != Path(case["image"]).stem or row["rice_grams"] != case["reference_rice_grams"]
                or row["matched_rice_grams"] != case["local_matched_rice_grams"]
                or any(not is_valid_grams(value) for value in row["matched_rice_grams"])):
            raise ValueError(f"Local prediction and frozen answer disagree: {case_id}")
        observations[case_id] = {
            "status": "processed", "items": [{"name": "米饭", "weights_g": {"single_rgb_auto": value}}
                                               for value in row["matched_rice_grams"]],
        }
    return {
        "product": "FoodCal", "platform": "macOS", "version": "FPB YOLOv12-S + Qwen3-VL-2B",
        "record_kind": "frozen_local_prediction_journal", "source_file": str(journal),
        "source_sha256": digest(journal), "observations": observations,
    }


def filled_text(record, field):
    value = record.get(field)
    return isinstance(value, str) and bool(value.strip())


def load_submission(path, cases, worklist_sha):
    record = read_json(path)
    if (not isinstance(record, dict) or type(record.get("schema_version")) is not int
            or record["schema_version"] != 1 or record.get("record_kind") != "observed_product"
            or record.get("capture_route") != ROUTE or record.get("worklist_sha256") != worklist_sha
            or not all(filled_text(record, field) for field in ("product", "version", "platform"))):
        raise ValueError(f"Expected a real product observation with the same worklist and capture route: {path}")
    observations = indexed(record["cases"], "case_id")
    for case_id, row in observations.items():
        if case_id not in cases or row.get("image_sha256") != cases[case_id]["image_sha256"]:
            raise ValueError(f"Product record has unknown case or mismatched image hash: {case_id}")
        status = row.get("status")
        items = row.get("items", [])
        if (status not in STATUSES or not isinstance(items, list) or (status != "processed" and items)
                or (status != "not_tested" and not filled_text(row, "evidence"))
                or (status in ("input_unsupported", "processing_failed") and not filled_text(row, "reason"))):
            raise ValueError(f"Incomplete or inconsistent observation: {case_id}")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid dish record: {case_id}")
            values = item.get("weights_g", {})
            if (not filled_text(item, "name") or not isinstance(values, dict) or set(values) - set(WEIGHT_BASES)
                    or any(not is_valid_grams(value) for value in values.values())):
                raise ValueError(f"Invalid dish name, weight basis or grams: {case_id}")
    return {"product": record["product"], "platform": record["platform"], "version": record["version"],
            "record_kind": record["record_kind"], "source_file": str(path), "source_sha256": digest(path),
            "observations": observations}


def as_plain_rice(name):
    return " ".join(normalize("NFKC", name).casefold().split()) in RICE_NAMES


def matched_weights(observation, basis):
    return [item["weights_g"][basis] for item in observation.get("items", [])
            if as_plain_rice(item["name"]) and basis in item.get("weights_g", {})]


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "fraction": numerator / denominator if denominator else None}


def weight_errors(predictions, references):
    residuals = [grams - references[case_id] for case_id, grams in predictions.items()]
    return {"n": len(residuals), "mae_g": mean(map(abs, residuals)) if residuals else None,
            "mean_signed_error_g": mean(residuals) if residuals else None}


def score_product(observations, positives, negatives):
    statuses = {case: observations.get(case, {}).get("status", "not_tested")
                for case in (*positives, *negatives)}
    processed_positives = [case for case in positives if statuses[case] == "processed"]
    processed_negatives = [case for case in negatives if statuses[case] == "processed"]
    counts = Counter(statuses.values())
    metrics, auto = {}, {}
    for basis in WEIGHT_BASES:
        weights = {case: matched_weights(observations[case], basis)
                   for case in (*processed_positives, *processed_negatives)}
        unique = {case: weights[case][0] for case in processed_positives if len(weights[case]) == 1}
        missing = [case for case in processed_positives if not weights[case]]
        ambiguous = [case for case in processed_positives if len(weights[case]) > 1]
        false_alarms = [case for case in processed_negatives if weights[case]]
        metrics[basis] = {
            "positive_unique_over_planned": rate(len(unique), len(positives)),
            "positive_unique_over_processed": rate(len(unique), len(processed_positives)),
            "positive_no_weight_case_ids": missing, "positive_ambiguous_case_ids": ambiguous,
            "positive_matched_case_ids": list(unique), "positive_matched_errors": weight_errors(unique, positives),
            "negative_false_weight_over_processed": rate(len(false_alarms), len(processed_negatives)),
            "negative_false_weight_case_ids": false_alarms,
        }
        if basis == "single_rgb_auto":
            auto = unique
    return {"status_counts": {state: counts[state] for state in STATUSES},
            "processed_positive": len(processed_positives), "processed_negative": len(processed_negatives),
            "case_status": statuses, "by_weight_basis": metrics}, auto


def score(cases, products):
    positives = {case_id: case["reference_rice_grams"] for case_id, case in cases.items()
                 if case["reference_rice_grams"] > 0}
    negatives = [case_id for case_id, case in cases.items() if case["reference_rice_grams"] == 0]
    products = indexed(products, "product")
    results, automatic = {}, {}
    for name, product in products.items():
        summary, automatic[name] = score_product(product["observations"], positives, negatives)
        results[name] = {**{key: value for key, value in product.items() if key != "observations"}, **summary}
    comparisons = []
    for left, right in combinations(products, 2):
        common = sorted(automatic[left].keys() & automatic[right].keys())
        errors = {name: weight_errors({case: automatic[name][case] for case in common}, positives)
                  for name in (left, right)}
        comparisons.append({"products": [left, right], "common_case_ids": common,
                            "common_over_planned_positive": rate(len(common), len(positives)),
                            "errors": errors})
    return {"planned": {"total": len(cases), "positive": len(positives), "true_zero": len(negatives)},
            "products": results, "paired_single_rgb_automatic": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=RUN / "same_image_worklist.json")
    parser.add_argument("--answer-key", type=Path, default=RUN / "same_image_answer_key.json")
    parser.add_argument("--local-journal", type=Path, default=LOCAL)
    parser.add_argument("--submission", type=Path, action="append", default=[], help="Real observed product JSON")
    parser.add_argument("--output", type=Path, help="Write a new JSON file instead of printing it")
    args = parser.parse_args()
    try:
        cases = load_cases(args.worklist, args.answer_key)
        worklist_sha = digest(args.worklist)
        products = [local_predictions(cases, args.local_journal)]
        products.extend(load_submission(path, cases, worklist_sha) for path in args.submission)
        report = {"capture_route": ROUTE, "worklist_sha256": worklist_sha,
                  "answer_key_sha256": digest(args.answer_key), "verified_image_files": len(cases),
                  **score(cases, products)}
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        else:
            print(payload, end="")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Cannot score same-image comparison: {error}\n")


if __name__ == "__main__":
    main()
