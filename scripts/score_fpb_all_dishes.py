"""Score every positive weighed FPB dish and every unmatched weight estimate on a locked cohort."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.runtime import file_sha256
from replay_fpb_medium_all_dishes import OUT as MEDIUM
from replay_fpb_open_web import DEFAULT as OPEN
from score_fpb_open_web import agreements
from study_fpb_detected_mass import DETECTOR, external_rows, match, read
from verify_fpb_web_fusion import DEFAULT as CPU, checked_archive, store

OUT = ROOT / "runs/fpb_all_dishes_v1/scores"
COUNTS = ("boxes", "positive", "predicted_boxes", "estimated_boxes", "matched_positive",
          "missed_positive", "unmatched_estimates", "matched_unknown_weight")
LOSSES = ("matched_error_g", "missed_mass_g", "spurious_mass_g")


def checked(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Changed evidence at {path}")
    return read(path)


def indexed(rows, references, verify_sha=True):
    records = {row["photo"]: row for row in rows}
    if len(records) != len(rows) or records.keys() != references.keys():
        raise ValueError("Missing, repeated or unexpected photo")
    if verify_sha and any(row["sha256"] != references[k]["sha256"] for k, row in records.items()):
        raise ValueError("Image content differs")
    return records


def checked_predictions(folder):
    lock = read(folder / "lock.json")
    plan = checked(folder / "plan.json", lock["plan_sha256"])
    rows = checked(folder / "predictions.json", lock["predictions_sha256"])
    return plan, rows


def number(value):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        raise ValueError(f"Invalid gram estimate {value!r}")
    return value


def score_photo(ref, amounts, assignment):
    """One-to-one geometry is fixed before checking mass; negative source weights stay unknown."""
    truth = ref["truth"]
    actual = [number(r["measured_grams"]) for r in truth]
    predicted = [number(v) for v in amounts]
    by_truth = dict(assignment)
    used = set(by_truth.values())
    if len(assignment) != len(by_truth) or len(used) != len(by_truth):
        raise ValueError("Expected a one-to-one assignment")
    paired, missed = {}, []
    unknown = 0
    for i, grams in enumerate(actual):
        estimate = predicted[by_truth[i]] if i in by_truth else None
        if grams is None:
            unknown += estimate is not None
        elif estimate is None:
            missed.append(grams)
        else:
            paired[i] = abs(grams - estimate)
    spurious = [g for j, g in enumerate(predicted) if g is not None and j not in used]
    return {
        "photo": ref["photo"], "group": ref["group"],
        "boxes": len(truth), "positive": sum(g is not None for g in actual),
        "predicted_boxes": len(predicted), "estimated_boxes": sum(g is not None for g in predicted),
        "matched_positive": len(paired), "missed_positive": len(missed),
        "unmatched_estimates": len(spurious), "matched_unknown_weight": unknown,
        "matched_error_g": sum(paired.values()), "missed_mass_g": sum(missed), "spurious_mass_g": sum(spurious),
        "matched_absolute_errors_by_truth_index": paired,
    }


def native_arm(ref, regions, field):
    for region in regions:
        box = region["bbox"]
        if (type(region["source_class_id"]) is not int or not 0 <= region["source_class_id"] < 138
                or len(box) != 4 or not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in box)
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError("Expected a released FPB class ID and normalized xyxy box")
    pairs = match(ref["truth"], regions)
    return score_photo(ref, [row[field] for row in regions], [(r["truth"], r["guess"]) for r in pairs])


def open_arms(ref, record):
    visible = [r for r in record["regions"] if r["region"].get("mass_estimate")]
    sourced = [r for r in visible if r.get("fusion") and "error" not in r["fusion"]]
    original = [r["region"]["mass_estimate"]["grams_estimate"] for r in visible]
    if_sourced = [(r["fusion"]["estimated_g"] if r in sourced else grams)
                  for r, grams in zip(visible, original, strict=True)]
    pairs = [(i, j) for i, j, _ in agreements(ref["truth"], visible)]
    return {
        "historical_open_original": score_photo(ref, original, pairs),
        "historical_open_adopt_fusion_if_sourced": score_photo(ref, if_sourced, pairs),
        "historical_open_sourced_fusion_only": score_photo(
            ref, [r["fusion"]["estimated_g"] for r in sourced],
            [(i, j) for i, j, _ in agreements(ref["truth"], sourced)]),
    }


def summary(rows):
    totals = {k: sum(r[k] for r in rows) for k in (*COUNTS, *LOSSES)}
    n = totals["positive"]
    return {
        **totals, "photos": len(rows), "groups": len({r["group"] for r in rows}),
        "photos_with_a_positive_match": sum(r["matched_positive"] > 0 for r in rows),
        "positive_coverage": totals["matched_positive"] / n,
        "matched_only_mae_g": totals["matched_error_g"] / totals["matched_positive"] if totals["matched_positive"] else None,
        "target_mae_misses_zero_g": (totals["matched_error_g"] + totals["missed_mass_g"]) / n,
        "absolute_mass_error_including_false_positives_per_positive_g": sum(totals[k] for k in LOSSES) / n,
    }


def comparison(trial, baseline):
    # Draw physical-source groups with replacement and keep all their views and boxes together.
    grouped = defaultdict(lambda: np.zeros(4))
    for a, b in zip(trial, baseline, strict=True):
        if (a["photo"], a["group"], a["positive"]) != (b["photo"], b["group"], b["positive"]):
            raise ValueError("Arms must share photo, group and denominator")
        both = a["matched_absolute_errors_by_truth_index"].keys() & b["matched_absolute_errors_by_truth_index"].keys()
        common_delta = sum(a["matched_absolute_errors_by_truth_index"][i] - b["matched_absolute_errors_by_truth_index"][i]
                           for i in both)
        delta = sum(a[k] - b[k] for k in LOSSES)
        grouped[a["group"]] += (delta, a["positive"], common_delta, len(both))
    groups = np.stack([grouped[k] for k in sorted(grouped)])
    rows = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    samples = groups[rows].sum(axis=1)
    def paired(offset):
        numerator, count = groups[:, offset:offset+2].sum(axis=0)
        eligible = samples[:, offset+1] > 0
        draws = samples[eligible, offset] / samples[eligible, offset+1]
        return {"count": int(count), "delta_g": numerator / count if count else None,
                "group_bootstrap_95_g": np.quantile(draws, [.025, .975]).tolist() if len(draws) else None}
    return {"all_dishes_including_false_positives": paired(0), "common_positive_matches": paired(2)}


def save(path, value):
    encoded = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read(path) != encoded:
            raise ValueError(f"Scoring evidence differs from {path}; use a fresh output directory")
    else:
        store(path, encoded)


def run(output, web_predictions, medium):
    archive = checked_archive()
    references = {r["photo"]: r for r in read(archive)}
    names = {int(i): name for i, name in read(DETECTOR / "config.json")["id2label"].items()}
    original = indexed(list(external_rows(names)), references)
    if any(ref["truth"] != original[k]["truth"] or ref["group"] != original[k]["group"] for k, ref in references.items()):
        raise ValueError("Archived classes, boxes, grouping or measured grams differ from the original data")
    cpu_plan, cpu_rows = checked_predictions(CPU)
    indexed(cpu_plan["cohort"], references)
    cpu = indexed(cpu_rows, references, verify_sha=False)
    open_lock = read(OPEN / "lock.json")
    checked(OPEN / "plan.json", open_lock["plan_sha256"])
    if set(open_lock["records"]) != {r["sha256"] for r in references.values()}:
        raise ValueError("Historical open web records do not cover the same photos")
    files = [archive, CPU / "lock.json", OPEN / "lock.json"]
    m = None
    if medium:
        _, m_rows = checked_predictions(medium)
        m = indexed(m_rows, references)
        files.append(medium / "lock.json")
    web = indexed(read(web_predictions), references) if web_predictions else None
    if web_predictions:
        files.append(web_predictions)
    by_arm = defaultdict(list)
    for k, ref in references.items():
        regions = cpu[k]["guesses"]
        records = {"released_S": native_arm(ref, regions, "grams_estimate"),
                   "frozen_native_fusion": native_arm(ref, regions, "fused_g")}
        if m is not None:
            records["released_M"] = native_arm(ref, m[k]["regions"], "grams_estimate")
        if web is not None:
            records["web_native_original"] = native_arm(ref, web[k]["regions"], "upstream_g")
            records["web_native_estimate"] = native_arm(ref, web[k]["regions"], "estimated_g")
        sha = ref["sha256"]
        response = checked(OPEN / (sha + ".json"), open_lock["records"][sha])
        if response["detection_error"] or response["image_sha256"] != sha:
            raise ValueError("Historical request failed or used another photo")
        records.update(open_arms(ref, response))
        for arm, row in records.items():
            by_arm[arm].append(row)
    results = {arm: summary(rows) for arm, rows in by_arm.items()}
    comparisons = {}
    for arm, rows in by_arm.items():
        if arm.startswith("released_"):
            continue
        for comparator in ("released_S", "released_M"):
            if comparator in by_arm:
                comparisons[f"{arm}_minus_{comparator}"] = comparison(rows, by_arm[comparator])
    complete = {arm: summary([row for row in rows if row["boxes"] == row["positive"]])
                for arm, rows in by_arm.items()}
    output.mkdir(parents=True, exist_ok=True)
    report = {"source_sha256": {str(p.resolve().relative_to(ROOT)) if p.resolve().is_relative_to(ROOT)
                                else str(p): file_sha256(p) for p in files},
              "scorer_sha256": file_sha256(Path(__file__)), "all": results, "complete_photos": complete,
              "comparisons": comparisons, "protocol": "Historical group-held-out official-val readout. Count all "
              "positive dishes. Within image: same-class IoU>=0.5 one-to-one maximizing cardinality then IoU. "
              "Use absolute matched error, full missed truth grams, full unmatched estimate grams; sum divided by "
              "positive dish count. A box matched to a negative source annotation has no known mass and "
              "contributes no error. Complete-photo sensitivity excludes its entire photo. "
              "Open web requires both display box and source box to match. No correction or tuning here."}
    save(output / "photo_losses.json", by_arm)
    save(output / "results.json", report)
    for arm, metrics in results.items():
        print(arm, metrics["matched_positive"], metrics["unmatched_estimates"],
              round(metrics["absolute_mass_error_including_false_positives_per_positive_g"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--web-predictions", type=Path)
    parser.add_argument("--medium", type=Path, default=MEDIUM)
    args = parser.parse_args()
    run(args.output, args.web_predictions, args.medium)
