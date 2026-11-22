"""Independently recheck saved device timings, numerical agreement and hashes.

No model is loaded, no original test image is opened, and no inference is run.
The matching and summary calculations do not import the benchmark implementation.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def box_iou(first, second):
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (first, second)]
    return width * height / (sum(areas) - width * height)


def compatible_assignment(first, second, min_iou, max_score_delta):
    """Find a complete bipartite matching under the frozen strict tolerances."""
    if len(first) != len(second):
        return None
    allowed = [[j for j, other in enumerate(second)
                if row["detected_class"] == other["detected_class"]
                and box_iou(row["bbox"], other["bbox"]) >= min_iou
                and abs(row["detection_score"] - other["detection_score"]) <= max_score_delta]
               for row in first]
    assigned = {}

    def augment(i, visited):
        for j in allowed[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assigned or augment(assigned[j], visited):
                assigned[j] = i
                return True
        return False

    if not all(augment(i, set()) for i in range(len(first))):
        return None
    return [(i, j) for j, i in sorted(assigned.items())]


def summary(calls):
    values = [row["seconds"] for row in calls]
    check(all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values),
          "Non-finite or invalid call duration")
    return {"count": len(values), "median_seconds": statistics.median(values),
            "p95_seconds": statistics.quantiles(values, n=100, method="inclusive")[94],
            "mean_seconds": statistics.mean(values), "min_seconds": min(values), "max_seconds": max(values)}


def same_summary(actual, reported):
    return (set(actual) == set(reported)
            and all(math.isclose(value, reported[key], rel_tol=1e-12, abs_tol=1e-12)
                    for key, value in actual.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="runs/detector_device_benchmark_v1")
    parser.add_argument("--output", default="runs/detector_device_benchmark_v1/independent_verification.json")
    args = parser.parse_args()
    source, output = (ROOT / args.source).resolve(), (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to((ROOT / "runs").resolve()):
        parser.error("Choose a new output file under runs; previous evidence is preserved")
    snapshot = {name: (source / name).read_bytes()
                for name in ("protocol.json", "verification.json", "cpu.json", "mps.json")}
    records = {name: json.loads(raw) for name, raw in snapshot.items()}
    protocol, reported = records["protocol.json"], records["verification.json"]
    check(reported["completed"] and not reported["changed_assets"], "Benchmark did not finish with stable assets")
    check(hashlib.sha256(snapshot["protocol.json"]).hexdigest() == reported["protocol_sha256"], "Protocol digest changed")
    changed = [name for name, item in protocol["tracked"].items()
               if not (ROOT / item["path"]).is_file() or digest(ROOT / item["path"]) != item["sha256"]]
    check(not changed, "Tracked assets changed: " + ", ".join(changed))
    check(all(row["split"] == "val" and row["source_split"] == "train"
              for item in protocol["inputs"] for row in item["sources"]), "Source is outside official-train-derived validation")
    identifiers = [item["id"] for item in protocol["inputs"]]
    check(len(set(identifiers)) == len(identifiers), "Duplicate benchmark input ID")
    expected_calls = {(iteration, identifier) for iteration in range(protocol["repeats"]) for identifier in identifiers}
    by_device, timings, repeated_exact = {}, {}, {}
    for device in ("cpu", "mps"):
        data = records[device + ".json"]
        check(data["status"] == reported["device_status"][device] == "completed", device + " did not complete")
        check(Counter((row["iteration"], row["input"]) for row in data["calls"]) == Counter(expected_calls),
              device + " has missing or duplicated measured calls")
        check(Counter(row["input"] for row in data["warmup"]) == Counter({identifier: protocol["warmup_per_image"] for identifier in identifiers}),
              device + " has incorrect warm-up coverage")
        actual = summary(data["calls"])
        check(same_summary(actual, data["timing"]) and same_summary(actual, reported["timing"][device]), device + " timing summary mismatch")
        check(data["cold_load_seconds"] == reported["cold_load_seconds"][device], device + " model load summary mismatch")
        timings[device] = actual
        by_device[device] = {(row["iteration"], row["input"]): row["result"] for row in data["calls"]}
        repeated_exact[device] = 0
        for identifier in identifiers:
            calls = [row for row in data["calls"] if row["input"] == identifier]
            per_input = {key: value for key, value in data["per_input"][identifier].items() if key != "repeat_agreement"}
            check(same_summary(summary(calls), per_input), "Per-input timing summary mismatch")
            repeated_exact[device] += sum(row["result"] == calls[0]["result"] for row in calls[1:])
    min_iou = protocol["matching"]["strict_min_iou"]
    max_score_delta = protocol["matching"]["strict_max_score_abs_delta"]
    comparisons, matched_ious, score_deltas = [], [], []
    for iteration, identifier in sorted(expected_calls):
        cpu, mps = (by_device[device][(iteration, identifier)] for device in ("cpu", "mps"))
        assignment = compatible_assignment(cpu["regions"], mps["regions"], min_iou, max_score_delta)
        agreement = assignment is not None and cpu["selection"] == mps["selection"]
        comparisons.append({"input": identifier, "iteration": iteration, "strict_agreement": agreement})
        if assignment is not None:
            for i, j in assignment:
                first, second = cpu["regions"][i], mps["regions"][j]
                matched_ious.append(box_iou(first["bbox"], second["bbox"]))
                score_deltas.append(abs(first["detection_score"] - second["detection_score"]))
        if iteration == 0:
            check(agreement == reported["cross_device_comparison"][identifier]["strict_numerical_agreement"],
                  "Saved first-repeat agreement disagrees with independent assignment")
    check(sum(row["strict_agreement"] for row in comparisons if row["iteration"] == 0) == reported["strict_agreement_inputs"],
          "Strict agreement total mismatch")
    speedup = timings["cpu"]["median_seconds"] / timings["mps"]["median_seconds"]
    check(math.isclose(speedup, reported["cpu_to_mps_median_speedup"], rel_tol=1e-12), "Median speedup mismatch")
    result = {"completed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "method": "Independent standard-library timing summaries and bipartite class/IoU/score matching; no model rerun",
              "scope": "This checks saved device benchmark evidence, not food recognition accuracy or repeated timing on another machine",
              "verifier_sha256": digest(Path(__file__)),
              "evidence_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in snapshot.items()},
              "tracked_assets_verified": len(protocol["tracked"]), "timings": timings,
              "cold_first_inference_seconds": {device: records[device + ".json"]["cold_first_inference"]["seconds"] for device in by_device},
              "cpu_to_mps_median_speedup": speedup, "cross_device_pair_count": len(comparisons),
              "strict_agreement_pair_count": sum(row["strict_agreement"] for row in comparisons),
              "minimum_matched_iou": min(matched_ious, default=None),
              "maximum_score_abs_delta": max(score_deltas, default=None),
              "within_device_exact_repeat_pairs": repeated_exact,
              "comparisons": comparisons}
    check(all(digest(source / name) == result["evidence_sha256"][name] for name in snapshot), "Evidence changed during audit")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
