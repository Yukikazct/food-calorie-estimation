"""Summarize the clean-manifest Food-101 revalidation without touching the old report."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONDITIONS = ["A_frozen", "B_last_block", "C_last_block_color"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--runs-template", default="runs/food10_clean_v1/seed{seed}")
    parser.add_argument("--output", default="reports/food10_clean_v1")
    parser.add_argument("--deployment-json", default="models/food10/best.json")
    args = parser.parse_args()
    os.chdir(ROOT)
    from foodcal.data import file_hash

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, completed, manifests, selections = [], [], set(), {}
    for seed in args.seeds:
        suite = Path(args.runs_template.format(seed=seed))
        status = read(suite / "status.json")
        if status.get("state") != "completed":
            raise ValueError(f"Seed {seed} is not complete: {status.get('state')}")
        comparison = read(suite / "comparison.json")
        selection = read(suite / "selection.json")
        if selection.get("test_used_for_selection") is not False:
            raise ValueError(f"Seed {seed} selection used test")
        selections[str(seed)] = {"condition": selection["condition"],
                                 "validation_macro_f1": selection["score"],
                                 "test_used_for_selection": selection["test_used_for_selection"]}
        for result in comparison["results"]:
            condition = result["condition"]
            protocol = read(suite / condition / "protocol.json")
            metrics = read(suite / (condition + "_test") / "metrics.json")
            if protocol["training_settings"]["seed"] != seed:
                raise ValueError(f"Seed mismatch at {suite / condition}")
            if metrics["sample_count"] != 2500 or metrics["split"] != "test":
                raise ValueError(f"Unexpected test metrics at {suite / condition}")
            manifests.add(protocol["manifest_sha256"])
            rows.append({"seed": seed, **result,
                         "manifest_sha256": protocol["manifest_sha256"],
                         "checkpoint_sha256": file_hash(suite / condition / "checkpoint.pt"),
                         "test_metrics_sha256": file_hash(suite / (condition + "_test") / "metrics.json")})
        completed.append(seed)
    if len(manifests) != 1:
        raise ValueError("The completed seeds do not share one manifest")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        grouped[condition] = {"seeds": [row["seed"] for row in selected]}
        for metric in ("validation_accuracy", "validation_macro_f1", "test_accuracy", "test_macro_f1"):
            values = [row[metric] for row in selected]
            grouped[condition][metric] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            }
    selected_rows = [next(row for row in rows if row["seed"] == seed and
                          row["condition"] == selections[str(seed)]["condition"])
                     for seed in completed]
    deployment = read(args.deployment_json)
    deployed_here = deployment.get("checkpoint_sha256") in {row["checkpoint_sha256"] for row in rows}
    report = {
        "completed_seeds": completed,
        "manifest_sha256": next(iter(manifests)),
        "aggregation": "Arithmetic mean and sample standard deviation across training seeds; one fixed clean split",
        "groups": grouped,
        "per_seed_selection": selections,
        "selected_by_validation": {
            "mean_test_accuracy": statistics.mean(row["test_accuracy"] for row in selected_rows),
            "mean_test_macro_f1": statistics.mean(row["test_macro_f1"] for row in selected_rows),
            "rows": [{"seed": row["seed"], "condition": row["condition"],
                      "validation_macro_f1": row["validation_macro_f1"],
                      "test_accuracy": row["test_accuracy"],
                      "test_macro_f1": row["test_macro_f1"]} for row in selected_rows],
        },
        "deployment_switched": deployed_here,
        "deployment": deployment,
        "rows": rows,
        "scope": "Food-101 selected 10-class official test after removing five cross-split near-duplicate train images; no claim of real cafeteria performance or measured calorie accuracy",
    }
    benchmark = Path(args.runs_template.format(seed=42)) / "deployment_benchmark.json"
    if benchmark.is_file():
        timing = read(benchmark)
        report["deployment_benchmark"] = {
            "path": str(benchmark),
            "pure_forward_mean_ms": timing["pure_forward"]["mean_ms"],
            "image_to_top3_median_ms": timing["image_to_top3"]["median_ms"],
            "image_to_top3_max_ms": timing["image_to_top3"]["max_ms"],
            "note": "One image_to_top3 sample is a ~82 ms outlier; use the median for interactive latency.",
        }
        (output / "deployment_benchmark.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2) + "\n",
                                                           encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps({"completed_seeds": completed, "rows": len(rows), "output": str(output),
                      "groups": {key: {metric: round(value["mean"], 6)
                                       for metric, value in group.items() if isinstance(value, dict)}
                                 for key, group in grouped.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()