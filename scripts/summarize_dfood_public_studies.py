"""Export compact DFood study metrics and a paired whole-meal error plot without raw records."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from score_dfood_energy_loss import ROOT, digest, read, write_new


RUNS = ROOT / "runs"
OUTPUT = ROOT / "reports/dfood_public_20261129"
POINT_KEYS = ("meals", "portions", "meal_mae_kcal", "inclusive_g", "missed", "extra")
INTERVAL_KEYS = ("meal_mae_kcal", "inclusive_g")


def run_metrics(directory, *, require_score_lock=True):
    folder = RUNS / directory
    path = folder / "metrics.json"
    sha = digest(path)
    if require_score_lock and read(folder / "score_lock.json")["metrics_sha256"] != sha:
        raise ValueError(f"Score lock does not match {directory}")
    return read(path), {"file": path.relative_to(ROOT).as_posix(), "sha256": sha}


def entry(title, study, report, lock, arm_a, arm_b, intervals, gate):
    return {
        "label": title, "comparison": study, "people": report["people"],
        "arms": {arm: {key: report["metrics"][arm][key] for key in POINT_KEYS} for arm in (arm_a, arm_b)},
        "paired_b_minus_a": {key: intervals[key] for key in INTERVAL_KEYS},
        "gate_passed": gate, "source": lock,
    }


def collect():
    records = []
    for folder, study, roles in (
        ("dfood_energy_public_v1/heldout", "Energy weighting, 80 training meals", ("heldout",)),
        ("dfood_energy_public_replication_v2", "Energy weighting, 80 training meals", ("heldout",)),
        ("dfood_energy_public_676/evaluation", "Energy weighting, 418 training meals", ("development", "calibration")),
    ):
        runs, lock = run_metrics(folder)
        for role in roles:
            cohort = runs["cohorts"][role]
            n = cohort["metrics"]["baseline"]["meals"]
            label = f"Energy weighting · {n} meals ({'replication' if n == 109 else role})"
            records.append(entry(label, study, cohort, lock, "baseline", "energy_weighted",
                                 cohort["paired_weighted_minus_baseline_95"], cohort["eligible"]))
    scale, lock = run_metrics("dfood_training_scale_v1", require_score_lock=False)
    lock["prediction_sha256"] = scale["predictions_sha256"]
    records.append(entry("Larger training set · 107 meals", "80 vs 418 training meals", scale, lock,
                         "80_meals", "418_meals", scale["paired_418_minus_80_95"], None))
    for folder, label, arm, interval_key in (
        ("dfood_independent_dishes_v1_cpu", "Independent scores", "independent", "paired_candidate_minus_baseline_95"),
        ("dfood_public_plate_crop_v1", "Elliptical plate crop", "plate_crop", "paired_crop_minus_baseline_95"),
        ("dfood_public_plate_crop_rect_v1", "Padded rectangular crop", "plate_crop", "paired_crop_minus_baseline_95"),
    ):
        report, lock = run_metrics(folder)
        for role in ("development", "calibration"):
            results = report["cohorts"][role]
            cohort = results[arm] if arm == "independent" else results
            n = cohort["metrics"]["baseline"]["meals"]
            records.append(entry(f"{label} · {n} meals ({role})", label, cohort, lock, "baseline", arm,
                                 cohort[interval_key], cohort["eligible"]))
    confirmed, lock = run_metrics("dfood_public_plate_holdout_v1")
    cohort = confirmed["cohorts"]["heldout"]
    label = f"Selected {confirmed['geometry']} · {cohort['metrics']['baseline']['meals']} meals (heldout)"
    records.append(entry(label, "Selected plate crop", cohort, lock, "baseline", "plate_crop",
                         cohort["paired_crop_minus_baseline_95"], cohort["eligible"]))
    return records


def plot(records, path):
    figure, axes = plt.subplots(figsize=(10.2, 5.5), layout="constrained")
    axes.axvline(0, color="#94a3b8", linewidth=1, linestyle="--")
    for index, record in enumerate(records):
        delta = record["paired_b_minus_a"]["meal_mae_kcal"]
        low, high = delta["ci95"]
        value = delta["difference"]
        color = "#17695e" if record["comparison"] == "80 vs 418 training meals" else "#315a77"
        axes.hlines(index, low, high, color=color, linewidth=2)
        axes.plot(value, index, "o", color=color, markersize=6)
    axes.set_yticks(range(len(records)), [r["label"] for r in records])
    axes.invert_yaxis()
    axes.set_xlabel("Change in mean absolute error (kcal per meal), new minus baseline")
    axes.set_title("DFood-TJ public meal studies", loc="left", pad=12, weight="bold")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(axis="y", length=0, labelsize=9.2)
    axes.margins(y=.12)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    results = collect()
    args.output.mkdir(parents=True, exist_ok=False)
    write_new(args.output / "metrics.json", {
        "source": "DFood-TJ V3, DOI 10.57760/sciencedb.28012", "results": results,
        "reference": "Official weighed edible grams multiplied by fixed reference recipe density",
        "intervals": "Paired 95% bootstrap by participant, 4000 resamples. Several experiments share cohorts.",
    })
    plot(results, args.output / "paired_meal_kcal.png")
