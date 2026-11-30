"""Publish aggregate DFood crop results without photos, records, or model weights."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from score_dfood_energy_loss import ROOT, digest, read, write_new


RUNS = ROOT / "runs"
OUTPUT = ROOT / "reports/dfood_public_20261130"
FIELDS = ("meals", "portions", "meal_mae_kcal", "inclusive_g", "missed", "extra", "complete")
REVIEW_FIELDS = (*FIELDS, "questions", "recovered_misses", "removed_false_positives", "false_additions", "false_removals")
CHANGES = ("meal_mae_kcal", "inclusive_g")
LABELS = {
    "original": "Original",
    "jpeg_q60": "JPEG Q60",
    "edge_trim": "Top 8% / left 10% trim",
    "neutral_border": "10% neutral border",
}


def source(directory, filename, *, sealed=False):
    folder = RUNS / directory
    path = folder / filename
    checksum = digest(path)
    if sealed and read(folder / "score_lock.json")["metrics_sha256"] != checksum:
        raise ValueError(f"Frozen scores differ: {directory}")
    return read(path), {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum}


def metrics(rows, fields=FIELDS):
    return {name: {key: row[key] for key in fields} for name, row in rows.items()}


def selected_changes(rows):
    return {key: rows[key] for key in CHANGES}


def locator_cohorts(cohorts):
    summary = {}
    for role, arms in cohorts.items():
        rows = {}
        for arm, result in arms.items():
            row = {
                "metrics": {key: result["metrics"][key] for key in (*FIELDS, "f1")},
                "plate_found": result["plate_found"],
                "localization_seconds": result["localization_seconds"],
            }
            if arm != "grounding_dino":
                row["median_iou_to_control"] = result["median_iou_to_control"]
                row["paired_minus_control_95"] = selected_changes(result["paired_minus_control_95"])
            rows[arm] = row
        summary[role] = rows
    return summary


def portable_summary():
    portable, proof = source("dfood_bundle_portability_nov30", "holdout_parity.json")
    if portable["photos"] != portable["matched"] or portable["mismatches"] or not portable["zip_verified"]:
        raise ValueError("The portable preview did not reproduce the complete holdout")

    directory = "dfood_bundle_cpu_cost_nov30"
    protocol, protocol_ref = source(directory, "protocol.json")
    timing, timing_ref = source(directory, "results.json")
    environment = protocol["environment"]
    software = protocol["software"]
    models = protocol["models"]
    if (timing["protocol_sha256"] != protocol_ref["sha256"]
            or protocol["manifest_sha256"] != portable["manifest_sha256"]
            or models["bundle_zip"]["sha256"] != portable["bundle_archive_sha256"]
            or timing["reproduced"] != len(timing["samples"])):
        raise ValueError("The CPU timing does not reproduce the transferred portable preview")
    return {key: portable[key] for key in ("photos", "matched", "manifest_sha256", "bundle_archive_sha256")} | {
        "source": proof,
        "cpu_cli": {
            "photos": len(timing["samples"]), "matched": timing["reproduced"], "seconds": timing["seconds"],
            "selection": protocol["selection"], "scope": protocol["timing"],
            "environment": {key: environment[key] for key in ("cpu", "total_physical_memory_bytes", "os")},
            "software": {key: software[key] for key in ("python", "torch", "torch_cpu_threads", "opencv_threads")},
            "asset_bytes": {key: asset["bytes"] for key, asset in models.items()},
            "protocol": protocol_ref, "source": timing_ref,
        },
    }


def collect():
    stress, stress_score = source("dfood_public_plate_robustness_v1", "metrics.json", sealed=True)
    supplement, supplement_score = source("dfood_public_plate_supplement_v1", "metrics.json", sealed=True)
    review, review_score = source("dfood_view_disagreement_review_v1", "review_metrics.json")
    fusion, fusion_score = source("dfood_public_plate_fusion_v1", "selection.json")
    diagnosis, diagnosis_score = source("dfood_public_plate_oracles_v1", "metrics.json", sealed=True)
    locator, locator_score = source("dfood_lightweight_plate_locator_v1", "metrics.json", sealed=True)
    return {
        "dataset": "DFood-TJ V3, DOI 10.57760/sciencedb.28012",
        "portable": portable_summary(),
        "image_stress": {
            "cohort": stress["counts"], "source": stress_score,
            "scope": "Four views of the same 100 previously scored meals. Transformations do not add new meals.",
            "conditions": {name: {
                "metrics": metrics(row["metrics"]), "plate_found": row["plate_found"],
                "ellipse_minus_full_paired_95": selected_changes(row["ellipse_minus_full_rgb_paired_95"]),
            } for name, row in stress["conditions"].items()},
        },
        "supplementary": {
            "meals": supplement["meals"], "participants": supplement["people"],
            "participants_also_in_original": supplement["participants_shared_with_original_100"],
            "metrics": metrics(supplement["metrics"]), "source": supplement_score,
            "ellipse_minus_full_paired_95": selected_changes(supplement["paired_ellipse_minus_full_95"]),
        },
        "one_question": {
            "scope": "Simulation on development and calibration with perfect or prespecified noisy responses.",
            "eligible": review["eligible_for_further_kcal_rank_testing"], "source": review_score,
            "cohorts": {role: {
                simulated: metrics(row["metrics"], REVIEW_FIELDS) for simulated, row in policies.items()
            } for role, policies in review["cohorts"].items()},
        },
        "score_fusion": {
            "scope": "Participant-separated training folds, with no development, calibration or holdout scoring.",
            "meals": fusion["meals"], "portions": fusion["portions"], "participants": fusion["participants"],
            "selected_crop_alpha": fusion["selected_crop_alpha"], "crop_only": fusion["crop_only"],
            "fusion": fusion["fusion"], "source": fusion_score,
        },
        "recognition_and_weight_diagnosis": {
            "scope": "Counterfactual scenarios with known dish names or known weights for true positives.",
            "source": diagnosis_score,
            "cohorts": {role: {
                "participants": row["people"], "metrics": metrics(row["metrics"]),
                "paired_minus_original_95": {
                    arm: selected_changes(change) for arm, change in row["paired_minus_original_95"].items()
                },
                "unestimated_when_names_are_known": row["unestimated_when_names_are_known"],
            } for role, row in diagnosis["cohorts"].items()},
        },
        "lightweight_plate_locator": {
            "scope": "Fit on 418 automatically localized training plates. Score the fixed development and calibration sets.",
            "eligible": locator["decision"], "source": locator_score,
            "cohorts": locator_cohorts(locator["cohorts"]),
        },
    }


def plot_stress(result, output):
    data = result["image_stress"]["conditions"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.0, 3.5), layout="constrained")
    units = ("Whole meal MAE (kcal)", "Inclusive error (g/portion)")
    for ax, key, unit in zip(axes, CHANGES, units, strict=True):
        ax.axvline(0, color="#8b959e", linestyle="--", linewidth=1, zorder=0)
        for i, condition in enumerate(LABELS):
            change = data[condition]["ellipse_minus_full_paired_95"][key]
            low, high = change["ci95"]
            color = "#17685d" if high < 0 else "#416281"
            ax.hlines(i, low, high, color=color, linewidth=2)
            ax.plot(change["difference"], i, "o", color=color, markersize=6)
        ax.set_xlabel(unit)
        ax.set_yticks(range(len(LABELS)), list(LABELS.values()))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(y=.18)
    axes[0].invert_yaxis()
    fig.suptitle("Ellipse crop minus full RGB on the same 100 DFood-TJ meals", weight="bold")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = collect()
    args.output.mkdir(parents=True, exist_ok=False)
    write_new(args.output / "metrics.json", result)
    plot_stress(result, args.output / "image_stress_pairs.png")
