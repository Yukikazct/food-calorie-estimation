"""Export the frozen Food-101 clean v2 results and plot their saved records."""

import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/food10_clean_v2"
REPORT = ROOT / "reports/food10_clean_v2"
MANIFEST = ROOT / "data/processed/food101_10_clean_v2/manifest.csv"
CONDITIONS = ("A_frozen", "B_last_block", "C_last_block_color")
LABELS = ("Frozen backbone", "Last-block tuning", "Tuning + color")
COLORS = ("#496f59", "#537c9c", "#ae7b4d")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_figure(figure, destination):
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def plot_controls(summary, destination):
    figure, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), layout="constrained")
    for axis, metric, label in zip(
        axes,
        ("test_accuracy", "test_macro_f1"),
        ("Test accuracy (%)", "Test macro-F1 (%)"),
    ):
        statistics = [summary["groups"][condition][metric] for condition in CONDITIONS]
        for index, (scores, color) in enumerate(zip(statistics, COLORS)):
            axis.errorbar(index, scores["mean"] * 100, yerr=scores["sample_std"] * 100,
                          fmt="o", color=color, capsize=5)
        axis.set_xticks(range(3), ("A", "B", "C"))
        axis.set_xlim(-0.45, 2.45)
        axis.set_title(label)
        axis.set_ylim(90, 92)
        axis.grid(axis="y", alpha=0.2)
    save_figure(figure, destination)


def plot_curves(suite, destination):
    figure, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True, layout="constrained")
    for axis, condition, label in zip(axes, CONDITIONS, LABELS):
        history = read_rows(suite / condition / "history.csv")
        epochs = [int(row["epoch"]) for row in history]
        for metric, legend, style in (
            ("train_accuracy", "Train accuracy", "-"),
            ("val_accuracy", "Validation accuracy", "-"),
            ("val_macro_f1", "Validation macro-F1", "--"),
        ):
            axis.plot(epochs, [float(row[metric]) for row in history], style, label=legend)
        axis.set_title(label)
        axis.set_xlabel("Epoch")
        axis.set_ylim(0.7, 1.0)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save_figure(figure, destination)


def plot_confusion(metrics, destination):
    figure, axis = plt.subplots(figsize=(6.2, 5.5), layout="constrained")
    matrix = metrics["confusion_matrix"]
    names = [name.replace("_", " ") for name in metrics["class_names"]]
    maximum_support = max(metrics["support"])
    picture = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum_support)
    figure.colorbar(picture, ax=axis, fraction=0.04)
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for row, counts in enumerate(matrix):
        for column, count in enumerate(counts):
            color = "white" if count > maximum_support / 2 else "#1f3346"
            axis.text(column, row, str(count), ha="center", va="center", fontsize=9, color=color)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Reference class")
    save_figure(figure, destination)


def plot_examples(test_run, metrics, destination):
    predictions = read_rows(test_run / "predictions.csv")
    correct = sorted(
        (item for item in predictions if item["reference"] == item["prediction"]),
        key=lambda item: item["sample_id"],
    )[:4]
    errors = sorted(
        (item for item in predictions if item["reference"] != item["prediction"]),
        key=lambda item: (-float(item["confidence"]), item["sample_id"]),
    )[:4]
    sources = {row["sample_id"]: row for row in read_rows(MANIFEST) if row["split"] == "test"}
    figure, axes = plt.subplots(2, 4, figsize=(10.8, 5.6), layout="constrained")
    examples = []
    for axis, item in zip(axes.flat, correct + errors):
        sample_id = item["sample_id"]
        source = sources[sample_id]
        image_path = MANIFEST.parent / source["image_path"]
        if sha256(image_path) != source["sha256"]:
            raise ValueError(f"Source image does not match the manifest: {sample_id}")
        with Image.open(image_path) as image:
            thumbnail = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (320, 240), color="white")
        axis.imshow(thumbnail)
        reference = item["reference"]
        prediction = item["prediction"]
        score = float(item["confidence"])
        axis.set_title(
            f"{sample_id}\nTrue: {reference.replace('_', ' ')}\n"
            f"Pred: {prediction.replace('_', ' ')} ({score:.3%})",
            fontsize=10,
        )
        axis.axis("off")
        examples.append({
            "sample_id": sample_id,
            "reference": reference,
            "prediction": prediction,
            "top1_softmax_score": score,
            "image_sha256": source["sha256"],
        })
    save_figure(figure, destination)
    return {
        "policy": "First four correct by sample ID, then four errors by descending top-1 softmax score, ties by sample ID",
        "scope": "Diagnostic examples selected after the frozen-model official test; this selection is not an accuracy estimate",
        "predictions": (test_run / "predictions.csv").relative_to(ROOT).as_posix(),
        "image_figure": destination.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "manifest_sha256": metrics["manifest_sha256"],
        "examples": examples,
    }


def main():
    summary = read_json(RUN / "summary.json")
    suite = RUN / "seed42"
    selection = read_json(suite / "selection.json")
    test_run = suite / f'{selection["condition"]}_test'
    metrics = read_json(test_run / "metrics.json")
    verification = read_json(RUN / "verification.json")
    split_review = read_json(RUN / "split_review_verification.json")
    benchmark_file = RUN / "deployment_benchmark_20261125.json"
    benchmark = read_json(benchmark_file)
    if not verification["passed"] or not split_review["passed"] or selection["test_used_for_selection"]:
        raise ValueError("Expected verified runs and a validation-only selection")
    if not (
        sha256(MANIFEST) == summary["manifest_sha256"] == verification["manifest_sha256"]
        == split_review["manifest_sha256"] == metrics["manifest_sha256"] == benchmark["manifest_sha256"]
        and selection["checkpoint_sha256"] == verification["deployment_sha256"]
        == metrics["checkpoint_sha256"] == benchmark["checkpoint_sha256"]
    ):
        raise ValueError("The report inputs must describe the same manifest and selected checkpoint")
    completion = read_json(test_run / "completion.json")
    for name in ("predictions.csv", "metrics.json"):
        if sha256(test_run / name) != completion[name]:
            raise ValueError(f"The test run record has changed: {name}")

    run_figures = RUN / "figures"
    run_figures.mkdir(exist_ok=True)
    plot_controls(summary, run_figures / "controls.png")
    plot_curves(suite, run_figures / "seed42_curves.png")
    plot_confusion(metrics, run_figures / "deployed_confusion.png")
    examples = plot_examples(test_run, metrics, run_figures / "examples.png")

    report_figures = REPORT / "figures"
    report_figures.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "summary.json", "fixed_plan.json", "verification.json", "split_review_verification.json"):
        shutil.copyfile(RUN / name, REPORT / name)
    shutil.copyfile(suite / "selection.json", REPORT / "seed42_selection.json")
    shutil.copyfile(test_run / "metrics.json", REPORT / "deployed_test_metrics.json")
    shutil.copyfile(benchmark_file, REPORT / "deployment_benchmark.json")
    for name in ("controls.png", "seed42_curves.png", "deployed_confusion.png"):
        shutil.copyfile(run_figures / name, report_figures / name)
    (REPORT / "example_selection.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
