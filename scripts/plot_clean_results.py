"""Plot the clean-manifest control means and deployed confusion matrix."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    output = Path("reports/food10_clean_v1")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    conditions = ["A_frozen", "B_last_block", "C_last_block_color"]
    labels = ["Frozen backbone", "Last-block tuning", "Tuning + color"]
    colors = ["#496f59", "#537c9c", "#ae7b4d"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in zip(axes, ["test_accuracy", "test_macro_f1"],
                                   ["Test accuracy (%)", "Test Macro-F1 (%)"]):
        means = [summary["groups"][c][metric]["mean"] * 100 for c in conditions]
        stds = [summary["groups"][c][metric]["sample_std"] * 100 for c in conditions]
        axis.bar(range(3), means, yerr=stds, color=colors, capsize=5)
        axis.set_xticks(range(3), labels, rotation=12, fontsize=9)
        axis.set_ylabel(title)
        axis.set_ylim(0, 100)
        for i, (mean, std) in enumerate(zip(means, stds)):
            axis.text(i, mean + std + 1, f"{mean:.2f}", ha="center", fontsize=9)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle(f"Clean Food-101 split; {len(summary['completed_seeds'])} seeds; error bars = sample SD")
    fig.tight_layout()
    fig.savefig(figures / "controls.png", dpi=180)
    plt.close(fig)

    metrics = json.loads(Path("runs/food10_clean_v1/seed42/C_last_block_color_test/metrics.json").read_text(encoding="utf-8"))
    names = [name.replace("_", "\n") for name in metrics["class_names"]]
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(10, 9))
    picture = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(metrics["support"]))
    fig.colorbar(picture, ax=axis, label="Images")
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7,
                      color="white" if matrix[i, j] > 125 else "#1f3346")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Reference class")
    axis.set_title("Deployed clean model: Food-101 test (250 images/class)")
    fig.tight_layout()
    fig.savefig(figures / "deployed_confusion.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"output": str(figures)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
