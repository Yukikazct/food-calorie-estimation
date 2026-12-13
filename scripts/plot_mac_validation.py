"""Rebuild the IEEE single-column validation figure from the selected Mac run."""
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/mac_20261213"
OUTPUT = ROOT / "paper/figures/unified_validation_mac.pdf"


def selected_curve(run):
    selected = json.loads((run / "unified_selection.json").read_text(encoding="utf-8"))
    raw = (run / "unified_validation.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != selected["validation_sha256"]:
        raise ValueError("The validation log differs from the sealed selection.")
    history = json.loads(raw)
    best = max(history, key=lambda r: (r["balanced_top1"], -r["epoch"], -r["course_weight"]))
    if any(selected[key] != value for key, value in best.items()):
        raise ValueError("The selection does not match the validation winner.")
    curve = [r for r in history if r["course_weight"] == best["course_weight"]]
    if [r["epoch"] for r in curve] != list(range(1, 61)):
        raise ValueError("Expected a complete 60-epoch validation series.")
    return curve, best


def main():
    curve, best = selected_curve(RUN)
    epoch, weight = best["epoch"], best["course_weight"]
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        fig = Figure(figsize=(3.5, 1.96))
        ax = fig.add_axes((.165, .215, .795, .735))
        ax.set(xlim=(1, 60), ylim=(67, 100), xticks=[1, 10, 20, 30, 40, 50, 60],
               yticks=[70, 80, 90, 100], xlabel="Training epoch", ylabel="Validation top-1 (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.6, pad=2.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=.5, color="#d9dde2")
        ax.axvline(epoch, color="#48505a", linestyle=(0, (1.4, 2)), linewidth=.85, zorder=1)
        ax.text(.895, .465, f"Epoch {epoch}   ·   Food-101 weight {weight:g}",
                ha="right", va="center", transform=ax.transAxes, weight="bold", fontsize=7.6)
        for domain, label, color, style, marker, ypos in (
            ("food101", "Food-101 (10 classes)", "#22579a", "-", "o", .32),
            ("vireo", "VIREO Food-172", "#9b3c24", (0, (3.5, 1.8)), "s", .18),
        ):
            values = [100 * r["domains"][domain]["top1"] for r in curve]
            value = 100 * best["domains"][domain]["top1"]
            ax.plot(range(1, 61), values, color=color, linestyle=style, linewidth=1.25)
            ax.plot(epoch, value, marker=marker, color=color, markeredgecolor="white",
                    markeredgewidth=.6, markersize=4.7, zorder=3)
            ax.plot([.14, .225], [ypos, ypos], color=color, linestyle=style,
                    linewidth=1.25, transform=ax.transAxes)
            ax.text(.26, ypos, label, va="center", transform=ax.transAxes, fontsize=7.6)
            ax.text(.895, ypos, f"{value:.2f}%", ha="right", va="center",
                    transform=ax.transAxes, fontsize=7.6)
        fig.savefig(OUTPUT, metadata={"CreationDate": None, "Title": "Mac validation of the 180-class head"})


if __name__ == "__main__":
    main()
