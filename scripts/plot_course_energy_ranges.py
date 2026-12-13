"""Render the ten-photo Mac web evaluation as a single-column IEEE figure."""
import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mac_20261213/ten_photo_web_results.json"
OUTPUT = ROOT / "paper/figures/energy_ranges_mac.pdf"
BLUE, RUST = "#22579a", "#9b3c24"
GROUPS = (("CN", "Mixed plates", 200), ("WE", "Single dishes", 100))


def load_rows(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(report["rows"], key=lambda row: row["id"])
    expected = [f"{prefix}{i:02d}" for prefix, *_ in GROUPS for i in range(1, 6)]
    if [row["id"] for row in rows] != expected:
        raise ValueError("Expected one record each for CN01–05 and WE01–05.")
    for row in rows:
        low, high = row["reference_range_kcal"]
        point, ref = row["estimated_kcal"], row["reference_kcal"]
        if (row["status"] != "estimated" or not 0 <= low <= point <= high
                or not all(math.isfinite(x) and x >= 0 for x in (low, high, point, ref))
                or (low <= ref <= high) != row["reference_in_range"]):
            raise ValueError(f"Inconsistent energy record for {row['id']}.")
    return rows


def main():
    rows = load_rows(REPORT)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        fig = Figure(figsize=(3.5, 2.96))
        point = dict(marker="o", markersize=4, color=BLUE, markeredgewidth=0)
        reference = dict(marker="v", markersize=4.5, color=RUST, markeredgewidth=0)
        fig.legend(handles=[
            Line2D([], [], linestyle="none", label="Estimate", **point),
            Line2D([], [], linestyle="none", label="Reference", **reference),
            Line2D([], [], color=BLUE, linewidth=1.45, label="Reported range"),
        ], loc="upper center", frameon=False, ncol=3, borderaxespad=0, handlelength=1.55,
            handletextpad=.4, columnspacing=1.5)

        for (prefix, title, step), bottom in zip(GROUPS, (.575, .12)):
            group = [r for r in rows if r["id"].startswith(prefix)]
            maximum = max(max(r["reference_kcal"], r["reference_range_kcal"][1]) for r in group)
            limit = step * math.ceil(maximum / step)
            count = sum(r["reference_in_range"] for r in group)
            fig.text(.021, bottom + .327, title, va="center", weight="bold")
            fig.text(.969, bottom + .327, f"{count}/{len(group)} in range", ha="right",
                     va="center", fontsize=7.6)
            ax = fig.add_axes((.159, bottom, .799, .286))
            ax.set(xlim=(0, limit), ylim=(4.46, -.74), xticks=range(0, limit + 1, step))
            ax.set_yticks([y - .18 for y in range(len(group))], [r["id"] for r in group])
            ax.tick_params(axis="y", length=0, pad=4)
            ax.tick_params(axis="x", length=0, labelsize=7.5, pad=2)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", linewidth=.5, color="#d9dde2")
            ax.set_axisbelow(True)
            for y, row in enumerate(group):
                low, high = row["reference_range_kcal"]
                if y % 2:
                    ax.axhspan(y - .70, y + .30, facecolor="#f1f4f7", zorder=-1)
                ax.hlines(y, low, high, color=BLUE, linewidth=1.45)
                ax.vlines([low, high], y - .145, y + .145, color=BLUE, linewidth=.85)
                ax.plot(row["estimated_kcal"], y, **point)
                # Keep the reference visible even when the two energies nearly coincide.
                ax.plot(row["reference_kcal"], y - .42, **reference)
        ax.set_xlabel("Energy (kcal)", labelpad=3)
        fig.savefig(OUTPUT, metadata={"CreationDate": None, "Title": "Ten-photo energy estimates and ranges"})


if __name__ == "__main__":
    main()
