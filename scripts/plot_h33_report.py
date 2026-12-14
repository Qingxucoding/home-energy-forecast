"""Adapt the frozen manuscript's Figure 2 without changing its data or scales."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, transforms

HERE = Path(__file__).resolve().parent
WIDTH_IN = 5.5
INK, SUBTLE, AXIS, GRID, BLUE = "#20282F", "#4D5761", "#717981", "#E2E6E9", "#20577A"
COHORTS = {"h33": "Initial H33 test", "h34": "H34 test cohort", "h36": "H36 test cohort"}
ROOT = HERE.parent


def read_data(path):
    cohorts = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)["cohorts"]
    rows = []
    for cohort, label in COHORTS.items():
        result = cohorts[cohort]
        shape = result["h33_vs_h23_at_same_daily_total"]
        comparisons = (
            (result["equal_home_gain_vs_218"][0], result["seven_day_hourly_gain_ci95_vs_218"]),
            (shape["hourly_gain"], shape["seven_day_hourly_gain_ci95"]),
        )
        for point, (low, high) in comparisons:
            if not low <= point <= high:
                raise ValueError(f"Invalid point and interval for {cohort}")
            rows.append({
                "cohort_label": label,
                "origins": result["origins"],
                "gain_pct": point * 100,
                "ci95_low_pct": low * 100,
                "ci95_high_pct": high * 100,
            })
    return rows


def point_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.55)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", length=2.5, pad=2.5, width=.65, labelsize=8)
    ax.set_xlabel("Hourly MAE reduction (%)", labelpad=5)


def points(ax, row, y, digits):
    point = Decimal(row["gain_pct"])
    mid, lo, hi = map(float, (point, row["ci95_low_pct"], row["ci95_high_pct"]))
    assert ax.get_xlim()[0] < lo <= mid <= hi < ax.get_xlim()[1], row
    ax.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], fmt="o", color=BLUE,
                ms=4.6, mew=.75, capsize=2.2, elinewidth=1.15, zorder=4)
    ax.annotate(f"{point:.{digits}f}%", (mid, y), xytext=(0, 5),
                textcoords="offset points", ha="center", va="bottom", fontsize=8, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": .35})


def figure2(rows):
    fig = plt.figure(figsize=(WIDTH_IN, 2.17))
    left = fig.add_axes((.226, .23, .337, .58))
    right = fig.add_axes((.617, .23, .354, .58), sharey=left)
    fig.text(.226, .952, "a   Versus 218 baseline", va="top", size=9.2, weight="bold")
    fig.text(.617, .952, "b   Versus H23", va="top", size=9.2, weight="bold")
    fig.text(.657, .865, "Same daily total", va="top", size=8, color=SUBTLE)
    left.set(xlim=(1.68, 7.04), xticks=[2, 3, 4, 5, 6, 7], ylim=(2.52, -.51))
    right.set(xlim=(-.035, 1.235), xticks=[0, .3, .6, .9, 1.2])
    for ax in (left, right):
        point_axis(ax)
    label_position = transforms.blended_transform_factory(fig.transFigure, left.transData)
    for y, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        left.annotate(a["cohort_label"], (.025, y), xycoords=label_position,
                      xytext=(0, 4.5), textcoords="offset points", va="center")
        left.annotate(f"{int(a['origins']):,} origins", (.025, y), xycoords=label_position,
                      xytext=(0, -6), textcoords="offset points", va="center", size=7.7, color=SUBTLE)
        points(left, a, y, 2)
        points(right, b, y, 3)
    return fig


def export(fig, out, rendered_data):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [*fig.texts]
    for ax in fig.axes:
        labels.extend([*ax.texts, ax.xaxis.label, *ax.get_xticklabels()])
    boxes = [label.get_window_extent(renderer) for label in labels]
    for i, (label, box) in enumerate(zip(labels, boxes)):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), label
        assert not any(box.overlaps(prev) for prev in boxes[:i]), label
    stem = out / "fig2-h33-en"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": stem.name, "CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Title": stem.name, "Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    plt.close(fig)
    print(f"Matched {len(rendered_data)} point and interval rows, width {WIDTH_IN * 25.4:.1f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build/figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plotted = read_data(ROOT / "evidence/h33-batches.json")
    style = {"font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
             "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "axes.linewidth": .65, "figure.facecolor": "white", "savefig.facecolor": "white",
             "savefig.bbox": None, "pdf.fonttype": 42, "svg.fonttype": "path",
             "svg.hashsalt": "home-energy-fig2"}
    with plt.rc_context(style):
        export(figure2(plotted), args.out_dir, plotted)


if __name__ == "__main__":
    main()
