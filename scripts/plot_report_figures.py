"""Rebuild Figures 3, C1, and C2 from the archived paper tables.

Run from the repository root or pass --data-dir and --out-dir. The script only reads
the archived summary tables; it does not train models or resample observations.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DEFAULT = ROOT / "evidence"
OUT_DEFAULT = ROOT / "build/figures"
WIDTH = 5.5
INK = "#20282F"
MUTED = "#4D5761"
AXIS = "#717981"
GRID = "#E2E6E9"
BLUE = "#20577A"
RUST = "#97482F"
PALE_BLUE = "#D9E9F3"
PALE_RUST = "#F5E5DC"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def style_axes(ax, *, grid_axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.5, pad=2.5, width=0.65, labelsize=7.2, color=AXIS,
                   labelcolor=INK)


def save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    base = out / stem
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": stem, "CreationDate": None,
                                                    "ModDate": None})
    fig.savefig(base.with_suffix(".svg"), metadata={"Title": stem, "Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


def make_fig3(data_dir: Path, out: Path):
    interval_rows = rows(data_dir / "fig3a-h36-intervals.csv")
    component_rows = rows(data_dir / "fig3b-h36-decomposition.csv")
    assert len(interval_rows) == 4 and len(component_rows) == 2
    assert [(r["cohort"], r["baseline"]) for r in interval_rows] == [
        ("development", "218"), ("development", "H33"),
        ("independent", "218"), ("independent", "H33")]
    for r in component_rows:
        total = Decimal(r["daily_component_pp"])
        remainder = Decimal(r["remainder_pp"])
        net = Decimal(r["net_change_pp"])
        assert abs(total + remainder - net) < Decimal("1e-12")

    fig = plt.figure(figsize=(WIDTH, 2.72), facecolor="white")
    left = fig.add_axes((0.245, 0.285, 0.285, 0.570))
    right = fig.add_axes((0.675, 0.285, 0.295, 0.570))
    fig.text(0.245, 0.965, "a   Hourly MAE reduction", ha="left", va="top",
             fontsize=8.9, weight="bold", color=INK)
    fig.text(0.675, 0.965, "b   Decomposition vs H33", ha="left", va="top",
             fontsize=7.5, weight="bold", color=INK)

    y_positions = [0.0, 0.80, 2.20, 3.00]
    labels = ["vs 218", "vs H33", "vs 218", "vs H33"]
    colors = [BLUE, BLUE, RUST, RUST]
    left.set_xlim(-4.3, 14.5)
    left.set_ylim(3.9, -1)
    left.set_xticks([-4, 0, 4, 8, 12])
    left.set_yticks(y_positions, labels)
    left.set_xlabel("Hourly MAE reduction (%)", fontsize=7.3, labelpad=4, color=INK)
    left.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    style_axes(left)
    left.spines["left"].set_visible(False)
    for i, r in enumerate(interval_rows):
        y = y_positions[i]
        point = float(r["gain_pct"])
        lo, hi = float(r["ci95_low_pct"]), float(r["ci95_high_pct"])
        assert lo <= point <= hi
        c = colors[i]
        left.errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt="o", color=c,
                      ms=4.2, mew=0.7, capsize=2.0, elinewidth=1.05, zorder=4)
        left.annotate(f"{point:+.2f}%", (point, y), xytext=(0, 5),
                      textcoords="offset points", ha="center", va="bottom",
                      fontsize=7.0, color=INK,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25})
    left.axhline(1.50, color=GRID, linewidth=0.55, zorder=0)
    group_y = [(y_positions[0] + y_positions[1]) / 2,
               (y_positions[2] + y_positions[3]) / 2]
    for y, label in zip(group_y, ("Development\n16 homes", "Independent\n8 homes"), strict=True):
        left.text(-0.43, y, label, transform=left.get_yaxis_transform(), ha="right",
                  va="center", fontsize=6.0, color=INK, weight="bold", clip_on=False)

    right.set_xlim(-0.49, 1.48)
    right.set_ylim(-9.25, 9.8)
    right.set_xticks([0, 1], ["Development", "Independent"])
    right.set_yticks([-8, -4, 0, 4, 8])
    right.set_ylabel("Error change (percentage points)", fontsize=7.1, labelpad=3, color=INK)
    style_axes(right, grid_axis="y")
    right.spines["left"].set_color(AXIS)
    right.axhline(0, color=AXIS, linewidth=0.8, zorder=2)
    bar_specs = [(-0.24, "daily_component_pp", PALE_BLUE, BLUE, ""),
                 (0.00, "remainder_pp", PALE_RUST, RUST, "///")]
    for i, r in enumerate(component_rows):
        for dx, field, fill, edge, hatch in bar_specs:
            value = float(r[field])
            xpos = i + dx
            right.bar(xpos, value, width=0.19, color=fill, edgecolor=edge, hatch=hatch,
                      linewidth=0.75, zorder=3)
            right.annotate(f"{value:+.2f}", (xpos, value), xytext=(0, 3 if value >= 0 else -3),
                           textcoords="offset points", ha="center",
                           va="bottom" if value >= 0 else "top", fontsize=6.5, color=INK)
        net = float(r["net_change_pp"])
        xpos = i + 0.24
        right.plot(xpos, net, "o", ms=4.1, mfc=INK, mec="white", mew=0.55, zorder=4)
        right.annotate(f"{net:+.2f}".replace("-", "−"), (xpos, net),
                       xytext=(4 if net < 0 else 0, 5), textcoords="offset points",
                       ha="center", va="bottom", fontsize=6.5, color=INK)
    legend = [Patch(facecolor=PALE_BLUE, edgecolor=BLUE, label="Daily-total component"),
              Patch(facecolor=PALE_RUST, edgecolor=RUST, hatch="///", label="Remainder"),
              Line2D([], [], color=INK, marker="o", linestyle="none", markersize=4,
                     label="Net change")]
    right.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.23),
                 ncol=2, frameon=False, fontsize=5.6, handlelength=1.0,
                 handletextpad=0.35, columnspacing=0.7)
    save(fig, out, "fig3-h36-en")


def make_c1(data_dir: Path, out: Path):
    table = rows(data_dir / "fig_c_horizon_mae.csv")
    cohorts = [("original", "Initial H33 test"), ("later", "H34 independent cohort")]
    models = [("H23", BLUE, "o", "--"), ("H33", RUST, "s", "-")]
    limits = [float(r["improvement_vs_218_percent"]) for r in table
              if r["model"] in {"H23", "H33"}]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.42), sharex=True, sharey=True,
                             facecolor="white", gridspec_kw={"wspace": 0.16})
    for ax, (cohort, label) in zip(axes, cohorts, strict=True):
        for model, color, marker, linestyle in models:
            sub = sorted((r for r in table if r["cohort"] == cohort and r["model"] == model),
                         key=lambda r: int(r["horizon"]))
            if len(sub) != 24:
                raise ValueError(f"Expected 24 horizons for {cohort}/{model}, got {len(sub)}")
            xx = [int(r["horizon"]) for r in sub]
            yy = [float(r["improvement_vs_218_percent"]) for r in sub]
            ax.plot(xx, yy, color=color, marker=marker, linestyle=linestyle, linewidth=1.15,
                    markersize=2.5, markeredgewidth=0.35, label=model)
        ax.axhline(0, color=AXIS, linewidth=0.75, zorder=0)
        ax.set_title(label, loc="left", fontsize=7.8, weight="bold", color=INK, pad=5)
        ax.set_xlim(0.7, 24.3)
        ax.set_ylim(min(limits) - 1.2, max(limits) + 1.2)
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        style_axes(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.45)
    axes[0].set_ylabel("Hourly MAE reduction vs 218 (%)", fontsize=7.2, labelpad=3, color=INK)
    for ax in axes:
        ax.set_xlabel("Forecast hour", fontsize=7.2, labelpad=3, color=INK)
    handles = [Line2D([], [], color=BLUE, marker="o", linestyle="--", linewidth=1.1, markersize=3, label="H23"),
               Line2D([], [], color=RUST, marker="s", linewidth=1.1, markersize=3, label="H33")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.01), ncol=2,
               frameon=False, fontsize=7.0, handlelength=1.3, columnspacing=1.0)
    fig.subplots_adjust(top=0.79, bottom=0.25, left=0.12, right=0.98)
    save(fig, out, "fig-c1-horizon-mae-en")


def make_c2(data_dir: Path, out: Path):
    table = rows(data_dir / "fig_f_weekpart_horizon.csv")
    cohorts = [("original", "Initial H33 test"), ("later", "H34 independent cohort")]
    days = [("工作日", "Weekday"), ("周末", "Weekend")]
    intervals = [(1, 6), (7, 12), (13, 18), (19, 24)]
    ceiling = max(5, *(abs(float(r["improvement_vs_218_percent"])) for r in table))
    cmap = plt.get_cmap("RdBu")
    norm = TwoSlopeNorm(vmin=-ceiling, vcenter=0, vmax=ceiling)
    fig = plt.figure(figsize=(WIDTH, 2.35), facecolor="white")
    positions = [(0.15, 0.35, 0.36, 0.43), (0.60, 0.35, 0.36, 0.43)]
    for (cohort, title), box in zip(cohorts, positions, strict=True):
        ax = fig.add_axes(box)
        ax.set_title(title, loc="left", fontsize=7.8, weight="bold", color=INK, pad=5)
        ax.set_xlim(0, 4)
        ax.set_ylim(2, 0)
        ax.set_xticks([i + 0.5 for i in range(4)], ["1–6", "7–12", "13–18", "19–24"])
        ax.set_yticks([0.5, 1.5], ["Weekday", "Weekend"])
        ax.tick_params(length=0, labelsize=6.8, pad=3, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        for yi, (day_cn, _) in enumerate(days):
            for xi, (start, end) in enumerate(intervals):
                matches = [r for r in table if r["cohort"] == cohort and r["day_group"] == day_cn
                           and int(r["first_step"]) == start and int(r["last_step"]) == end]
                if len(matches) != 1:
                    raise ValueError(f"Missing/duplicate cell for {cohort}/{day_cn}/{start}-{end}")
                r = matches[0]
                value = float(r["improvement_vs_218_percent"])
                origins = int(r["origins"])
                ax.add_patch(plt.Rectangle((xi, yi), 1, 1, facecolor=cmap(norm(value)),
                                           edgecolor="white", linewidth=1.0))
                color = "white" if abs(value) / ceiling > 0.57 else "#10181e"
                ax.text(xi + 0.5, yi + 0.43, f"{value:.2f}%", ha="center", va="center",
                        fontsize=6.4, color=color, weight="bold")
                ax.text(xi + 0.5, yi + 0.67, f"({origins:,})", ha="center", va="center",
                        fontsize=5.5, color=color)
        ax.set_xlabel("Forecast-hour interval", fontsize=6.7, labelpad=4, color=INK)
    fig.text(0.045, 0.53, "Day type", rotation=90, ha="center", va="center", fontsize=6.7, color=INK)
    scale_ax = fig.add_axes((0.32, 0.145, 0.36, 0.032))
    scale = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=scale_ax,
                         orientation="horizontal", ticks=[-ceiling, 0, ceiling])
    scale.set_ticklabels([f"−{ceiling:.1f}%", "0", f"+{ceiling:.1f}%"])
    scale.ax.tick_params(labelsize=6, length=2, pad=2)
    scale.solids.set_rasterized(False)
    scale.outline.set_visible(False)
    fig.text(0.5, 0.025, "Hourly MAE reduction vs 218 (%)", ha="center", va="bottom",
             fontsize=6.8, color=MUTED)
    save(fig, out, "fig-c2-weekpart-horizon-en")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 7.2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "home-energy-report-figures",
        "pdf.fonttype": 42,
    }):
        make_fig3(args.data_dir, args.out_dir)
        make_c1(args.data_dir, args.out_dir)
        make_c2(args.data_dir, args.out_dir)
    print(f"Wrote three figures at {WIDTH * 25.4:.1f} mm page width to {args.out_dir}")


if __name__ == "__main__":
    main()
