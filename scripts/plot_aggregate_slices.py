"""Regenerate the two aggregate hour-by-hour figures from the archived CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from figure_support import chinese_font, output_directory

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {"original": "H33 原独立验收", "later": "H34 独立批"}


def rows(name):
    with (ROOT / "evidence" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    out = output_directory()
    plt.rcParams.update({"font.family": chinese_font(), "axes.unicode_minus": False})
    horizon = rows("fig_c_horizon_mae.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True, layout="constrained")
    for ax, (batch, label) in zip(axes, COHORTS.items(), strict=True):
        for model, color in (("H23", "#5291B5"), ("H33", "#125D91")):
            group = sorted((r for r in horizon if r["cohort"] == batch and r["model"] == model),
                           key=lambda row: int(row["horizon"]))
            assert [int(r["horizon"]) for r in group] == list(range(1, 25))
            ax.plot(range(1, 25), [float(r["improvement_vs_218_percent"]) for r in group],
                    label=model, color=color)
        ax.axhline(0, color="#7D91A0", linewidth=0.9)
        ax.set(title=label, xlabel="预测步（小时）", xticks=[1, 4, 8, 12, 16, 20, 24])
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel("相对 218 的等户 MAE 改善（%）")
    fig.savefig(out / "c_horizon_mae.png", dpi=240)
    plt.close(fig)

    weekpart = rows("fig_f_weekpart_horizon.csv")
    limit = max(5, max(abs(float(r["improvement_vs_218_percent"])) for r in weekpart))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), layout="constrained")
    for ax, (batch, label) in zip(axes, COHORTS.items(), strict=True):
        lookup = {(r["day_group"], int(r["first_step"])): float(r["improvement_vs_218_percent"])
                  for r in weekpart if r["cohort"] == batch}
        cells = np.array([[lookup[period, lead] for lead in (1, 7, 13, 19)] for period in ("工作日", "周末")])
        image = ax.imshow(cells, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        ax.set(title=label, xlabel="预测步（小时）", xticks=range(4),
               xticklabels=["1–6", "7–12", "13–18", "19–24"], yticks=[0, 1],
               yticklabels=["工作日", "周末"])
        for (row, col), value in np.ndenumerate(cells):
            ax.text(col, row, f"{value:+.1f}%", ha="center", va="center",
                    color="white" if abs(value) > 0.55 * limit else "#182D40")
    fig.colorbar(image, ax=axes.tolist(), label="等户小时 MAE 改善（%）", shrink=0.7)
    fig.savefig(out / "f_weekpart_horizon.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
