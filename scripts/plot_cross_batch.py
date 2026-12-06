"""Draw the H33 report comparison from the committed-array readback summary."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_support import chinese_font, output_directory

OUT = output_directory()
ROOT = Path(__file__).resolve().parents[1]



def main():
    group = json.loads((ROOT / "evidence/h33-batches.json").read_text(encoding="utf-8"))["cohorts"]
    blue, teal, slate, ink = "#1A5E84", "#267C74", "#627487", "#203545"
    labels = ["H33 原验收", "H34 独立批", "H36 独立批"]
    rules = list(zip(labels, group.values(), (blue, teal, slate), strict=True))
    style = {"font.family": chinese_font(), "font.size": 10, "axes.unicode_minus": False,
             "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
             "svg.fonttype": "path"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(9.2, 3.72))
        fig.text(0.055, 0.942, "H33 在三个独立批次中的表现", fontsize=18, fontweight="bold", va="top")
        fig.text(0.055, 0.845, "图中点为等户小时 MAE 改善，线为七日配对 95% 区间。", fontsize=9.3, va="top")
        left = fig.add_axes([0.22, 0.255, 0.332, 0.465])
        right = fig.add_axes([0.665, 0.255, 0.280, 0.465], sharey=left)
        left.set_title("a  对照同批 218 强基线", loc="left", fontsize=11, fontweight="bold", pad=8)
        right.set_title("b  对照同批 H23，日总量相同", loc="left", fontsize=11, fontweight="bold", pad=8)
        for y, (_, batch, color) in enumerate(rules):
            gain = 100 * batch["equal_home_gain_vs_218"][0]
            lo, hi = [100 * value for value in batch["seven_day_hourly_gain_ci95_vs_218"]]
            left.errorbar(gain, y, xerr=[[gain-lo], [hi-gain]], fmt="o", color=color, capsize=3, lw=1.45)
            left.annotate(f"{gain:.2f}%", (gain, y), xytext=(0, 9), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8.6, color=color)
            shape = batch["h33_vs_h23_at_same_daily_total"]
            gain = 100 * shape["hourly_gain"]
            lo, hi = [100 * value for value in shape["seven_day_hourly_gain_ci95"]]
            right.errorbar(gain, y, xerr=[[gain-lo], [hi-gain]], fmt="o", color=color, capsize=3, lw=1.45)
            right.annotate(f"{gain:.3f}%", (gain, y), xytext=(0, 9), textcoords="offset points",
                           ha="center", va="bottom", fontsize=8.6, color=color)
        left.axvline(5, color="#80909E", lw=1, ls=(0, (4, 3)))
        left.set_yticks(range(3), [
            f"{label}（{item['origins']:,} 起点）" for label, item, _ in rules
        ])
        left.set_ylim(2.52, -0.55)
        left.set_xlim(1.55, 7.05)
        left.set_xticks(range(2, 8))
        right.set_xlim(0, 1.23)
        right.set_xticks([0, 0.3, 0.6, 0.9, 1.2])
        right.tick_params(axis="y", labelleft=False)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E2EBF0", linewidth=0.8)
            ax.tick_params(axis="y", length=0, pad=8)
            for side in ("left", "top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#AABCC8")
            ax.set_xlabel("小时 MAE 改善（%）", labelpad=6)
        fig.text(0.055, 0.061, "虚线为原验收的 5% 点估计门槛。后两批使用各自的同批 218；区间刻画给定住户的日期波动。",
                 fontsize=8.7, color=slate)
        fig.savefig(OUT / "h33_across_batches.png", dpi=300, facecolor="white")
        fig.savefig(OUT / "h33_across_batches.svg", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()

