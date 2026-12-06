"""Plot the prospective H36 result and the retrospective error split."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_support import chinese_font, output_directory
import numpy as np

OUT = output_directory()
ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))



def main():
    development = load("evidence/h36-development.json")
    independent = load("evidence/h36-independent.json")
    components = load("evidence/h36-decomposition.json")["decomposition_vs_h33"]
    blue, red, ink = "#135C8A", "#A44731", "#213748"
    specs = [("开发 · 16 户", development, blue), ("独立 · 8 户", independent, red)]
    with plt.rc_context({"font.family": chinese_font(), "font.size": 10, "axes.unicode_minus": False,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink}):
        fig, (left, right) = plt.subplots(ncols=2, figsize=(10.0, 4.0))
        fig.subplots_adjust(left=0.132, right=0.962, top=0.74, bottom=0.255, wspace=0.48)
        fig.text(0.065, 0.937, "H36 的开发收益未在新八户复现", fontsize=18, weight="bold", va="top")
        fig.text(0.065, 0.85, "同批比较均先按住户汇总三次训练，再对住户等权。", fontsize=9, va="top")
        left.set_title("a  小时 MAE 改善与七日配对 95% 区间", loc="left", weight="bold", fontsize=10, pad=9)
        labels = []
        for i, (cohort, outcome, color) in enumerate(specs):
            for j, (ref, label) in enumerate((("reference", "218"), ("h33", "H33"))):
                y = i * 2 + j
                r = outcome["comparisons"]["factorized_vs_" + ref]
                x = 100 * r["mean"][0]
                low, high = np.array(r["paired_hourly_ci95"]["7"]) * 100
                assert low <= x <= high
                left.errorbar(x, y, xerr=[[x - low], [high - x]], fmt="o", color=color, capsize=3, lw=1.55, ms=5.8)
                labels.append(f"{cohort}／{label}")
        left.axvline(0, color="#718597", lw=1)
        left.set_yticks(np.arange(4), labels)
        left.set_ylim(3.55, -0.55)
        left.set_xlim(-4.5, 14.5)
        left.set_xlabel("改善（%）")
        left.grid(axis="x", color="#E3EAF0")
        right.set_title("b  H36 相对 H33 的误差分解", loc="left", weight="bold", fontsize=10, pad=9)
        pos = np.arange(2)
        rows = np.array([list(components[k].values()) for k in ("development", "independent")]) * 100
        right.bar(pos, rows[:, 0], width=0.47, color=red, label="总量项")
        right.bar(pos, rows[:, 1], width=0.47, color=blue, label="其余项")
        right.scatter(pos, rows[:, 2], c=ink, edgecolors="white", zorder=4, label="净变化")
        for slot, row in zip(pos, rows, strict=True):
            for value, color in zip(row, (red, blue, ink), strict=True):
                right.text(slot + 0.27, value, f"{value:+.2f}", va="center", color=color, fontsize=9)
        right.set_xlim(-0.47, 1.62)
        right.set_ylim(-8.2, 9.4)
        right.axhline(0, color="#718597", lw=1)
        right.set_xticks(pos, ["开发", "独立"])
        right.set_ylabel("误差变化（百分点）")
        right.grid(axis="y", color="#E3EAF0")
        right.legend(loc="upper left", bbox_to_anchor=(0, -0.21), ncol=3,
                     handletextpad=0.5, columnspacing=0.8, frameon=False, fontsize=8.5)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#B3C3D0")
            ax.tick_params(axis="y", length=0, pad=5)
        fig.text(0.065, 0.035, "开发组 2,475 个起点，独立组 1,180 个起点。右图用各户 H33 小时 MAE 归一化，正值表示误差增加。",
                 fontsize=8.1, color="#4B5B6A")
        fig.savefig(OUT / "h36_development_independent.png", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()

