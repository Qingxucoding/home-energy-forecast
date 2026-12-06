"""Draw the shared encoder and two fitted output heads used in the H36 ablation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_support import chinese_font, output_directory
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = output_directory()
ROOT = Path(__file__).resolve().parents[1]



def main():
    ink, blue, teal, border = "#203545", "#185B82", "#28716D", "#A5BCCB"
    with plt.rc_context({"font.family": chinese_font(), "svg.fonttype": "path", "text.color": ink}):
        fig = plt.figure(figsize=(9.2, 2.50))
        ax = fig.add_axes([0.04, 0.05, 0.92, 0.88])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        def box(x, y, w, h, title, text, face="#F0F6FA", edge=border):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.009,rounding_size=0.025",
                                        linewidth=1, facecolor=face, edgecolor=edge))
            ax.text(x + w/2, y + h*0.68, title, weight="bold", size=10.5, ha="center", va="center", color=edge if edge != border else ink)
            ax.text(x + w/2, y + h*0.31, text, size=8.7, ha="center", va="center", linespacing=1.32)

        def line(points):
            x, y = zip(*points)
            if len(points) > 2:
                ax.plot(x[:-1], y[:-1], lw=1.0, color="#617989")
            ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", lw=1.0,
                                        mutation_scale=9, color="#617989", shrinkA=0, shrinkB=0))

        box(0.01, 0.35, 0.215, 0.30, "168 小时用电史", "依次组成 7 个 24 小时向量")
        box(0.285, 0.35, 0.245, 0.30, "相同的 LSTM 编码结构", "末步状态、七段历史均值\n与发报时点日历特征")
        box(0.635, 0.62, 0.348, 0.27, "直接预测", "输出 24 个非负小时值，再求日总量", "#EDF5FB", blue)
        box(0.635, 0.12, 0.348, 0.27, "分解式预测（H36）", "预测日总量与 24 个份额，再逐小时相乘", "#EDF6F3", teal)
        line([(0.235,.50),(.275,.50)])
        line([(.540,.50),(.580,.50),(.580,.755),(.625,.755)])
        line([(.540,.50),(.580,.50),(.580,.255),(.625,.255)])
        ax.text(0.01, 0.06, "两组分别训练，共用小时绝对误差损失、样本与种子。", fontsize=8.4, color="#526A7A")
        fig.savefig(OUT/"lstm_heads.png", dpi=300, facecolor="white")
        fig.savefig(OUT/"lstm_heads.svg", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()

