"""Render the frozen H33 method diagram without reading experimental arrays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from figure_support import chinese_font, output_directory

BLUE, INK, SUBTLE = "#125D91", "#182D40", "#445B6C"


def figure(figsize, title, subtitle, foot):
    fig = plt.figure(figsize=figsize)
    fig.text(0.065, 0.945, title, fontsize=18, fontweight="bold", color=INK, va="top")
    fig.text(0.065, 0.882, subtitle, fontsize=9.6, color=SUBTLE, va="top")
    fig.text(0.065, 0.035, foot, fontsize=8.4, color=SUBTLE, va="bottom", linespacing=1.35)
    return fig


def architecture():
    fig = figure(
        (9.4, 4.75), "H33 的日总量与小时分配",
        "以数据源钟 00:00 为发报起点，用此前 168 小时的用电和已知日历信息预测未来 24 小时。",
        "H23 与 H33 对同一次发报共用日总量。固定混合改变该总量在 24 个小时之间的分配。",
    )
    ax = fig.add_axes([0.065, 0.15, 0.89, 0.635])
    ax.set_axis_off()

    def box(x, y, w, height, title, detail, highlighted=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, height, boxstyle="round,pad=0.008,rounding_size=0.023",
            facecolor=BLUE if highlighted else "#F1F6FA",
            edgecolor=BLUE if highlighted else "#B3C8D8", lw=1.0, zorder=2, transform=ax.transAxes,
        ))
        ax.text(x + 0.016, y + height - 0.055, title, transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", va="top", color="white" if highlighted else INK, zorder=3)
        ax.text(x + 0.016, y + height - 0.124, detail, transform=ax.transAxes, fontsize=8.4,
                linespacing=1.35, va="top", color="#EDF7FF" if highlighted else SUBTLE, zorder=3)

    def arrow(points):
        xs, ys = zip(*points)
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=SUBTLE, lw=1.05, transform=ax.transAxes, clip_on=False)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], transform=ax.transAxes, arrowstyle="-|>",
                                    mutation_scale=9.5, lw=1.05, color=SUBTLE, shrinkA=0, shrinkB=0))

    box(0.01, 0.70, 0.246, 0.233, "218 强基线", "提供日总量与小时形状")
    box(0.01, 0.38, 0.246, 0.233, "梯度提升树", "预测日总量中位数")
    box(0.01, 0.06, 0.246, 0.233, "ExtraTrees", "估计 24 小时的条件负荷分布")
    box(0.325, 0.52, 0.258, 0.264, "H23 日总量", "两个总量按 1:1 混合\n向条件中位数之和修正（±3%）")
    box(0.325, 0.09, 0.258, 0.264, "H23 小时预测", "依条件分布分配总量\n最小化条件绝对误差")
    box(0.668, 0.70, 0.309, 0.233, "218 的匹配小时形状", "将非负曲线缩放到 H23 日总量")
    box(0.668, 0.26, 0.309, 0.30, "H33 日前预测", "80% H23 + 20% 匹配形状\n输出 24 小时曲线与日总量", True)

    arrow([(0.265, 0.897), (0.662, 0.897)])
    arrow([(0.265, 0.757), (0.291, 0.757), (0.291, 0.708), (0.320, 0.708)])
    arrow([(0.265, 0.498), (0.292, 0.498), (0.292, 0.609), (0.320, 0.609)])
    arrow([(0.265, 0.176), (0.320, 0.176)])
    arrow([(0.265, 0.258), (0.305, 0.258), (0.305, 0.548), (0.320, 0.548)])
    arrow([(0.451, 0.512), (0.451, 0.362)])
    arrow([(0.591, 0.657), (0.625, 0.657), (0.625, 0.761), (0.662, 0.761)])
    arrow([(0.591, 0.237), (0.623, 0.237), (0.623, 0.366), (0.662, 0.366)])
    arrow([(0.824, 0.690), (0.824, 0.570)])
    return fig

if __name__ == "__main__":
    with plt.rc_context({"font.family": chinese_font()}):
        fig = architecture()
        fig.savefig(output_directory() / "a_h33_method.png", dpi=300, facecolor="white")
        plt.close(fig)
