"""Render Figure 4 from the archived scenarios, using Matplotlib 3.10.1."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, RUST = "#18364a", "#006f71", "#a84416"


def render(data, out, ru):
    def tr(a, b):
        return b if ru else a

    def num(x):
        return f"{x:g}".replace(".", tr(".", ",")).replace("-", "−")

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 2.9))
    fig.subplots_adjust(wspace=.37)
    for a in (ax, bx):
        a.grid(axis="y", color="#dce5eb", lw=.8)
        a.tick_params(length=0, pad=4)
        a.set_axisbelow(True)
        for edge in a.spines.values():
            edge.set_visible(False)
    rows = data["scenarios"]
    row = rows["50"]
    crossing = row["break_even"]
    cost = data["review_per_1000"] / 1e6
    end = 30 * row["avoided_per_sweep"] / 1e6 - cost
    ax.set(xlim=(0, 30), ylim=(-1.55, 1.55), yticks=[-1, -.5, 0, .5, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: num(x)))
    ax.axhline(0, color=INK, lw=.9)
    for x, y, color in [(0, -cost, RUST), (30, end, TEAL)]:
        ax.fill_between([x, crossing], [y, 0], color=color, alpha=.10)
        ax.plot([x, crossing], [y, 0], color=color, lw=2.5)
    ax.scatter(crossing, 0, s=36, color=INK, zorder=5)
    ax.annotate(num(round(crossing, 1)), xy=(crossing, 0), xytext=(10, .65),
                ha="center", weight="bold", arrowprops=dict(arrowstyle="-", color=INK))
    ax.set_title(tr("A   Net tokens saved at 50% (M)", "А   Экономия при 50% повторов, млн"),
                 fontsize=10.5, fontweight="bold", loc="left", pad=9)
    ax.set_xlabel(tr("Sweeps of the same workload", "Проходы по тем же вопросам"), labelpad=6)
    values = [v["first_positive_sweep"] for v in rows.values()]
    labels = [f"{k}%" for k in rows]
    colors = [TEAL if k == "50" else "#668396" for k in rows]
    bars = bx.bar(labels, values, color=colors, width=.68)
    bx.bar_label(bars, padding=2, fontweight="bold")
    bx.set(ylim=(0, 67), yticks=[0, 15, 30, 45, 60])
    bx.set_title(tr("B   First sweep with net savings", "Б   Первый проход с экономией"),
                 fontsize=10.5, fontweight="bold", loc="left", pad=9)
    bx.set_xlabel(tr("Share of recurring requests", "Доля повторных запросов"), labelpad=6)
    fig.savefig(out, bbox_inches="tight", pad_inches=.05, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ru", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "submission/figures/break-even.pdf")
    args = p.parse_args()
    render(json.loads((ROOT / "results/cqa-holdout/sensitivity.json").read_bytes()), args.out, args.ru)
