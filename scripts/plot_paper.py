"""Generate the primary paper's vector figures with Matplotlib 3.9.4."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, RUST = "#18364a", "#006f71", "#a84416"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def write(fig, name):
    fig.savefig(ROOT / "submission/figures" / f"{name}.pdf",
                metadata={"CreationDate": None}, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def diagram():
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    ax.set(xlim=(0, 100), ylim=(0, 54))
    ax.axis("off")

    def node(x, y, title, detail, color, shade):
        ax.add_patch(FancyBboxPatch((x-14.6, y-5), 29.2, 10,
                                    boxstyle="round,pad=.14,rounding_size=1.3",
                                    fc=shade, ec=color, lw=.9))
        ax.text(x, y+1.5, title, color=color, ha="center", va="center", weight="bold")
        ax.text(x, y-1.9, detail, ha="center", va="center", fontsize=9.5)

    def arrow(a, b, color=INK):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.3,
                    shrinkA=1, shrinkB=1, mutation_scale=11, color=color))

    left = TEAL, "#edf8f6"
    right = INK, "#eff4f8"
    for x, text, color in [(25, "EARLIER REQUEST", TEAL), (75, "CURRENT REQUEST", INK)]:
        ax.text(x, 51, text, ha="center", va="center", weight="bold", color=color)
        arrow((x, 37.7), (x, 33.3), color)
        arrow((x, 22.7), (x, 17.3), color)
    node(25, 43, "Historical search", "20 candidates", *left)
    node(25, 28, "Passage review", "Choose one or abstain", *left)
    node(25, 12, "Memory entry", "Text + optional ID", *left)
    node(75, 43, "Raw retrieval", "Keep 100 candidates", *right)
    node(75, 28, "Rerank and fuse", "Retain raw ranks", *right)
    node(75, 12, "Check eligibility", "Is the ID in raw top 10?", *right)
    arrow((39.9, 12), (60.1, 12), TEAL)
    ax.text(50, 16.4, "E5 match", ha="center", weight="bold", color=TEAL)
    ax.text(50, 13.5, "gap ≥ 0.06", ha="center", fontsize=9.3)
    arrow((75, 6.5), (75, 3))
    ax.text(75, 1.2, "Promote to first or keep the fused order", ha="center",
            va="center", weight="bold")
    write(fig, "librarian-policy")


def recurrence():
    bright = json.loads((ROOT / "results/group9/summary.json").read_text())["confirmation"]["rates"]
    cqa = json.loads((ROOT / "results/cqa/summary.json").read_text())["rates"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.62), sharey=True)
    fig.subplots_adjust(wspace=.14)
    for ax, data, title, methods in [
        (axes[0], bright, "BRIGHT · nine evaluation tasks",
         [("current_top10", "Selective"), ("route_10", "Bypass")]),
        (axes[1], cqa, "CQADupStack · eight forums",
         [("selective", "Selective"), ("nearest", "No margin")])]:
        x = sorted(int(k) for k in data)
        ref = "fusion" if data is bright else "base"
        rows = [data[str(k)]["means"] for k in x]
        ax.axhline(0, color="#8395a1", lw=.85)
        for (key, label), style, color in zip(methods, ("o-", "s--"), (TEAL, RUST)):
            ax.plot(x, [r[key]-r[ref] for r in rows], style, color=color, lw=2,
                    markersize=4, label=label)
        ax.set_title(title, fontsize=10.4, color=INK, fontweight="bold", pad=9)
        ax.set(xticks=[0, 25, 50, 75, 100], ylim=(-.52, 1.53),
               yticks=[-.5, 0, .5, 1, 1.5], xlabel="Recurrence weight (%)")
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e3e9ed", lw=.8)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=9, frameon=False, borderaxespad=.15)
    axes[0].set_ylabel("Change in nDCG@10 (points)")
    write(fig, "recurrence-weights")


if __name__ == "__main__":
    diagram()
    recurrence()
