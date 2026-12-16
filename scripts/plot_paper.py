"""Generate the primary paper's vector figures with Matplotlib 3.9.4."""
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


def recurrence_estimates():
    """Reweight fixed histories and bootstrap paired question differences for Figure 3."""
    import group9 as bright
    import cqa_replay as cqa
    from librarian.evaluation import paired

    pools = bright.read(bright.OUT / "candidates.json")
    records = bright.validate(pools, bright.read(bright.OUT / "record.json"), expected=1077)
    measures = {
        "BRIGHT": ([bright.measure(d, pools, records)[0] for d in bright.TASKS[3:]],
                   bright.read(bright.OUT / "summary.json")["confirmation"]["rates"],
                   "fusion", ("current_top10", "route_10")),
        "CQADupStack": ([{str(r): v for r, v in cqa.evaluate(d)[1].items()} for d in cqa.DOMAINS],
                       cqa.read(cqa.OUT / "summary.json")["rates"],
                       "base", ("selective", "nearest")),
    }
    estimates = {}
    for tasks, rates, baseline, methods in measures.values():
        for method in methods:
            series = []
            for rate in sorted(rates, key=int):
                delta = [task[rate][method] - task[rate][baseline] for task in tasks]
                mean = sum(v.mean() for v in delta) / len(delta)
                stored = rates[rate]["means"]
                assert abs(mean - (stored[method] - stored[baseline])) < 2e-8
                lo, hi = paired(delta, draws=10000, seed=20261213)
                series.append((int(rate), mean, lo, hi))
            estimates[method] = series
    return estimates


def recurrence_figure(estimates):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.25), sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.20, top=.88, wspace=.10)
    for ax, title, methods, legend in [
        (axes[0], "BRIGHT · 9 evaluation tasks",
         [("current_top10", "Selective promotion"), ("route_10", "Bypass GroupRank")], "upper left"),
        (axes[1], "CQADupStack · 8 forums",
         [("selective", "Margin of 0.06"), ("nearest", "No margin")], "lower left")]:
        ax.axhline(0, color="#708392", lw=1.1)
        for (key, label), style, color, shift in zip(
                methods, ("o-", "s--"), (TEAL, RUST), (-.85, .85), strict=True):
            x, y, lo, hi = zip(*estimates[key])
            # Separate only the interval bars. The markers stay at the true rates.
            bars = [r + shift for r in x]
            ax.vlines(bars, lo, hi, lw=1.15, color=color)
            for end in (lo, hi):
                ax.hlines(end, [r - .8 for r in bars], [r + .8 for r in bars], lw=1.15, color=color)
            ax.plot(x, y, style, color=color, lw=1.85, markersize=4.6,
                    markeredgecolor="white", markeredgewidth=.45, label=label)
        ax.set_title(title, fontsize=11, color=INK, fontweight="bold", pad=9)
        ax.set(xlim=(-3, 104), xticks=[0, 10, 25, 50, 75, 100], ylim=(-1.55, 2.2),
               yticks=[-1.5, -1, -.5, 0, .5, 1, 1.5, 2], xlabel="Recurrence weight (%)")
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e3e9ed", lw=.8)
        ax.set_axisbelow(True)
        ax.legend(loc=legend, fontsize=9.5, frameon=True, framealpha=1, edgecolor="none",
                  borderaxespad=.12, borderpad=.25, labelspacing=.3)
    axes[0].set_ylabel("Change in nDCG@10 (points)")
    return fig


if __name__ == "__main__":
    diagram()
    write(recurrence_figure(recurrence_estimates()), "recurrence-weights")
