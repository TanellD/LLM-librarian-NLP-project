"""Render vector charts for the README and optional local LaTeX project."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, AMBER = "#17324A", "#00756D", "#A84A14"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "librarian", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def render(fig, name, paper):
    target = ROOT / "results/figures"
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / (name + ".svg"), metadata={"Date": None})
    if paper:
        dest = ROOT / "submission/figures"
        dest.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def interval_chart(rows, paper):
    fig, ax = plt.subplots(figsize=(7.25, 2.95))
    fig.subplots_adjust(left=.315, right=.87, bottom=.25, top=.86)
    ax.set_xlim(-3, 13)
    ax.set_ylim(-.55, len(rows)-.4)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    ax.grid(axis="x", color="#DEE6EC")
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows][::-1])
    ax.set_xlabel("Change in nDCG@10 vs. Reasoning-3B (points)", labelpad=8)
    for i, (_, row) in enumerate(reversed(rows)):
        lo, hi = row["ci"]
        gain = row["gain"]
        color = TEAL if gain > 0 else AMBER
        ax.errorbar(gain, i, xerr=[[gain-lo], [hi-gain]], color=color,
                    fmt="o", capsize=4, lw=2, markersize=6)
        ax.text(13.7, i, f"{gain:+.2f}", va="center", weight="bold", color=color)
    fig.text(.018, .925, "Historical evidence", weight="bold")
    fig.text(.315, .925, "Paired 95% intervals", weight="bold")
    fig.text(.89, .925, "Gain", weight="bold")
    render(fig, "evidence", paper)


def trend(rows, name, label, color, ticks, paper):
    fig, ax = plt.subplots(figsize=(6.65, 3.05))
    fig.subplots_adjust(left=.105, right=.955, bottom=.25, top=.85)
    x = [pct for pct, _ in rows]
    y = [r["gain"] for _, r in rows]
    lo, hi = zip(*(r["ci"] for _, r in rows))
    ax.set_xticks(x, [f"{v}%" for v in x])
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])
    ax.grid(axis="y", color="#DEE6EC")
    ax.axhline(0, color=INK, linewidth=1.1)
    ax.set_xlabel(label, labelpad=8)
    ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
    ax.plot(x, y, "o-", lw=2, color=color, markersize=6)
    for pct, value in zip(x, y):
        ax.annotate(f"{value:+.2f}", (pct, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9,
                    color=color, weight="bold", bbox=dict(fc="white", ec="none", alpha=.87, pad=.6))
    fig.text(.04, .92, "Change in nDCG@10 vs. Reasoning-3B (points)", weight="bold")
    fig.text(.96, .92, "95% interval", ha="right")
    render(fig, name, paper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="Also write PDFs under submission/")
    paper = parser.parse_args().paper
    data = json.loads((ROOT / "results/summary.json").read_text())
    interval_chart([
        ("Supplied, insertion allowed", data["memory"]["resolved"]),
        ("Supplied, top 100 only", data["memory"]["resolved_top100"]),
        ("Up to three label checks", data["memory"]["three_checks"]),
        ("First result, unchecked", data["ablations"]["unchecked"]),
        ("AI majority", data["automated"]["official"]),
    ], paper)
    traffic = sorted((round(100*float(k)), v) for k, v in data["recurrence"].items())
    trend(traffic, "recurrence", "Recurring share of questions", TEAL, [-2, 0, 2, 4, 6, 8, 10], paper)
    errors = sorted((round(100*float(k.split("/")[0])), v)
                    for k, v in data["feedback"].items() if k.endswith("/0.2"))
    trend(errors, "feedback", "False acceptance rate at 20% false rejection",
          AMBER, [-2, -1, 0, 1, 2, 3, 4], paper)
