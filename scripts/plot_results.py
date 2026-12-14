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
    svg = target / (name + ".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_bytes(b"".join(line.rstrip()+b"\n" for line in svg.read_bytes().splitlines()))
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


def transfer_chart(paper=False):
    nvidia = json.loads((ROOT / "results/summary.json").read_bytes())
    other = json.loads((ROOT / "results/diver-v1/summary.json").read_bytes())
    series = [
        ("Reasoning-3B", INK, "o", dict(majority=nvidia["automated"]["official"],
            three_checks=nvidia["memory"]["three_checks"], resolved=nvidia["memory"]["resolved_top100"])),
        ("DIVER 4B", TEAL, "s", other["recurring"]),
        ("DIVER 4B + GroupRank 7B", AMBER, "^", other["grouprank"]),
    ]
    fig, ax = plt.subplots(figsize=(7.35, 3.65))
    fig.subplots_adjust(left=.25, right=.875, bottom=.19, top=.83)
    ax.set_yticks([0,1,2],["Supplied positive","Up to three checks","AI majority"])
    ax.set_ylim(-.5,2.5)
    ax.set_xlim(-4,14)
    ax.grid(axis="x", color="#DEE6EC")
    ax.axvline(0, color=INK, linewidth=1.1)
    for i,(name,color,marker,rows) in enumerate(series):
        for j,k in enumerate(("resolved","three_checks","majority")):
            y = j + .24*(1-i)
            g = rows[k]["gain"]
            lo,hi = rows[k]["ci"]
            ax.errorbar(g,y,xerr=[[g-lo],[hi-g]],color=color,fmt=marker,
                        capsize=3,lw=1.6,markersize=5,label=name if not j else None)
            ax.text(14.6,y,f"{g:+.2f}",va="center",weight="bold",color=color,fontsize=9)
    ax.set_xlabel("Change in nDCG@10 from adding Librarian (points)",labelpad=6)
    fig.legend(loc="upper center",ncol=3,frameon=False,fontsize=9)
    render(fig,"diver",paper)


def sequence_chart(paper=False):
    data = json.loads((ROOT/"results/sequence-v1/summary.json").read_bytes())
    rows = [("Reasoning-3B", "development","nvidia"),("DIVER 4B","development","diver"),
            ("DIVER + GroupRank","development","group"),("E5-small-v2","evaluation","e5"),
            ("DIVER 4B","evaluation","diver")]
    fig, ax = plt.subplots(figsize=(7.25,3.65))
    fig.subplots_adjust(left=.32,right=.88,bottom=.19,top=.91)
    ax.set_xlim(-2.2,2.2)
    ax.set_ylim(-.6,5.5)
    ax.set_xticks([-2,-1,0,1,2])
    ax.set_yticks([])
    ax.grid(axis="x",color="#DEE6EC")
    ax.axvline(0,color=INK,lw=1)
    for y,(title,split,name) in zip([4.4,3.5,2.6,.95,.05],rows):
        r=data[split][name]["mixed"]
        g=r["gain"]
        lo,hi=r["ci"]
        color=TEAL if g>0 else AMBER
        ax.text(-2.35,y,title,ha="right",va="center",fontsize=9)
        ax.errorbar(g,y,xerr=[[g-lo],[hi-g]],fmt="o",color=color,capsize=4,lw=2)
        ax.text(2.35,y,f"{g:+.2f}",va="center",color=color,weight="bold")
    ax.text(-4.45,5.14,"77 abbreviated requests",weight="bold",fontsize=9)
    ax.text(-4.45,1.71,"230 title histories",weight="bold",fontsize=9)
    ax.set_xlabel("Change in nDCG@10 with six mixed candidates (points)",labelpad=6)
    render(fig,"sequence",paper)


def outside_chart(paper=False):
    data = json.loads((ROOT/"results/outside-v1/summary.json").read_bytes())["evaluation"]
    fig, axes = plt.subplots(1,2,figsize=(7.25,2.65),sharey=True)
    fig.subplots_adjust(left=.095,right=.96,top=.77,bottom=.27,wspace=.15)
    for ax,(name,title) in zip(axes,[("e5","E5-small-v2"),("diver","DIVER 4B")]):
        block = data[name]["coverage"]
        total = block["complete_miss"]
        counts = [block["each"+str(n)]["rescues"] for n in (3,10,25,50,100)]
        heights = [100*x/total for x in counts]
        ax.bar(range(5),heights,color=TEAL if name=="e5" else INK,width=.63)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DEE6EC")
        ax.set_xticks(range(5),["3","10","25","50","100"])
        ax.set_yticks([0,10,20,30],["0%","10%","20%","30%"])
        ax.set_ylim(0,37)
        ax.set_title(f"{title} ({total} complete misses)",weight="bold",fontsize=10)
        for i,(n,h) in enumerate(zip(counts,heights)):
            ax.text(i,h+1,str(n),ha="center",weight="bold",fontsize=9)
    fig.text(.5,.045,"Passages retained per historical search engine",ha="center")
    render(fig,"outside",paper)


def encounter_chart(paper=False):
    data = json.loads((ROOT/"results/encounters-v1/summary.json").read_bytes())["depths"]
    depths = [1,2,3,5,10]
    fig,axes = plt.subplots(1,2,figsize=(7.35,3.45),sharey=True)
    fig.subplots_adjust(left=.11,right=.98,bottom=.29,top=.83,wspace=.13)
    for ax,metric,title in zip(axes,["delta","recurring_delta"],
                               ["50% recurring traffic","Recurring questions only"]):
        ax.set_title(title,fontsize=10,weight="bold",pad=9)
        ax.set_xticks(range(5),[str(n) for n in depths])
        ax.set_xlim(-.5,4.5)
        ax.grid(axis="y",color="#DEE6EC")
        ax.axhline(0,color=INK,lw=1.2)
        for key,color,shape,offset,label in [
            ("automatic",AMBER,"o",-.09,"MiniLM majority"),
            ("checks",TEAL,"s",.09,"Label-guided majority")]:
            values = [data[str(n)][key][metric] for n in depths]
            x = [i+offset for i in range(5)]
            y = [v["mean"] for v in values]
            error = [[v["mean"]-v["ci"][0] for v in values],
                     [v["ci"][1]-v["mean"] for v in values]]
            ax.errorbar(x,y,yerr=error,color=color,fmt=shape+"-",ms=4.5,capsize=3,
                        lw=1.3,label=label)
    axes[0].set_ylabel("Change vs. DIVER (points)",fontsize=9)
    fig.text(.54,.15,"Earlier encounters per known issue",ha="center",fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,
               frameon=False,fontsize=9)
    render(fig,"encounters",paper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="Also write PDFs under submission/")
    paper = parser.parse_args().paper
    transfer_chart(paper)
    sequence_chart(paper)
    outside_chart(paper)
    encounter_chart(paper)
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
