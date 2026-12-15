"""Render the twelve-task simulation with pointwise paired intervals."""
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json


def draw(report,paper):
    r = report["short"]
    fig,ax = plt.subplots(figsize=(7.4,3.95))
    fig.subplots_adjust(left=.11,right=.965,bottom=.18,top=.83)
    xs = list(range(0,101,10))
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.18)
    ax.axhline(r["base"],color=INK,lw=1,ls=":")
    ax.axhline(r["fusion"],color=INK,lw=1,ls="--")
    for k,color,label in (("base",TEAL,"DIVER + feedback"),("fusion",AMBER,"Two rankings + feedback")):
        ys = [r["default"][k][str(x)] for x in xs]
        bounds = [[r[k]+v["ci"][j] for v in ys] for j in range(2)]
        ax.fill_between(xs,*bounds,color=color,alpha=.13)
        ax.plot(xs,[v["score"] for v in ys],color=color,lw=2,marker="o",ms=3,label=label)
    for k,label in (("base","DIVER"),("fusion","Two rankings")):
        ax.text(99,r[k]+.09,f"{label}   {r[k]:.2f}",ha="right",fontsize=9)
    ax.set(xlim=(0,100),xticks=xs,ylim=(30.7,37.7),ylabel="Task mean nDCG@10",
           xlabel="Simulated precision of accepted historical passages (%)")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=2,frameon=False)
    render(fig,"feedback_precision",paper)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper",action="store_true")
    draw(json.loads((ROOT/"results/diver12-v1/precision.json").read_bytes()),cli.parse_args().paper)
