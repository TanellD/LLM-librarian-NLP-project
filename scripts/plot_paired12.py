"""Plot task-level changes using the frozen offline replay."""
import numpy as np
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json


def draw(report,paper):
    names = ["Biology","Economics","Psychology","Earth science","Robotics","Stack Overflow",
             "Sustainable living","LeetCode","Pony","AoPS","TheoremQA questions","TheoremQA theorems"]
    from score_bright12 import TASKS
    y = np.arange(len(TASKS)+1)
    fig,ax = plt.subplots(figsize=(7.4,5.7))
    fig.subplots_adjust(left=.285,right=.965,bottom=.14,top=.90)
    ax.axhspan(11.5,12.5,color="#edf3f6",zorder=0)
    ax.axhline(2.5,color="#99aab5",lw=.9,ls="--")
    ax.axvline(0,color=INK,lw=1)
    series = []
    for arm in ("original","abbreviated"):
        r = report[arm]
        series.append([r["tasks"][d]["semantic"]["gain"] for d in TASKS]+[r["macro"]["semantic"]["gain"]])
    ax.hlines(y,np.minimum(*series),np.maximum(*series),color="#afbec8",lw=1.3)
    for arm,values,label,color,marker in zip(("original","abbreviated"),series,
            ("Full repeat","Shortened request"),(TEAL,AMBER),("o","D")):
        ax.scatter(values,y,c=color,marker=marker,label=label,s=36,zorder=4,edgecolor="white",linewidth=.5)
        lo,hi=report[arm]["macro"]["semantic"]["ci"]
        ax.hlines(12,lo,hi,color=color,lw=2.8,zorder=3)
    ax.set_yticks(y,names+["Task mean"])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_ylim(12.55,-.55)
    ax.grid(axis="x",alpha=.15)
    ax.set_xlabel("Change in nDCG@10 versus reasoning-query DIVER (points)",labelpad=9)
    ax.legend(loc="lower center",bbox_to_anchor=(.49,1.005),frameon=False,ncol=2)
    render(fig,"paired12",paper)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper",action="store_true")
    draw(json.loads((ROOT/"results/diver12-v1/summary.json").read_bytes()),cli.parse_args().paper)
