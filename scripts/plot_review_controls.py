"""Observed vote depth and the cost of bypass on their respective samples."""
import sys
from plot_results import ROOT, TEAL, AMBER, INK, plt, json, render


def draw(paper):
    s = json.loads((ROOT/"results/review-controls-v1/summary.json").read_text())
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4.2),gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(left=.08,right=.965,bottom=.32,top=.85,wspace=.36)
    for ax in (a,b):
        ax.grid(axis="y",alpha=.14)
        ax.axhline(0,color=INK,lw=1)
    a.set_title("Flash voting · 120 questions",loc="left",fontsize=11,fontweight="bold")
    for policy,method,label,color,line in [
        ("original","promote","Original first",TEAL,"-"),
        ("original","confirm","Confirm first choice",INK,"--"),
        ("shuffled","promote","Shuffled only",AMBER,":")]:
        steps = [1,2,3,4,5]+([10] if policy=="original" else [])
        a.plot(steps,[s["retrieval"][f"{policy}/{k}/{method}"]["gain"] for k in steps],
               marker="o",ms=4,color=color,label=label,linestyle=line)
    a.set_xticks([1,2,3,4,5,10])
    a.set_xlabel("Reviews per question")
    a.set_ylabel("Change in nDCG@10")
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.25),frameon=False,ncol=2,fontsize=8.5)
    b.set_title("GroupRank-7B · 77 questions",loc="left",fontsize=11,fontweight="bold")
    for i,k in enumerate(("1","3","10","100","any")):
        r = s["bypass"][k]
        b.vlines(i,*r["gain_ci"],color=TEAL,lw=2)
        b.scatter(i,r["gain"],color=TEAL,zorder=3)
        b.text(i,r["gain_ci"][1]+.2,f'{r["skip"]:.1f}%',ha="center",fontsize=9)
    b.set_ylim(-2,4.7)
    b.set_xlim(-.5,4.5)
    b.set_xticks(range(5),["1","3","10","100","Any"])
    b.set_xlabel("Maximum raw rank for bypass")
    b.set_ylabel("Change in nDCG@10")
    b.text(.5,-.34,"Percentages show calls bypassed",transform=b.transAxes,ha="center",fontsize=9)
    render(fig,"review-controls",paper)


if __name__=="__main__":
    draw("--paper" in sys.argv)
