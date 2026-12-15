"""Plot the frozen gate against GroupRank and the stronger fusion control."""
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json
import sys


def draw(paper):
    r = json.loads((ROOT/"results/bypass-validation/summary.json").read_text())["rates"]
    rates = [int(k) for k in r]
    fig,(left,right) = plt.subplots(1,2,figsize=(9.6,4.4),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.09,right=.97,bottom=.29,top=.82,wspace=.30)
    left.axhline(0,lw=1,color=INK)
    left.axhline(-1,lw=1,color="#979fa5",ls="--")
    for k,label,color,offset in [("gate-vs-group","GroupRank-7B",TEAL,-1.3),
                                 ("gate_fusion-vs-fusion","GroupRank + raw fusion",AMBER,1.3)]:
        data = [row["contrasts"][k] for row in r.values()]
        xx = [v+offset for v in rates]
        left.vlines(xx,[a["ci"][0] for a in data],[a["ci"][1] for a in data],color=color,lw=1.3)
        left.plot(xx,[a["gain"] for a in data],color=color,marker="o",ms=4,label=label)
    left.set_title("Quality change after bypass",loc="left",fontsize=11,fontweight="bold")
    left.set_ylabel("Paired change in nDCG@10")
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.24),frameon=False,fontsize=9,ncol=1)
    right.set_title("Reranking work avoided",loc="left",fontsize=11,fontweight="bold")
    right.bar(rates,[row["means"]["skip"] for row in r.values()],width=7,color=TEAL)
    right.set_ylabel("Calls bypassed (%)")
    right.axhline(20,ls="--",lw=1,color=INK)
    for v,row in zip(rates,r.values()):
        y = row["means"]["skip"]
        right.text(v,y+1.2,f"{y:.1f}",ha="center",fontsize=9)
    right.set_ylim(0,85)
    for ax in (left,right):
        ax.set_xticks(rates)
        ax.set_xlabel("Recurring requests (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.15)
    render(fig,"bypass-validation",paper)


if __name__=="__main__":
    draw("--paper" in sys.argv)
