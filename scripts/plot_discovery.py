"""Visualize evidence coverage across sources, separated by task concentration."""
from plot_results import ROOT, TEAL, AMBER, plt, json, render
import sys


def draw():
    r = json.loads((ROOT/"results/discovery-v1/summary.json").read_text())["full"]
    methods = ["deep15","union5","dense","static15","varied5"]
    labels = ["DIVER + one BM25 search","DIVER + five BM25 searches","Earlier DIVER top 20",
              "One BM25 search (15)","Five BM25 searches (5 × 3)"]
    fig,axes = plt.subplots(1,2,figsize=(9.5,3.55),gridspec_kw={"width_ratios":[1.65,1]})
    fig.subplots_adjust(left=.28,right=.98,bottom=.22,top=.82,wspace=.18)
    for ax,field,title in zip(axes,["issues","rescuable"],["Any missing positive","No current positive"]):
        totals = [r["coverage"][m][field] for m in methods]
        if field=="issues":
            pony = [r["tasks"]["pony"][m] for m in methods]
            other = [n-p for n,p in zip(totals,pony)]
            ax.barh(labels,other,color=TEAL,height=.58,label="Other 11 tasks")
            ax.barh(labels,pony,left=other,color=AMBER,height=.58,label="Pony")
        else:
            ax.barh(labels,totals,color="#425975",height=.58)
            ax.tick_params(labelleft=False)
        for i,n in enumerate(totals):
            ax.text(n+max(totals)*.025,i,str(n),va="center")
        ax.set_xlim(0,max(totals)*1.16)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_title(title,fontsize=11,fontweight="bold",loc="left")
    axes[0].legend(ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(-.02,-.02))
    render(fig,"discovery","--paper" in sys.argv)


if __name__=="__main__":
    draw()
