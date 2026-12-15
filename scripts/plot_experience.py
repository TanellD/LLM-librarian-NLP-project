"""Draw the simulation and the measured one-review control separately."""
import sys
from plot_results import ROOT, TEAL, INK, AMBER, plt, json, render


def draw(paper):
    s = json.loads((ROOT/"results/experience-v1/summary.json").read_text())
    fig,axes = plt.subplots(1,2,figsize=(9,4))
    fig.subplots_adjust(left=.085,right=.98,bottom=.29,top=.83,wspace=.3)
    steps = [0,1,2,3,4,5,10]
    for ax,arm,metric,title,ylabel in zip(axes,["reasoning","group"],["gain","bypass"],
            ["12 tasks  ·  majority injection","77 questions  ·  GroupRank-7B routing"],
            ["Change in nDCG@10","Reranker calls bypassed (%)"]):
        r = s[arm]["results"]
        method = "majority" if arm=="reasoning" else "route"
        for scenario,color,style,label in [
                ("p80",TEAL,"-","80% target precision"),
                ("p80-shared",AMBER,"--","80%, correlated decisions"),
                ("p80-half",INK,":","80%, half coverage"),
                ("p60","#88558D","-.","60% target precision")]:
            ax.plot(steps,[0]+[r[f"{scenario}/{k}/{method}"][metric] for k in steps[1:]],
                    color=color,linestyle=style,marker="o",ms=4,lw=2,label=label)
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold",pad=12)
        ax.set_xlabel("Simulated reviews per issue")
        ax.set_ylabel(ylabel)
        ax.set_xticks(steps)
        ax.grid(axis="y",alpha=.16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,fontsize=9)
    render(fig,"experience",paper)
    measured = json.loads((ROOT/"results/experience-v1/actual.json").read_text())["results"]
    fig,ax = plt.subplots(figsize=(7.5,3.5))
    fig.subplots_adjust(left=.13,right=.965,bottom=.2,top=.80)
    ax.grid(axis="y",alpha=.15)
    ax.axhline(0,lw=1,color=INK)
    for method,color,mark,label,offset in [("promote",TEAL,"o","In-pool promotion",-.1),
                                            ("majority",AMBER,"s","Majority injection",.1)]:
        rows = [measured[f"{k}/{method}"] for k in steps[1:]]
        xx = [k+offset for k in steps[1:]]
        ax.plot(xx,[r["gain"] for r in rows],marker=mark,color=color,label=label)
        ax.vlines(xx,[r["ci"][0] for r in rows],[r["ci"][1] for r in rows],color=color,alpha=.65)
    ax.set_xticks(steps[1:])
    ax.set_xlabel("Flash assessments per question")
    ax.set_ylabel("Change in nDCG@10")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    render(fig,"experience-flash",paper)


if __name__=="__main__":
    draw("--paper" in sys.argv)
