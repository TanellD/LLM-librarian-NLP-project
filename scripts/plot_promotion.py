"""Draw paired gains over each current ranking."""
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json


def draw(report,paper):
    names = ["Original Flash rule","Predicted gain > 0","Match margin 0.06","Learned position"]
    fig,ax = plt.subplots(figsize=(7.6,3.7))
    fig.subplots_adjust(left=.24,right=.965,top=.80,bottom=.21)
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.16)
    ax.axvline(0,lw=1,color=INK)
    for kind,dy,label,color,marker in (("base",-.14,"Reasoning query",TEAL,"o"),
                                        ("fusion",.14,"Two rankings fused",AMBER,"D")):
        for i,k in enumerate(("flash","positive","strict","adaptive")):
            r = report["full"][kind][k]
            ax.hlines(i+dy,*r["ci"],lw=1.8,color=color)
            ax.scatter(r["gain"],i+dy,color=color,marker=marker,s=34,
                       label=label if not i else None,zorder=3)
    ax.set_yticks(range(4),names)
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel("Change in nDCG@10 versus the same ranking without memory",labelpad=8)
    ax.legend(loc="lower center",bbox_to_anchor=(.45,1.015),ncol=2,frameon=False)
    render(fig,"promotion",paper)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper",action="store_true")
    draw(json.loads((ROOT/"results/promotion-v1/summary.json").read_bytes()),cli.parse_args().paper)
