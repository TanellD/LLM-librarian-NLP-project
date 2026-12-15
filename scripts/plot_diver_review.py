"""Show feedback quality alongside downstream effects, using frozen results."""
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json


def draw(report,paper):
    rows = [("bm25","BM25 top 3"),("three","DIVER top 3"),("top20_0","DIVER top 20"),
            ("top20_4","Logit above 4"),("margin","Logit gap of 2"),
            ("agree","First-rank agreement"),("learned_30","Other tasks, 0.30")]
    fig,(a,b) = plt.subplots(1,2,figsize=(8,3.95),gridspec_kw={"width_ratios":[.85,1.12]})
    fig.subplots_adjust(left=.23,right=.97,bottom=.18,top=.83,wspace=.20)
    for ax in (a,b):
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.13)
        ax.axhspan(1.55,2.45,color="#edf3f6",zorder=0)
    a.set_xlim(0,report["n"])
    a.set_yticks(range(len(rows)),[name for _,name in rows])
    b.set_yticks([])
    b.axvline(0,lw=1,color=INK)
    for i,(k,_) in enumerate(rows):
        r = report["base"][k]
        a.barh(i,r["accepted"],color="#b7ccd7",height=.53)
        a.barh(i,r["listed"],color=TEAL,height=.53)
        a.text(r["accepted"]+25,i,f'{r["listed"]} / {r["accepted"]}',va="center",fontsize=9)
        lo,hi = r["ci"]
        color = TEAL if r["gain"]>0 else AMBER
        b.hlines(i,lo,hi,color=color,lw=2)
        b.scatter(r["gain"],i,color=color,s=27,zorder=3)
    a.set_title("Listed / accepted passages",fontsize=11,color=INK,pad=11)
    b.set_title("Change from DIVER alone",fontsize=11,color=INK,pad=11)
    a.set_xlabel("Historical requests",labelpad=8)
    b.set_xlabel("nDCG@10 points and 95% intervals",labelpad=8)
    render(fig,"diver_review",paper)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper",action="store_true")
    draw(json.loads((ROOT/"results/diver-review-v1/summary.json").read_bytes()),cli.parse_args().paper)
