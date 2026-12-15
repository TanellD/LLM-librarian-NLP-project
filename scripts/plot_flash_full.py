"""Show observed Flash selection quality and paired task-level gains."""
from plot_results import ROOT, INK, TEAL, AMBER, render, plt, json
from score_bright12 import TASKS


def draw(report,paper):
    names = ["Biology","Economics","Psychology","Earth science","Robotics","Stack Overflow",
             "Sustainable living","LeetCode","Pony","AoPS","TheoremQA questions","TheoremQA theorems"]
    r = report["full"]
    fig,(a,b) = plt.subplots(1,2,figsize=(8.3,5.6),gridspec_kw={"width_ratios":[.85,1.15]})
    fig.subplots_adjust(left=.225,right=.96,bottom=.135,top=.9,wspace=.25)
    for ax in (a,b):
        ax.set_ylim(12.6,-.5)
        ax.grid(axis="x",alpha=.14)
        ax.set_axisbelow(True)
        ax.axhspan(11.55,12.55,color="#edf3f6",zorder=0)
    a.set_xlim(0,100)
    a.set_yticks(range(13),names+["Overall"])
    a.get_yticklabels()[-1].set_weight("bold")
    a.set_xticks([0,25,50,75,100])
    b.set_yticks([])
    b.axvline(0,lw=1,color=INK)
    for i,t in enumerate([r["tasks"][k] for k in TASKS]+[r]):
        pct = 100*t["listed"]/t["accepted"] if t["accepted"] else 0
        a.barh(i,pct,color=TEAL,height=.48)
        a.text(pct+2 if pct<68 else pct-2,i,f'{t["listed"]}/{t["accepted"]}',
               color=INK if pct<68 else "white",va="center",ha="left" if pct<68 else "right",fontsize=9)
        x = t["base"]
        lo,hi = x["ci"]
        color = TEAL if x["gain"]>0 else AMBER
        b.hlines(i,lo,hi,color=color,lw=1.7 if i<12 else 3)
        b.scatter(x["gain"],i,color=color,s=25 if i<12 else 42,zorder=3)
    a.set_title("Listed / accepted passages",fontsize=11,color=INK,pad=11)
    b.set_title("Flash Librarian vs. DIVER alone",fontsize=11,color=INK,pad=11)
    a.set_xlabel("Listed share (%)",labelpad=8)
    b.set_xlabel("nDCG@10 change and 95% interval",labelpad=8)
    render(fig,"flash_full",paper)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper",action="store_true")
    draw(json.loads((ROOT/"results/flash-diver-full/summary.json").read_bytes()),cli.parse_args().paper)
