"""Draw the frozen tests separately from the post hoc GroupRank comparison."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/"results"/path).read_text(encoding="utf8"))


def main():
    source = read("group9/summary.json")["confirmation"]
    primary = source["rates"]["50"]["tests"]["librarian_vs_fusion"]
    gated = source["simultaneous"]["current_top10"]
    rows = [("Frozen rule",primary["change"],primary["ci"]),
            ("Top-ten rule*",gated["change"],gated["ci"])]
    for arm,name in [("existing","Earlier DIVER search (77)"),
                     ("key_only","New keys, cached review"),
                     ("lexical","New BM25 search + review")]:
        v = read(f"paraphrase-check/{arm}-scores.json")["50"]
        rows.append((name,v["gain"],v["adjusted_ci"]))
    plt.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"librarian","pdf.fonttype":42})
    fig,ax = plt.subplots(figsize=(7.4,3.65))
    fig.subplots_adjust(left=.36,right=.88,top=.95,bottom=.2)
    ax.set(xlim=(-.5,1),ylim=(-.6,6.35),yticks=[],xlabel="Paired change in nDCG@10 (points)")
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color="#dee4e7")
    ax.axvline(0,color="#415368",lw=1.25)
    ax.spines[:].set_visible(False)
    for y,title in [(6,"Nine evaluation tasks  /  1,077 issues"),(3,"Paraphrases  /  1,384 issues unless marked")]:
        ax.text(-.99,y,title,weight="bold",color="#18364a",va="center",fontsize=11,
                bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    for i,((name,x,(lo,hi)),y) in enumerate(zip(rows,[5,4,2,1,0])):
        color = "#a64b1a" if i==1 else "#146e75"
        ax.text(-.54,y,name,ha="right",va="center",fontsize=10)
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt="o",color=color,lw=2,capsize=4)
        ax.text(1.04,y,f"{x:+.3f}",va="center",weight="bold",color=color)
    fig.savefig(ROOT/"submission/figures/recurring.pdf",metadata={"CreationDate":None})
    svg = ROOT/"results/figures/recurring.svg"
    fig.savefig(svg,metadata={"Date":None})
    lines = svg.read_text(encoding="utf8").splitlines()
    svg.write_bytes(("\n".join(line.rstrip() for line in lines)+"\n").encode())


if __name__=="__main__":
    main()
