"""Coverage, top-one feedback and label-assisted diagnostics. No model calls."""
import argparse
import numpy as np
from score_bright12 import (ROOT, TASKS, TARGET, read, save, replay_task, paired,
                            match, ndcg, contributions)

OUT = ROOT/"results/history20-v1"


def fuse(pool,history):
    bonus = {doc:.1/(61+i) for i,doc in enumerate(history)}
    scores = {doc:1/(61+i)+bonus.get(doc,0) for i,doc in enumerate(pool)}
    return sorted(pool,key=scores.get,reverse=True)


def fusion(d,data,pools,depth):
    rows = data["rows"]
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    choices = match(data["similarities"],hist,.03)
    delta = np.zeros_like(choices,dtype=float)
    for i,r in enumerate(rows):
        for j in np.unique(choices[:,i]):
            if j>=0:
                ranking = fuse(r["pool"],pools[j][:depth])
                delta[choices[:,i]==j,i] = ndcg(ranking,r["gold"])-ndcg(r["pool"],r["gold"])
    return contributions(delta,known,.5),contributions(delta,known,1.).mean()


def evaluate(d,data,pools):
    rows = data["rows"]
    for r,p in zip(rows,pools,strict=True):
        assert len(p)==len(set(p))==20
    result = {}
    groups = {}
    for depth in (3,20):
        view = dict(data,rows=[dict(r,candidates=p[:depth]) for r,p in zip(rows,pools)])
        stats,g = replay_task(d,view,{"first":[p[0] for p in pools]},history_depth=depth)
        if depth==3:
            result.update(n=len(rows),base=stats["base"],first=stats["first"])
            groups["first"] = g["first"]
        result[f"checks{depth}"] = stats["checks"]
        groups[f"checks{depth}"] = g["checks"]
        v,recurring = fusion(d,data,pools,depth)
        groups[f"fusion{depth}"] = v
        result[f"fusion{depth}"] = dict(gain=v.mean(),recurring=recurring)
        result[f"usable{depth}"] = sum(bool(set(p[:depth]) & set(r["gold"]) & set(r["pool"][1:]))
                                       for r,p in zip(rows,pools))
    groups["extra"] = groups["checks20"]-groups["checks3"]
    return result,groups


def run(short_only=False):
    records = {}
    for d in TASKS:
        data = read(TARGET/(d+".json"))
        pools = read(OUT/(d+".json"))
        assert all(p[:3]==r["candidates"] for p,r in zip(pools,data["rows"],strict=True))
        records.setdefault("short_bm25",{})[d] = evaluate(d,data,pools)
        if short_only:
            continue
        full = read(OUT/(d+"-full.json"))
        view = dict(data,similarities=full["similarities"])
        bm = evaluate(d,view,full["bm25"])
        records.setdefault("full_bm25",{})[d] = bm
        # Same ranking reused for history and probe. A consistency control only.
        records.setdefault("full_same_pool",{})[d] = evaluate(d,view,[r["pool"][:20] for r in data["rows"]])
        if d in TASKS[:3]:
            records.setdefault("three_bm25",{})[d] = bm
            records.setdefault("three_diver_original",{})[d] = evaluate(d,view,full["original"])
    output = {}
    for key,items in records.items():
        stats,groups = zip(*items.values())
        macro = {k:sum(s[k] for s in stats) for k in ("n","usable3","usable20")}
        macro["base"] = np.mean([s["base"] for s in stats])
        for name in groups[0]:
            parts = [g[name] for g in groups]
            gain = np.mean([v.mean() for v in parts])
            row = dict(gain=gain,ci=paired(parts))
            if name!="extra":
                row.update(score=macro["base"]+gain,recurring_gain=np.mean([s[name]["recurring"] for s in stats]))
                if "listed" in stats[0][name]:
                    row["listed"] = sum(s[name]["listed"] for s in stats)
            macro[name] = row
        output[key] = dict(macro=macro,tasks={d:s for d,(s,g) in items.items()})
        print(key,macro,flush=True)
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--short-only",action="store_true")
    args = parser.parse_args()
    result = run(args.short_only)
    if args.check:
        expected = read(OUT/"summary.json")
        for k,v in result.items():
            assert expected[k]==v
    elif not args.short_only:
        save(OUT/"summary.json",result)
