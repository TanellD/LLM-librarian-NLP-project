"""Paired DIVER comparison. Frozen scores, no model or network required."""
import argparse
import numpy as np
from score_diver import ROOT, OUTPUT, DOMAINS, SOURCE, save, read, ndcg, contributions, paired, load, match, majority, replay

TARGET = ROOT/"results/diver-paired-v1"


def rank(pool,scores,fuse=False):
    valid = [x for x in pool if scores[x] is not None]
    order = sorted(valid,key=lambda x:-scores[x])
    if fuse:
        other = {x:.25/(61+i) for i,x in enumerate(order)}
        return sorted(pool,key=lambda x:-(1/(61+pool.index(x))+other.get(x,0.)))
    if len(order)<2 or scores[order[0]]-scores[order[1]]<.03:
        return pool
    return [order[0]]+[x for x in pool if x!=order[0]]


def metrics(raw,delta):
    base = np.mean([v.mean() for v in raw])
    gain = np.mean([v.mean() for v in delta])
    return dict(base=base,score=base+gain,gain=gain,ci=paired(delta),
                better=sum(int((v>1e-10).sum()) for v in delta),
                worse=sum(int((v< -1e-10).sum()) for v in delta),
                domains={d:dict(base=r.mean(),gain=v.mean()) for d,r,v in zip(DOMAINS,raw,delta)})


def static(group=False):
    source = read(OUTPUT/"rankings.json")
    orders = read(OUTPUT/"group-order.json") if group else {}
    raw,changes = [],{k:[] for k in ("cards","plain","fusion")}
    edits = dict.fromkeys(changes,0)
    for d in DOMAINS:
        data = read(TARGET/(d+".json"))
        assert data.keys()==source[d]["hits"].keys()
        scores = []
        for key,r in data.items():
            if group and key not in orders:
                continue
            pool = orders[key] if group else list(range(100))
            assert len(r["cards"])==len(r["plain"])==100
            assert [r["total"],[i+1 for i in r["relevant"] if i<10]]==source[d]["hits"][key]
            # Include all relevant documents outside the pool in the ideal denominator.
            gold = r["relevant"]+list(range(100,100+r["total"]-len(r["relevant"])))
            row = [ndcg(pool,gold)]
            for method in changes:
                new = rank(pool,r["plain" if method=="plain" else "cards"],method=="fusion")
                edits[method] += int(new[:10]!=pool[:10])
                row.append(ndcg(new,gold))
            scores.append(row)
        vals = np.asarray(scores)
        raw.append(vals[:,0])
        if not group:
            np.testing.assert_allclose(raw[-1].mean(),source[d]["full_mean"],atol=1e-8)
        for j,k in enumerate(changes,1):
            changes[k].append(vals[:,j]-vals[:,0])
    return {k:dict(**metrics(raw,v),changed=edits[k]) for k,v in changes.items()}


def recurring():
    source = read(OUTPUT/"rankings.json")
    orders = read(OUTPUT/"group-order.json")
    data = load(SOURCE)
    result = {}
    for kind in ("encoder","group"):
        raw,delta = [],[]
        for d,(block,hist,known) in data.items():
            choices = match(block["similarities"],hist,.03)
            events,rows = [],[]
            for r in block["queries"]:
                k = r["key"]
                pool = source[d]["rankings"][k]
                if kind=="group":
                    pool = [pool[i] for i in orders[k]]
                rows.append(dict(r,nvidia=pool))
                events.append([(majority(r),1.)])
            base,after = replay(dict(queries=rows),choices,events)
            raw.append(contributions(base,known,.5))
            delta.append(contributions(after-base,known,.5))
        result[kind] = metrics(raw,delta)
        old = read(OUTPUT/"summary.json")["recurring" if kind=="encoder" else "grouprank"]["majority"]
        for field in ("base","score","gain","ci"):
            np.testing.assert_allclose(result[kind][field],old[field],rtol=0,atol=1e-8)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = dict(original=static(),group_subset=static(True),recurring=recurring())
    for split,rows in result.items():
        for name,r in rows.items():
            print(split,name,np.round([r["base"],r["score"],r["gain"],*r["ci"]],4),
                  r["better"],r["worse"],r.get("changed"))
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        compare(result,read(TARGET/"summary.json"))
    else:
        save(TARGET/"summary.json",result)
