"""Deterministic paired analyses. Does not call a model or read credentials."""
import sys
import numpy as np
from paired12 import ROOT, SOURCE, DEST, TASKS, read, save, load, match, fuse, ndcg, paired, contributions
from pipeline import setup
from librarian.memory import promote
from experience import rounded

OUT = ROOT/"results/paraphrase-check"


def rankings():
    dev = ROOT/"results/diver-v1"
    pools = {k:p for b in read(dev/"rankings.json").values() for k,p in b["rankings"].items()}
    order = read(dev/"group-order.json")
    for folder in ("bypass-validation","group9"):
        f = ROOT/"results"/folder
        more = read(f/"candidates.json")
        assert not pools.keys() & more.keys()
        pools.update(more)
        order.update({k:r["order"] for k,r in read(f/"record.json")["records"].items()})
    assert pools.keys()==order.keys() and len(pools)==1384
    return {k:(p,fuse([p[i] for i in order[k]],p[:20])) for k,p in pools.items()}


def domain(d,arm,ranks,votes,retain=None,missing=None):
    rows,known,_,cached = setup(d,"reasoning")
    if arm=="existing":
        block,hist,known = load(SOURCE)[d]
        by = {q["key"]:q for q in rows}
        rows = [by[q["key"]] for q in block["queries"]]
        sim = block["similarities"]
        data = read(DEST/f"{d}.json")["reworded"]
    else:
        data = read(OUT/f"{d}.json")
        sim = data["similarities"]
        n = len(rows)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        assert np.array_equal(known,(hist[:,:,None]==np.arange(n)).any(axis=1))
    if retain is not None:
        sim = np.asarray(sim).copy()
        sim[:,~retain] = -2
    choices = match(sim,hist,.06)
    if retain is not None:
        choices[~retain[choices]] = -1
    ids = [r["key"] for r in rows]
    assert ids==[d+":"+s for s in data["keys"]]
    pools = data["top20"] if arm!="key_only" else read(DEST/f"{d}.json")["abbreviated"]["top20"]
    if arm=="key_only":
        selected = cached
    else:
        selected = []
        for k,p in zip(ids,pools,strict=True):
            v = votes.get(k,{}).get("value")
            assert v is None or 0<=v<=20
            selected.append(p[v-1] if v else None)
    fields = "base gated unrestricted first matched correct wrong acted helped hurt".split()
    scores = {k:np.zeros_like(known,dtype=float) for k in fields}
    # At 50% recurrence the cell weights sum to one within each task.
    counts = known.sum(1,keepdims=True)
    w = np.where(known,.5/counts,.5/(known.shape[1]-counts))/len(known)
    bounds = np.zeros((len(ids),21))
    for i,row in enumerate(rows):
        raw,fused = ranks[row["key"]]
        base = ndcg(fused,row["gold"])
        for j in np.unique(choices[:,i]):
            if missing is not None and j>=0 and votes[ids[j]]["value"] is None:
                weight = w[choices[:,i]==j,i].sum()
                for k,doc in enumerate(pools[j],1):
                    if doc in raw[:10]:
                        bounds[j,k] += weight*(ndcg(promote(fused,doc),row["gold"])-base)
            pick = selected[j] if j>=0 else None
            first = pools[j][0] if j>=0 else None
            gated = promote(fused,pick) if pick in raw[:10] else fused
            val = ndcg(gated,row["gold"])
            first_score = ndcg(promote(fused,first),row["gold"]) if first in raw[:10] else base
            vals = [base,val,ndcg(promote(fused,pick),row["gold"]),first_score,
                    100*(j>=0),100*(j==i),100*(j>=0 and j!=i),100*(gated!=fused),
                    100*(val>base),100*(val<base)]
            for name,v in zip(fields,vals,strict=True):
                scores[name][choices[:,i]==j,i]=v
    keep = slice(None) if retain is None else retain
    if missing is not None:
        missing[d] = dict(low=bounds.min(1).sum(),high=bounds.max(1).sum(),
                          can_change=int((np.abs(bounds).max(1)>0).sum()))
    return {str(round(100*r)):{k:contributions(x,known,r)[keep] for k,x in scores.items()}
            for r in ((0,.1,.25,.5,.75,1) if retain is None else (.5,))}


def sensitivity(arm,ranks,votes):
    # Keep the original history draws, but remove flagged keys from matching
    # and flagged questions from evaluation. Preserve original history weights.
    out = {}
    for label,predicate in (("numeric",lambda r:not r["numbers_lost"]),
                            ("low_overlap",lambda r:r["overlap"]<.4)):
        vectors = {}
        for d in TASKS:
            diag = read(OUT/f"{d}.json")["diagnostics"]
            keep = np.array([r is not None and predicate(r) for r in diag])
            if keep.sum()<2:
                continue
            v = domain(d,arm,ranks,votes,keep)["50"]
            vectors[d] = v["gated"]-v["base"]
        out[label] = dict(counts={k:len(v) for k,v in vectors.items()},
            gain=np.mean([v.mean() for v in vectors.values()]),ci=paired(list(vectors.values())))
    return out


def adjusted(groups):
    rng = np.random.default_rng(20261213)
    samples = np.zeros(30000)
    for g in groups:
        ids = rng.integers(0,len(g),(len(samples),len(g)))
        samples += g[ids].mean(1)/len(groups)
    return np.percentile(samples,[2.5/3,100-2.5/3]).tolist()


def report(arm,ranks):
    votes = read(OUT/f"{arm}.json") if arm!="key_only" else {}
    tasks = TASKS[:3] if arm=="existing" else TASKS
    missing = {} if arm=="lexical" else None
    data = {d:domain(d,arm,ranks,votes,missing=missing) for d in tasks}
    out = {}
    for rate in data[tasks[0]]:
        by = {d:t[rate] for d,t in data.items()}
        means = {k:np.mean([v[k].mean() for v in by.values()]) for k in by[tasks[0]]}
        delta = [v["gated"]-v["base"] for v in by.values()]
        result = dict(means=means,gain=means["gated"]-means["base"],ci=paired(delta))
        if rate=="50":
            result["adjusted_ci"] = adjusted(delta)
            result["by_task"] = {d:{k:x.mean() for k,x in v.items()} for d,v in by.items()}
            result["vs_first_ci"] = paired([v["gated"]-v["first"] for v in by.values()])
            result["vs_unrestricted_ci"] = paired([v["gated"]-v["unrestricted"] for v in by.values()])
        out[rate]=result
    if arm!="existing":
        out["sensitivity"] = sensitivity(arm,ranks,votes)
    if missing is not None:
        out["bounds"] = dict(by_task=missing,possible_gain=[
            out["50"]["gain"]+np.mean([v[k] for v in missing.values()]) for k in ("low","high")])
    return rounded(out)


if __name__=="__main__":
    ranks = rankings()
    for arm in ("existing","key_only","lexical"):
        if "--only" in sys.argv and arm!=sys.argv[sys.argv.index("--only")+1]:
            continue
        result = report(arm,ranks)
        path = OUT/f"{arm}-scores.json"
        if "--check" in sys.argv:
            assert read(path)==result
        else:
            save(path,result)
        print(arm,{k:v for k,v in result["50"].items() if k!="by_task"})
