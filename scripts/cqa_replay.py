"""Reproduce the CQADupStack transfer study from frozen scores only."""
from collections import defaultdict
import sys
import numpy as np
from cqa_download import DOMAINS
from score_history20 import ROOT, read, save, fuse, ndcg, contributions, paired
from score_bright12 import auto_select
from librarian.memory import promote

OUT = ROOT/"results/cqa"
RATES = (0,10,25,50,75,100)


def match_prior(data,hist):
    """Mask future IDs before finding the two best available keys."""
    keys = np.asarray(data["earlier"])
    probes = np.asarray(data["probes"])
    sim = np.asarray(data["sim"])
    n = len(keys)
    assert sim.shape==(n,n) and np.isfinite(sim).all()
    assert np.all(keys<probes)
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    best = np.full(known.shape,-1)
    nearest,exact = best.copy(),best.copy()
    for i,q in enumerate(probes):
        available = keys[hist]<q
        scores = np.where(available,sim[i,hist],-np.inf)
        order = np.argsort(-scores,axis=1,kind="stable")[:,:2]
        top = np.take_along_axis(scores,order,axis=1)
        winners = np.take_along_axis(hist,order[:,:1],axis=1)[:,0]
        ok = np.isfinite(top[:,1])
        nearest[ok,i] = winners[ok]
        accept = ok.copy()
        accept[ok] = top[ok,0]-top[ok,1]>=.06
        best[accept,i] = winners[accept]
        literal = available & np.isin(hist,data["exact"][i])
        only = (literal.sum(1)==1)&ok
        exact[only,i] = (hist*literal).sum(1)[only]
    assert np.all((best<0)|(keys[best]<probes))
    assert np.all((best!=np.arange(n))|known)
    return known,best,nearest,exact


def evaluate(d, *, include_first_without_margin=False):
    data = read(OUT/f"{d}.json")
    keys = set(data["earlier"])
    n = len(data["probes"])
    assert len(keys)==len(set(data["probes"]))==n
    rng = np.random.default_rng(20261213+DOMAINS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known,best,nearest,exact = match_prior(data,hist)
    scores = defaultdict(lambda:np.zeros_like(known,dtype=float))
    old,truth = data["old"],data["gold"]
    auto = [auto_select(p,v) for p,v in zip(old,data["logits"],strict=True)]
    first = [p[0] for p in old]
    checked = [next((x for x in p if x in g),None) for p,g in zip(old,truth,strict=True)]
    identity = np.where(known,np.arange(n),-1)
    methods = dict(selective=(best,auto),unrestricted=(best,auto),first=(best,first),
                   literal=(exact,auto),nearest=(nearest,auto),assisted=(best,checked),
                   identity_auto=(identity,auto),identity_assisted=(identity,checked))
    if include_first_without_margin:
        methods["first_free"] = (nearest, first)
    for i,raw in enumerate(data["raw"]):
        g = truth[i]
        assert len(raw)==len(set(raw))==100 and len(old[i])==len(set(old[i]))==20
        assert keys.isdisjoint(raw+old[i]+g)
        assert max(raw+g)<data["probes"][i] and max(old[i])<data["earlier"][i]
        assert min(g)<data["earlier"][i] and len(g)>0
        sims = data["cosine"][i]
        assert len(sims)==100 and len(data["logits"][i])==20
        ranked = [raw[j] for j in np.argsort(-np.asarray(sims),kind="stable")]
        fused = fuse(ranked,raw[:20])
        base = ndcg(fused,g)
        scores["base"][:,i] = base
        scores["bm25"][:,i] = ndcg(raw,g)
        scores["correct_match"][:,i] = 100*(best[:,i]==i)
        scores["false_match"][:,i] = 100*((best[:,i]>=0)&(best[:,i]!=i))
        for name,(matches,picks) in methods.items():
            col = matches[:,i]
            for j in np.unique(col):
                pick = picks[j] if j>=0 else None
                allow = pick in (raw if name=="unrestricted" else raw[:10])
                result = promote(fused,pick) if allow else fused
                value = ndcg(result,g)
                scores[name][col==j,i] = value
                if name in ("selective","nearest"):
                    prefix = "" if name=="selective" else "nearest_"
                    if prefix:
                        scores[prefix+"correct_match"][col==j,i] = 100*(j==i)
                        scores[prefix+"false_match"][col==j,i] = 100*(j>=0 and j!=i)
                    for k,v in (("acted",result!=fused),("helped",value>base),("hurt",value<base)):
                        scores[prefix+k][col==j,i] = 100*v
                    scores[prefix+"wrong_action"][col==j,i] = 100*(result!=fused and j!=i)
    stats = dict(n=n,accepted=sum(x is not None for x in auto),
        listed=sum(x in g for x,g in zip(auto,truth)),available=sum(x is not None for x in checked),
        overlap=sum(x in raw[:10] for x,raw in zip(auto,data["raw"])))
    return stats,{r:{k:contributions(a,known,r/100) for k,a in scores.items()} for r in RATES}


def run():
    data = {d:evaluate(d) for d in DOMAINS}
    counts = {k:sum(v[0][k] for v in data.values()) for k in next(iter(data.values()))[0]}
    assert counts["n"]==914
    results = {}
    for r in RATES:
        tasks = {d:v[1][r] for d,v in data.items()}
        means = {k:np.mean([v[k].mean() for v in tasks.values()]) for k in tasks[DOMAINS[0]]}
        pairs = [("selective","base"),("assisted","base")]
        if r==50:
            pairs += [(k,"base") for k in ("first","literal","nearest","unrestricted",
                      "identity_auto","identity_assisted")]
            pairs += [("selective",k) for k in ("first","unrestricted","nearest","assisted")]
        contrasts = {}
        for a,b in pairs:
            delta = [v[a]-v[b] for v in tasks.values()]
            contrasts[a+"_vs_"+b] = dict(gain=means[a]-means[b],ci=paired(delta))
            if r==50 and b=="base" and a in ("selective","nearest"):
                contrasts[a+"_vs_"+b]["omit_forum"] = {
                    d:np.mean([x.mean() for j,x in enumerate(delta) if i!=j])
                    for i,d in enumerate(tasks)}
        results[str(r)] = dict(means=means,contrasts=contrasts,
            domains={d:{k:x.mean() for k,x in v.items()} for d,v in tasks.items()})
    return dict(counts=counts,forums={d:v[0] for d,v in data.items()},rates=results)


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(float(x),8) if isinstance(x,float) else int(x)


if __name__=="__main__":
    result = rounded(run())
    if "--check" in sys.argv:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    print(result["counts"],result["rates"]["50"]["means"],result["rates"]["50"]["contrasts"])
