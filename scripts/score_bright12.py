"""Paired DIVER replay over the twelve BRIGHT short-document tasks."""
import argparse
import numpy as np
from score_diver import ROOT, read, save, ndcg, match, contributions, paired
from librarian.memory import promote

TASKS = ("biology","economics","psychology","earth_science","robotics","stackoverflow",
         "sustainable_living","leetcode","pony","aops","theoremqa_questions","theoremqa_theorems")
TARGET = ROOT/"results/bright12-v1"
CACHE = ROOT/"runs/bright12"


def abbreviate(text):
    words = text.split()
    return " ".join(words[:min(24,(len(words)+1)//2)])


def auto_select(candidates,logits):
    best = int(np.argmax(logits))
    return candidates[best] if logits[best]>0 else None


def replay_task(d,data,extra_policies=None,*,history_depth=None):
    rows = data["rows"]
    n = len(rows)
    assert len({r["key"] for r in rows})==n
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    sim = np.asarray(data["similarities"])
    assert sim.shape==(n,n)
    choices = match(sim,hist,.03)
    assert np.all((choices==-1)|(choices[:,:,None]==hist[:,None,:]).any(axis=2))
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    base = contributions(raw,known,.5)
    out = dict(n=n,ordinary=raw.mean(),base=base.mean(),label_differences=data["label_differences"],
               match_recurring=float(((choices==np.arange(n))&known).sum()/known.sum()))
    for r in rows:
        assert len(set(r["pool"]))==len(r["pool"])==100
        assert len(set(r["candidates"]))==len(r["candidates"])==(history_depth or 3)
        if history_depth is None:
            assert len(r["logits"])==3 and np.isfinite(r["logits"]).all()
        assert all(0<=doc<data["documents"] for doc in r["pool"]+r["candidates"])
    policies = dict(checks=[next((x for x in r["candidates"] if x in r["gold"]),None) for r in rows])
    if history_depth is None:
        policies["automatic"] = [auto_select(r["candidates"],r["logits"]) for r in rows]
    for name,selected in (extra_policies or {}).items():
        if name in policies or len(selected)!=n or any(
                x is not None and x not in r["candidates"] for x,r in zip(selected,rows)):
            raise ValueError("Invalid historical policy")
        policies[name] = selected
    groups = {}
    for policy,selected in policies.items():
        delta = np.zeros_like(choices,dtype=float)
        changed = np.zeros_like(choices,dtype=float)
        for i,r in enumerate(rows):
            for j in np.unique(choices[:,i]):
                if j<0:
                    continue
                doc = selected[j]
                if doc not in r["pool"][1:]:
                    continue
                order = promote(r["pool"],doc)
                mask = choices[:,i]==j
                changed[mask,i] = 1.
                delta[mask,i] = ndcg(order,r["gold"])-raw[i]
        v = contributions(delta,known,.5)
        groups[policy] = v
        out[policy] = dict(score=base.mean()+v.mean(),gain=v.mean(),ci=paired([v]),
            recurring=contributions(delta,known,1.).mean(),unfamiliar=contributions(delta,known,0.).mean(),
            changed_pct=100*contributions(changed,known,.5).mean(),better=int((v>0).sum()),
            worse=int((v<0).sum()),accepted=sum(x is not None for x in selected),
            listed=sum(x in r["gold"] for r,x in zip(rows,selected)))
    return out,groups


def run():
    tasks = {}
    groups = {"automatic":[],"checks":[]}
    for d in TASKS:
        result,v = replay_task(d,read(TARGET/(d+".json")))
        tasks[d] = result
        for k in groups:
            groups[k].append(v[k])
        print(d,result["n"],"%.3f %.3f %+.3f"%(result["base"],result["automatic"]["score"],result["automatic"]["gain"]))
    assert sum(t["n"] for t in tasks.values())==1384
    summary = dict(n=1384,base=np.mean([t["base"] for t in tasks.values()]),
                   ordinary=np.mean([t["ordinary"] for t in tasks.values()]))
    for name,parts in groups.items():
        stats = {k:np.mean([t[name][k] for t in tasks.values()])
                 for k in ("score","gain","recurring","unfamiliar","changed_pct")}
        stats.update({k:sum(t[name][k] for t in tasks.values())
                      for k in ("better","worse","accepted","listed")})
        stats["ci"] = paired(parts)
        summary[name] = stats
    print(summary)
    return dict(macro=summary,tasks=tasks)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = run()
    if args.check:
        def verify(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    verify(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
        verify(results,read(TARGET/"summary.json"))
    else:
        save(TARGET/"summary.json",results)
