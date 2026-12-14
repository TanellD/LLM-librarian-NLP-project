"""Replay automated votes and calculate an independent-error sensitivity analysis."""
import argparse
from collections import Counter
import hashlib
from math import comb
import random
import numpy as np
from score_bright12 import TASKS, TARGET, ROOT, read, save, ndcg, match, contributions, paired, promote, auto_select

OUT = ROOT/"results/encounters-v1"
DEPTHS = (1,2,3,5,10)


def variants(task,key,text):
    words = text.split()
    count = min(len(words)-1,max(1,len(words)//4))
    assert count>=0
    for step in range(2,11):
        seed = hashlib.sha256(f"encounters-v1|{task}|{key}|{step}".encode()).digest()
        omit = set(random.Random(seed).sample(range(len(words)),count))
        yield " ".join(w for i,w in enumerate(words) if i not in omit)


def consensus(votes):
    if not votes:
        return None
    doc,count = Counter(votes).most_common(1)[0]
    return doc if 2*count>len(votes) else None


def majority_probability(p,n):
    return sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(n//2+1,n+1))


def independent(row,n,false_accept):
    remaining = 1.
    result = {}
    for doc in row["candidates"]:
        p = .8 if doc in row["gold"] else false_accept
        result[doc] = majority_probability(remaining*p,n)
        remaining *= 1-p
    assert sum(result.values())<=1.00000001
    return result


def one(doc):
    return {} if doc is None else {doc:1.}


def unique_votes(votes,refs,depth):
    seen = set()
    out = []
    for ref,vote in zip([-1]+refs,votes[:depth]):
        if ref not in seen:
            out.append(vote)
            seen.add(ref)
    return out


def episodes(rows,data):
    assert data["keys"]==[r["key"] for r in rows]
    pools,logits = data["pools"],data["logits"]
    assert len(pools)==len(logits) and len(rows)==len(data["refs"])
    assert np.isfinite(logits).all()
    offset = 0
    for r,refs in zip(rows,data["refs"]):
        assert len(refs)==9 and all(-1<=idx<len(pools) for idx in refs)
        unique = set(refs)-{-1}
        assert unique==set(range(offset,offset+len(unique)))
        offset += len(unique)
        auto,checks = [],[]
        for idx in [-1]+refs:
            docs,values = ((r["candidates"],r["logits"]) if idx==-1 else (pools[idx],logits[idx]))
            assert len(set(docs))==len(docs)==len(values)==3
            auto.append(auto_select(docs,values))
            checks.append(next((x for x in docs if x in r["gold"]),None))
        yield auto,checks
    assert offset==len(pools)


def replay(d,sim_only=False):
    source = read(TARGET/(d+".json"))
    rows = source["rows"]
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    choices = match(source["similarities"],hist,.03)
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    pairs = []
    for i,r in enumerate(rows):
        for j in np.unique(choices[:,i]):
            if j>=0:
                pairs.append((i,j,choices[:,i]==j))
    def measure(events):
        delta,rate = np.zeros_like(choices,dtype=float),np.zeros_like(choices,dtype=float)
        for i,j,mask in pairs:
            r = rows[i]
            for doc,p in events[j].items():
                if doc in r["pool"][1:]:
                    value = ndcg(promote(r["pool"],doc),r["gold"])-raw[i]
                    delta[mask,i] += p*value
                    rate[mask,i] += p
        return dict(gain=contributions(delta,known,.5),recurring=contributions(delta,known,1.),
                    changed_pct=100*contributions(rate,known,.5).mean(),
                    accepted=sum(sum(ev.values()) for ev in events),
                    listed=sum(sum(p for x,p in ev.items() if x in r["gold"]) for r,ev in zip(rows,events)))
    baseline = dict(base=contributions(raw,known,.5).mean(),known=contributions(raw,known,1.).mean())
    if not sim_only:
        data = read(OUT/(d+".json"))
        histories = list(episodes(rows,data))
    results = {}
    for depth in DEPTHS:
        policies = {f"error{int(f*100)}":[independent(r,depth,f) for r in rows] for f in (.05,.2)}
        if not sim_only:
            policies.update(automatic=[one(consensus(a[:depth])) for a,c in histories],
                            latest=[one(a[depth-1]) for a,c in histories],
                            checks=[one(consensus(c[:depth])) for a,c in histories])
            if depth==10:
                policies["unique"] = [one(consensus(unique_votes(a,refs,depth)))
                                      for (a,_),refs in zip(histories,data["refs"])]
                baseline["retained"] = sum(a[0] is not None and consensus(a)==a[0] for a,_ in histories)
                baseline["any_listed"] = sum(any(doc in row["gold"] for doc in votes)
                                             for row,(votes,_) in zip(rows,histories))
                baseline["candidate_coverage"] = sum(any(x is not None for x in checks)
                                                      for _,checks in histories)
        results[depth] = {k:measure(v) for k,v in policies.items()}
        if not sim_only:
            baseline[f"distinct{depth}"] = sum(len(set([-1]+refs[:depth-1])) for refs in data["refs"])
    return baseline,results


def interval(groups):
    return dict(mean=np.mean([x.mean() for x in groups]),ci=paired(groups))


def run(sim_only=False):
    blocks = [replay(d,sim_only) for d in TASKS]
    base = np.mean([b["base"] for b,r in blocks])
    known = np.mean([b["known"] for b,r in blocks])
    report = dict(base=base,recurring_base=known,depths={})
    if not sim_only:
        report["audit10"] = {k:sum(b[k] for b,r in blocks)
                             for k in ("retained","any_listed","candidate_coverage")}
    original = read(TARGET/"summary.json")
    for depth in DEPTHS:
        item = report["depths"][str(depth)] = {}
        if not sim_only:
            item["distinct"] = sum(b[f"distinct{depth}"] for b,r in blocks)
        for name in blocks[0][1][depth]:
            rows = [r[depth][name] for b,r in blocks]
            gain = [x["gain"] for x in rows]
            rec = [x["recurring"] for x in rows]
            stats = item[name] = dict(delta=interval(gain),recurring_delta=interval(rec),
                    changed_pct=np.mean([x["changed_pct"] for x in rows]),
                    accepted=sum(x["accepted"] for x in rows),listed=sum(x["listed"] for x in rows))
            stats["score"] = base+stats["delta"]["mean"]
            stats["recurring_score"] = known+stats["recurring_delta"]["mean"]
            stats["unfamiliar_delta"] = 2*stats["delta"]["mean"]-stats["recurring_delta"]["mean"]
            stats["domains"] = {d:x.mean() for d,x in zip(TASKS,gain)}
            if name=="automatic":
                first = [r[1][name] for b,r in blocks]
                stats["vs_first"] = interval([v-x["gain"] for v,x in zip(gain,first)])
                stats["vs_latest"] = interval([r[depth][name]["gain"]-r[depth]["latest"]["gain"] for b,r in blocks])
                if all(x["changed_pct"]<=y["changed_pct"]+1e-10 for x,y in zip(rows,first)):
                    random = [y["gain"]*(x["changed_pct"]/y["changed_pct"] if y["changed_pct"] else 0.)
                              for x,y in zip(rows,first)]
                    stats["random_score"] = base+np.mean([v.mean() for v in random])
                    stats["vs_random"] = interval([a-b for a,b in zip(gain,random)])
                else:
                    # Symmetric sensitivity when a task's rate rose. Thin the
                    # more active policy to the smaller rate in each task.
                    diff = []
                    for x,y in zip(rows,first):
                        s,t = x["changed_pct"],y["changed_pct"]
                        diff.append(min(s,t)*(x["gain"]/s-y["gain"]/t) if min(s,t)>0 else 0*x["gain"])
                    stats["vs_rate_matched_first"] = interval(diff)
            if depth==1 and name in ("checks","automatic"):
                for d,v in stats["domains"].items():
                    np.testing.assert_allclose(v,original["tasks"][d][name]["gain"],atol=1e-9)
            print(depth,name,np.round([stats["score"],stats["recurring_score"],stats["changed_pct"],
                                      stats["accepted"],stats["listed"],*stats["delta"]["ci"]],4),flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--simulation-only",action="store_true")
    args = parser.parse_args()
    report = run(args.simulation_only)
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
        compare(report,read(OUT/"summary.json"))
    elif not args.simulation_only:
        save(OUT/"summary.json",report)
