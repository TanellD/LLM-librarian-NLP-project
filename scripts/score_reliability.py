"""Replay historical acceptance and serving-time verification without model access."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from librarian.dataset import DOMAINS, histories
from librarian.feedback import majority
from librarian.memory import match, promote
from librarian.evaluation import contributions, ndcg, paired

OUT = ROOT/"results/reliability-v1"
DIVER = ROOT/"results/diver-v1"


def read(path):
    return json.loads(path.read_bytes())


def inputs(domain, dev):
    split = "development" if dev else "evaluation"
    data = read(OUT/f"{split}-{domain}.json")
    if dev:
        block = read(ROOT/"datasets/recurring-bright/replay.json")[domain]
        rows = block["queries"]
        assert [r["key"] for r in rows] == data["keys"]
        rankings = read(DIVER/"rankings.json")[domain]["rankings"]
        orders = read(DIVER/"group-order.json")
        for row in rows:
            key = row["key"]
            row["diver"] = rankings[key]
            row["group"] = [rankings[key][i] for i in orders[key]]
            row["accepted"] = majority(row)
            row["unanimous"] = next((x for x,v in zip(row["generated"],row["votes"])
                                     if v.count("direct")==3),None)
            row["agreement"] = next((x for x,v in zip(row["generated"],row["votes"])
                                     if v.count("direct")>=2 and x in row["original"][:20]),None)
    else:
        rows = data["rows"]
    hist = histories(rows,domain)
    choices = match(block["similarities"],hist) if dev else np.array(data["choices"])
    known = (hist[:,:,None]==np.arange(len(rows))).any(axis=1)
    assert choices.shape == known.shape
    assert np.all((choices == -1) | (choices[:,:,None]==hist[:,None,:]).any(axis=2))
    return rows,choices,known,[{int(k):v for k,v in scores.items()} for scores in data["scores"]]


def decide(pool,candidate,logits,verify):
    if candidate is None or candidate == pool[0] or candidate not in pool:
        return None
    if verify and not logits[candidate] > max(0.,logits[pool[0]]):
        return None
    return candidate


def evaluate(data,name,policy):
    rows,choices,known,scores = data
    raw = np.zeros(len(rows))
    delta,changed,positive = [np.zeros_like(choices,dtype=float) for _ in range(3)]
    for i,r in enumerate(rows):
        pool = r[name]
        assert len(pool)==len(set(pool))==100
        raw[i] = ndcg(pool,r["positive"])
        for j in np.unique(choices[:,i]):
            if policy == "no_memory":
                doc = pool[1]
            elif policy == "top_four":
                doc = max(pool[1:4],key=scores[i].get)
            elif j < 0:
                continue
            elif policy in ("reselect","matched_budget"):
                candidates = [x for x in rows[j]["generated"][:3] if x in pool[1:]]
                if policy == "matched_budget":
                    candidates = pool[1:1+len(candidates)]
                doc = max(candidates,key=scores[i].get,default=None)
            else:
                doc = rows[j]["accepted" if policy=="verified" else policy]
            selected = decide(pool,doc,scores[i],policy in
                              ("no_memory","verified","reselect","top_four","matched_budget"))
            if selected is None:
                continue
            hit = choices[:,i]==j
            delta[hit,i] = ndcg(promote(pool,selected),r["positive"])-raw[i]
            changed[hit,i] = 1
            positive[hit,i] = selected in r["positive"]
    return [contributions(x,known,.5) for x in (raw,delta,changed,positive)]


def mean(groups):
    return float(np.mean([x.mean() for x in groups]))


def run(dev):
    data = [inputs(d,dev) for d in DOMAINS]
    policies = ["accepted","verified","no_memory","reselect","top_four","matched_budget"]
    if dev:
        policies.extend(["unanimous","agreement"])
    results = {}
    if dev:
        candidates = [(v.count("direct"),x in r["positive"]) for rows,*_ in data
                      for r in rows for x,v in zip(r["generated"],r["votes"])]
        results["vote_audit"] = {
            str(i):dict(count=sum(n==i for n,_ in candidates),
                        listed=sum(n==i and y for n,y in candidates)) for i in range(4)}
    for name in (["nvidia","diver","group"] if dev else ["e5","diver"]):
        out = results[name] = {}
        changes = {}
        rates = {}
        for p in policies:
            raw,delta,changed,positive = zip(*(evaluate(d,name,p) for d in data))
            changes[p] = delta
            rates[p] = [x.mean() for x in changed]
            effect,rate = mean(delta),mean(changed)
            out[p] = dict(base=mean(raw),gain=effect,score=mean(raw)+effect,ci=paired(delta),
                          changed_pct=100*rate,listed_pct=100*mean(positive)/rate if rate else None,
                          changed_questions=sum(int(np.count_nonzero(v)) for v in changed),
                          better_questions=sum(int((v>0).sum()) for v in delta),
                          worse_questions=sum(int((v<0).sum()) for v in delta),
                          domains=dict(zip(DOMAINS,[x.mean() for x in delta])))
            print(name,p,np.round([effect,*out[p]["ci"],100*rate,out[p]["listed_pct"] or 0],3))
        for p in ("accepted","no_memory"):
            diff = [a-b for a,b in zip(changes["verified"],changes[p])]
            out["verified_vs_"+p] = dict(gain=mean(diff),ci=paired(diff))
        for p in ("accepted","top_four","matched_budget"):
            diff = [a-b for a,b in zip(changes["reselect"],changes[p])]
            out["reselect_vs_"+p] = dict(gain=mean(diff),ci=paired(diff))
        # Randomly retain the same expected mass of changes within each domain.
        random = [x*(v/a if a else 0.) for x,v,a in
                  zip(changes["accepted"],rates["verified"],rates["accepted"])]
        diff = [a-b for a,b in zip(changes["verified"],random)]
        out["verified_vs_thinning"] = dict(gain=mean(diff),ci=paired(diff),random_gain=mean(random))
        # Upper bound: a perfect veto may suppress a harmful action but never
        # choose a different candidate. Apply before averaging over histories.
        upper,expanded = [],[]
        for rows,choices,known,_ in data:
            oracle = np.zeros_like(choices,dtype=float)
            best = np.zeros_like(choices,dtype=float)
            for i,r in enumerate(rows):
                pool = r[name]
                base = ndcg(pool,r["positive"])
                for j in np.unique(choices[:,i]):
                    if j>=0:
                        order = promote(pool,rows[j]["accepted"])
                        oracle[choices[:,i]==j,i] = max(0.,ndcg(order,r["positive"])-base)
                        best[choices[:,i]==j,i] = max([0.]+[
                            ndcg(promote(pool,x),r["positive"])-base for x in rows[j]["generated"][:3]])
            upper.append(contributions(oracle,known,.5))
            expanded.append(contributions(best,known,.5))
        out["perfect_veto"] = dict(gain=mean(upper),ci=paired(upper))
        out["perfect_selection"] = dict(gain=mean(expanded),ci=paired(expanded))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = dict(development=run(True),transfer=run(False))
    path = OUT/"summary.json"
    if args.check:
        def compare(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:
                    compare(x[k],y[k])
            elif x is None:
                assert y is None
            else:
                np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)
        compare(results,read(path))
    else:
        path.write_bytes((json.dumps(results,indent=2,allow_nan=False)+"\n").encode())
