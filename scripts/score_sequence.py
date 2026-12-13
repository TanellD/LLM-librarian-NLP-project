"""Sequential experiments on memory diversity, delayed selection, verification and routing."""
import argparse
import json
import numpy as np
from score_reliability import ROOT, DIVER, DOMAINS, inputs, read, mean, paired, ndcg, promote, contributions
from score_diver import save

OUT = ROOT/"results/sequence-v1"
TRACKS = {"development":["nvidia","diver","group"], "evaluation":["e5","diver"]}


def interleave(a,b):
    return list(dict.fromkeys(x for pair in zip(a,b) for x in pair))[:6]


def load_domain(domain,split,scored=True):
    dev = split=="development"
    rows,choices,known,mini = inputs(domain,dev)
    title = {} if dev else read(OUT/"search.json")
    if scored:
        extra = read(OUT/f"{split}-{domain}.json")
    for i,r in enumerate(rows):
        k = r["key"]
        a,b = (r["generated"],r["original"]) if dev else title[k]
        assert a[:3]==r["generated"][:3]
        r["single"] = a[:6]
        r["mixed"] = interleave(a,b)
        assert len(set(r["mixed"]))==len(set(r["single"]))==6
        if scored:
            mini[i].update({int(doc):v for doc,v in extra[k].items()})
    return rows,choices,known,mini


def coverage(blocks):
    result = {}
    rows = [r for block in blocks for r in block[0]]
    for source,n in [("single",3),("mixed",3),("single",6),("mixed",6)]:
        hits = [len(set(r[source][:n]).intersection(r["positive"])) for r in rows]
        result[source+str(n)] = dict(issues=sum(x>0 for x in hits),hits=sum(hits),total=len(rows))
    return result


def group_scores():
    records = read(DIVER/"group-records.json")["records"]
    result = {}
    for d,block in read(DIVER/"rankings.json").items():
        for k,pool in block["rankings"].items():
            values = {x:0. for x in pool}
            for indices,scores in records[k]["groups"]:
                assert scores is not None and len(indices)==len(scores)==10
                for i,v in zip(indices,scores):
                    values[pool[i]] += v
            result[k] = values
    return result


def choose(pool,candidates,mini,mode,group=None):
    if not candidates:
        return None
    if mode.startswith("selective_"):
        if mini[pool[0]]>0:
            return None
        mode = mode[len("selective_"):]
    if mode=="group":
        best = max(candidates,key=group.__getitem__)
        return best if group[best]>group[pool[0]] else None
    best = max(candidates,key=mini.__getitem__)
    if mini[best]<=max(0.,mini[pool[0]]):
        return None
    if mode=="veto" and group[best]<=group[pool[0]]:
        return None
    return best


def run_case(block,name,source,n,mode,current=False,groups=None):
    rows,choices,known,mini = block
    delta,changed,consulted,pairs = [np.zeros_like(choices,dtype=float) for _ in range(4)]
    for i,r in enumerate(rows):
        pool = r[name]
        gold = r["positive"]
        base = ndcg(pool,gold)
        for j in np.unique(choices[:,i]):
            if j<0:
                continue
            docs = [x for x in rows[j][source][:n] if x in pool[1:]]
            if not docs:
                continue
            if current:
                docs = pool[1:len(docs)+1]
            hit = choices[:,i]==j
            if mode=="oracle":
                delta[hit,i] = max([0.]+[ndcg(promote(pool,x),gold)-base for x in docs])
                continue
            if not mode.startswith("selective_") or mini[i][pool[0]]<=0:
                consulted[hit,i] = 1.
                pairs[hit,i] = len(docs)
            winner = choose(pool,docs,mini[i],mode,groups[r["key"]] if groups else None)
            if winner is not None:
                delta[hit,i] = ndcg(promote(pool,winner),gold)-base
                changed[hit,i] = 1.
    return [contributions(x,known,.5) for x in (delta,changed,consulted,pairs)]


def effect(parts):
    return dict(gain=mean(parts),ci=paired(parts))


def compare(blocks,name,stage,groups):
    results,changes,rates = {},{},{}
    def add(key,mode,source="mixed",n=6,current=False,ref=None):
        delta,changed,consulted,pairs = zip(*(run_case(b,name,source,n,mode,current,groups)
                                             for b in blocks))
        x = results[key] = effect(delta)
        changes[key] = delta
        rates[key] = [v.mean() for v in changed]
        if mode!="oracle":
            x.update(change_pct=100*mean(changed),consulted_pct=100*mean(consulted),
                     alternatives=mean(pairs),better=sum(int((v>0).sum()) for v in delta),
                     worse=sum(int((v<0).sum()) for v in delta))
        if ref:
            x["vs_"+ref] = effect([a-b for a,b in zip(delta,changes[ref])])
        if mode.startswith("selective_"):
            random = [arr*(v/a if a else 0.) for arr,v,a in zip(changes[ref],rates[key],rates[ref])]
            x["random_gain"] = mean(random)
            x["vs_random"] = effect([a-b for a,b in zip(delta,random)])
    add("ideal_single","oracle","single")
    add("ideal_mixed","oracle",ref="ideal_single")
    if stage>=2:
        add("previous","mini","single",3)
        add("single","mini","single",ref="previous")
        add("current","mini",current=True)
        add("mixed","mini",ref="single")
        results["mixed"]["vs_current"] = effect([a-b for a,b in zip(changes["mixed"],changes["current"])])
        results["mixed"]["vs_previous"] = effect([a-b for a,b in zip(changes["mixed"],changes["previous"])])
    if stage>=3 and groups:
        add("current_group","group",current=True)
        add("group","group",ref="current_group")
        add("veto","veto",ref="mixed")
        results["group"]["vs_mixed"] = effect([a-b for a,b in zip(changes["group"],changes["mixed"])])
    if stage>=4:
        add("selective_current","selective_mini",current=True,ref="current")
        add("selective_mini","selective_mini",ref="mixed")
        results["selective_mini"]["vs_current_gated"] = effect(
            [a-b for a,b in zip(changes["selective_mini"],changes["selective_current"])])
        if groups:
            add("selective_current_group","selective_group",current=True,ref="current_group")
            add("selective_group","selective_group",ref="group")
            results["selective_group"]["vs_current_gated"] = effect(
                [a-b for a,b in zip(changes["selective_group"],changes["selective_current_group"])])
    return results


def run(stage):
    report = {}
    for split,systems in TRACKS.items():
        blocks = [load_domain(d,split,stage>=2) for d in DOMAINS]
        report[split] = dict(coverage=coverage(blocks))
        print(split,report[split]["coverage"])
        for name in systems:
            groups = group_scores() if stage>=3 and name=="diver" and split=="development" else None
            stats = compare(blocks,name,stage,groups)
            report[split][name] = stats
            print(name," ".join(f"{k}={v['gain']:+.3f}" for k,v in stats.items()))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,choices=range(1,5),default=4)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run(args.stage)
    if args.check:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    check(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        check(result,read(OUT/"summary.json"))
    elif args.stage==4:
        save(OUT/"summary.json",result)
