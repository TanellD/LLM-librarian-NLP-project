"""Evaluate missing BRIGHT evidence, with a fixed 100-document output budget."""
import argparse
import numpy as np
from outside_agreement import shortlist
from score_sequence import (ROOT,DOMAINS,TRACKS,load_domain,read,save,choose,mean,
                            contributions,ndcg,effect)

OUT = ROOT/"results/outside-v1"
METHODS = ("inside","outside","combined","current","oracle")


def insert(pool,doc):
    if doc is None:
        return pool
    return ([doc]+[x for x in pool if x!=doc])[:len(pool)]


def candidates(pool,history,blocked,control):
    valid = [x for x in history if x not in blocked and x!=pool[0]]
    outside = [x for x in valid if x not in pool]
    fresh = control[:len(outside)]
    assert len(fresh)==len(outside) and set(fresh).isdisjoint(set(pool)|set(blocked))
    return dict(inside=[x for x in valid if x in pool],outside=outside,combined=valid,current=fresh)


def recall(pool,gold):
    return 100*len(gold.intersection(pool))/len(gold) if gold else 0.


def opportunity(rows,name,records,agreement=None):
    stats = dict(total=len(rows),complete_miss=0,missing_positives=0)
    if agreement:
        stats["complete_miss_sources"] = dict(history_only=0,current_only=0,both=0,neither=0)
    for r in rows:
        key = r["key"]
        rec = records[key]
        pool,gold = set(r[name]),set(r["positive"])
        missing = gold-pool-set(rec["excluded"])
        empty = bool(gold) and not gold.intersection(pool)
        stats["complete_miss"] += int(empty)
        stats["missing_positives"] += len(missing)
        if agreement and empty:
            history = bool(missing.intersection(rec["dense"]+rec["sparse"]))
            current = bool(missing.intersection(agreement[key]["full"]))
            label = (("both" if current else "history_only") if history else
                     ("current_only" if current else "neither"))
            stats["complete_miss_sources"][label] += 1
        lists = {"mixed6":r["mixed"]}
        for depth in (3,10,25,50,100):
            lists["each"+str(depth)] = rec["dense"][:depth]+rec["sparse"][:depth]
        for source,docs in lists.items():
            entry = stats.setdefault(source,dict(issues=0,rescues=0,positives=0))
            hits = missing.intersection(docs)
            entry["issues"] += int(bool(hits))
            entry["rescues"] += int(bool(hits) and empty)
            entry["positives"] += len(hits)
    return stats


def domain(block,name,records,agreement=None):
    rows,choices,known,mini = block
    fields = ("gain","recall_delta","inserted","relevant_insert","rescued","changed","challengers")
    methods = METHODS + (("shared","fresh_first") if agreement else ())
    values = {m:{f:np.zeros_like(choices,dtype=float) for f in fields} for m in methods}
    base,initial = [],[]
    for i,r in enumerate(rows):
        key = r["key"]
        pool = r[name]
        gold = set(r["positive"])
        rec = records[key]
        scores = {**mini[i],**{int(k):v for k,v in rec["scores"].items()}}
        if agreement:
            scores.update({int(k):v for k,v in agreement[key]["scores"].items()})
        blocked = set(rec["excluded"])
        assert len(set(pool))==len(pool)==100 and blocked.isdisjoint(pool)
        base.append(ndcg(pool,gold))
        initial.append(recall(pool,gold))
        for j in np.unique(choices[:,i]):
            if j<0:
                continue
            mask = choices[:,i]==j
            sets = candidates(pool,rows[j]["mixed"],blocked,rec["current"][name])
            if agreement:
                history = dict(records[rows[j]["key"]],excluded=rec["excluded"])
                shared,fresh = shortlist(history,pool,agreement[key]["full"])
                sets["shared"] = [shared] if shared is not None else []
                sets["fresh_first"] = [fresh] if shared is not None else []
            selected = {m:choose(pool,docs,scores,"mini") for m,docs in sets.items()}
            # Evaluation-only best outsider. A tied no-op can abstain.
            sets["oracle"] = sets["outside"]
            selected["oracle"] = max([None]+sets["outside"],key=lambda doc:ndcg(insert(pool,doc),gold))
            for m,doc in selected.items():
                out = values[m]
                out["challengers"][mask,i] = len(sets[m])
                if doc is None:
                    continue
                order = insert(pool,doc)
                added = doc not in pool
                assert len(order)==len(set(order))==100 and blocked.isdisjoint(order)
                out["gain"][mask,i] = ndcg(order,gold)-base[-1]
                out["recall_delta"][mask,i] = recall(order,gold)-initial[-1]
                out["changed"][mask,i] = 1
                out["inserted"][mask,i] = added
                out["relevant_insert"][mask,i] = added and doc in gold
                out["rescued"][mask,i] = initial[-1]==0 and doc in gold
    assert np.array_equal(values["outside"]["challengers"],values["current"]["challengers"])
    assert np.all(values["outside"]["gain"]<=values["oracle"]["gain"]+1e-10)
    out = {m:{k:contributions(arr,known,.5) for k,arr in v.items()} for m,v in values.items()}
    out["base"] = contributions(np.asarray(base),known,.5)
    out["recall"] = contributions(np.asarray(initial),known,.5)
    return out


def aggregate(groups):
    result = dict(base=mean([g["base"] for g in groups]),recall100=mean([g["recall"] for g in groups]))
    for m in METHODS + (("shared","fresh_first") if "shared" in groups[0] else ()):
        def parts(k):
            return [g[m][k] for g in groups]
        delta = parts("gain")
        inserted = mean(parts("inserted"))
        item = result[m] = effect(delta)
        item.update(score=result["base"]+item["gain"],recall100_change=effect(parts("recall_delta")),
                    inserted_pct=100*inserted,changed_pct=100*mean(parts("changed")),
                    listed_pct=100*mean(parts("relevant_insert"))/inserted if inserted else None,
                    recovered_issues=sum(int((v>0).sum()) for v in parts("rescued")),
                    relevant_issues=sum(int((v>0).sum()) for v in parts("relevant_insert")),
                    better=sum(int((v>0).sum()) for v in delta),worse=sum(int((v<0).sum()) for v in delta),
                    candidates=mean(parts("challengers")),
                    domains={d:float(x.mean()) for d,x in zip(DOMAINS,delta)})
    for a,b in (("outside","current"),("combined","inside")):
        result[a+"_vs_"+b] = effect([g[a]["gain"]-g[b]["gain"] for g in groups])
    if "shared" in result:
        result["shared_vs_fresh_first"] = effect([g["shared"]["gain"]-g["fresh_first"]["gain"] for g in groups])
    return result


def run():
    records = [read(OUT/(d+".json")) for d in DOMAINS]
    old = read(ROOT/"results/sequence-v1/summary.json")
    report = {}
    for split,names in TRACKS.items():
        report[split] = {}
        blocks = [load_domain(d,split) for d in DOMAINS]
        extra = {d:read(OUT/f"agreement-{d}.json") for d in DOMAINS} if split=="evaluation" else {}
        for name in names:
            stats = aggregate([domain(b,name,r,extra.get(d))
                               for b,r,d in zip(blocks,records,DOMAINS)])
            np.testing.assert_allclose(stats["inside"]["gain"],old[split][name]["mixed"]["gain"],atol=1e-8)
            stats["coverage"] = opportunity([row for b in blocks for row in b[0]],name,
                                           {k:v for rec in records for k,v in rec.items()},
                                           {k:v for rec in extra.values() for k,v in rec.items()})
            report[split][name] = stats
            print(split,name,*(f"{m}={stats[m]['gain']:+.3f}" for m in METHODS))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    report = run()
    if args.check:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    check(a[k],b[k])
            elif a is None:
                assert b is None
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        check(report,read(OUT/"summary.json"))
    else:
        save(OUT/"summary.json",report)
