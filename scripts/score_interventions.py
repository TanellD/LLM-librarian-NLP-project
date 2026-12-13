"""Evaluate candidate augmentation and E5 query and document changes."""
import argparse
import numpy as np
from score_sequence import ROOT, DOMAINS, TRACKS, load_domain, read, save, contributions, ndcg, effect, mean
from score_outside import OUT as OUTSIDE, candidates, recall
from librarian.dataset import histories

OUT = ROOT/"results/interventions-v1"


def rerank(pool,extra,scores):
    head = pool[:7]+extra
    assert len(set(pool+extra))==len(pool)+len(extra)
    return (sorted(head,key=lambda x:-scores[x])+pool[7:])[:100]


def metrics(order,gold):
    return np.array([ndcg(order,gold),recall(order,gold)])


def summarize(groups,reference,control):
    result = {}
    for method in groups[0]:
        def diff(other,metric):
            return effect([g[method][metric]-g[other][metric] for g in groups])
        result[method] = dict(ndcg=mean([g[method][0] for g in groups]),
                              recall=mean([g[method][1] for g in groups]),
                              change=diff(reference,0),recall_change=diff(reference,1),
                              vs_control=diff(control,0),recall_vs_control=diff(control,1))
    return result


def reduce(values,known):
    return {k:[contributions(v[:,:,i],known,.5) for i in range(2)] for k,v in values.items()}


def augment(d,split,name):
    rows,choices,known,mini = load_domain(d,split)
    records = read(OUTSIDE/(d+".json"))
    values = {k:np.empty(choices.shape+(2,)) for k in ("raw","seven","fresh","history")}
    for i,r in enumerate(rows):
        pool = r[name]
        rec = records[r["key"]]
        scores = {**mini[i],**{int(x):s for x,s in rec["scores"].items()}}
        gold = set(r["positive"])
        values["raw"][:,i] = metrics(pool,gold)
        values["seven"][:,i] = metrics(rerank(pool,[],scores),gold)
        for j in np.unique(choices[:,i]):
            docs = rows[j]["mixed"] if j>=0 else []
            options = candidates(pool,docs,rec["excluded"],rec["current"][name])
            for method,key in (("fresh","current"),("history","outside")):
                order = rerank(pool,options[key],scores)
                values[method][choices[:,i]==j,i] = metrics(order,gold)
    return reduce(values,known)


def replace_order(base,updates):
    order,similarities = base
    scores = dict(zip(order,similarities))
    scores.update(updates)
    return sorted(scores,key=lambda doc:(-scores[doc],doc))[:100]


def embedding(d,track,stage):
    rows,full_choices,known,_ = load_domain(d,"evaluation")
    hist = histories(rows,d)
    blocked = read(OUTSIDE/(d+".json"))
    data = read(OUT/f"stage2-{d}.json")[track]
    choices = np.asarray(data["choices"])
    assert np.all((choices==-1)|(choices[:,:,None]==hist[:,None,:]).any(axis=2))
    if track=="full":
        assert np.array_equal(choices,full_choices)
    accepted = [i for i,r in enumerate(rows) if r["accepted"] is not None]
    assert len({rows[j]["accepted"] for j in accepted})==len(accepted)
    if stage==3:
        revised = read(OUT/f"stage3-{d}.json")[track]
    methods = ["base","leader","memory"] if stage==2 else ["base","excerpt","title"]
    # Post-hoc diagnostic: what if only the listed (or only the unlisted)
    # historical associations could influence retrieval?
    category = {j:("listed" if rows[j]["accepted"] in rows[j]["positive"] else "unlisted")
                for j in accepted}
    values = {k:np.empty(choices.shape+(2,)) for k in methods+["listed","unlisted"]}
    for i,r in enumerate(rows):
        base = data["base"][i]
        pool = base[0][:100]
        gold = set(r["positive"])
        excluded = set(blocked[r["key"]]["excluded"])
        if track=="full":
            assert pool==r["e5"]
        assert len(set(base[0]))==len(base[0])>=100+len(accepted)
        assert excluded.isdisjoint(base[0])
        for v in values.values():
            v[:,i] = metrics(pool,gold)
        if stage==2:
            for j in np.unique(choices[:,i]):
                if j not in accepted or rows[j]["accepted"] in excluded:
                    continue
                for kind in methods[1:]:
                    order = data["expanded"][f"{i}/{j}/{kind}"]
                    assert len(set(order))==len(order)==100 and excluded.isdisjoint(order)
                    values[kind][choices[:,i]==j,i] = metrics(order,gold)
                    if kind=="memory":
                        values[category[j]][choices[:,i]==j,i] = values[kind][choices[:,i]==j,i]
        else:
            for t,indices in enumerate(hist):
                active = set(indices)
                for kind in methods[1:]:
                    changes = {rows[j]["accepted"]:revised[kind][i][p] for p,j in enumerate(accepted)
                               if j in active and rows[j]["accepted"] not in excluded}
                    order = replace_order(base,changes)
                    values[kind][t,i] = metrics(order,gold)
                    if kind=="title":
                        for label in ("listed","unlisted"):
                            subset = {rows[j]["accepted"]:changes[rows[j]["accepted"]]
                                      for j in accepted if category[j]==label and rows[j]["accepted"] in changes}
                            values[label][t,i] = metrics(replace_order(base,subset),gold)
    return reduce(values,known)


def run(stage):
    result = {}
    for split,names in TRACKS.items():
        result[split] = {}
        for name in names:
            x = summarize([augment(d,split,name) for d in DOMAINS],"seven","fresh")
            result[split][name] = x
            print(split,name,*(round(r["ndcg"],3) for r in x.values()),x["history"]["vs_control"])
    for step in range(2,stage+1):
        label = "query" if step==2 else "document"
        result[label] = {}
        for track in ("full","body"):
            x = summarize([embedding(d,track,step) for d in DOMAINS],"base",
                          "leader" if step==2 else "excerpt")
            result[label][track] = x
            for method,r in x.items():
                print(label,track,method,round(r["ndcg"],3),r["change"],round(r["recall"],3))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,choices=[1,2,3],default=3)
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
                np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
        check(result,read(OUT/"summary.json"))
    elif args.stage==3:
        save(OUT/"summary.json",result)
