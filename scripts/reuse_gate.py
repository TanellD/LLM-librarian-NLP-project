"""Learn whether weighted rank fusion improves nDCG using development labels only."""
import argparse
from score_diver import SOURCE, ROOT
from score_history20 import OUT, TASKS, TARGET, read, save, match, contributions, ndcg, fuse, paired, np

DEST = ROOT/"results/reuse-gate-v1"
FEATURES = ["similarity","overlap_top10","overlap_top100","history_first_in_top10",
            "first_protected","changed_positions","new_in_top10"]


def features(current,history,combined,similarity):
    top = set(current[:10])
    return [similarity,len(top.intersection(history)),len(set(current).intersection(history)),
            int(history[0] in top),int(current[0]==combined[0]),
            sum(a!=b for a,b in zip(current[:10],combined[:10])),len(set(combined[:10])-top)]


def events(d,method,split,dev):
    data = read(TARGET/(d+".json"))
    full = method=="diver"
    if full:
        archive = read(OUT/(d+"-full.json"))
        pools = archive["original"]
    elif method=="bm25":
        pools = read(OUT/(d+".json"))
    else:
        pools = read(ROOT/f"results/dense-history-v1/{method}-{d}.json")["short"]
    ids = [i for i,r in enumerate(data["rows"]) if (d+":"+r["key"] in dev)==(split=="train")]
    rows = [data["rows"][i] for i in ids]
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    sim = np.asarray((archive if full else data)["similarities"])[np.ix_(ids,ids)]
    choices = match(sim,hist,.03)
    assert np.all((choices==-1)|(choices[:,:,None]==hist[:,None,:]).any(axis=2))
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    x = np.zeros((*known.shape,len(FEATURES)))
    delta = np.zeros_like(known,dtype=float)
    for i,r in enumerate(rows):
        for j in np.unique(choices[:,i]):
            if j<0:
                continue
            p = pools[ids[j]]
            ranking = fuse(r["pool"],p)
            if ranking[:10]==r["pool"][:10]:
                continue
            mask = choices[:,i]==j
            x[mask,i] = features(r["pool"],p,ranking,sim[i,j])
            delta[mask,i] = ndcg(ranking,r["gold"])-raw[i]
    return x,delta,known,raw


def fit(training):
    xs,ys = [],[]
    for x,y,_,_ in training:
        eligible = x[:,:,5]>0
        xs.append(x[eligible])
        ys.append(y[eligible])
    x,y = np.concatenate(xs),np.concatenate(ys)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale<1e-8] = 1
    z = (x-center)/scale
    # Each question appears in 100 histories. Penalty is ten question equivalents.
    beta = np.linalg.solve(z.T@z/100+10*np.eye(z.shape[1]),z.T@(y-y.mean())/100)
    return dict(center=center.tolist(),scale=scale.tolist(),beta=beta.tolist(),intercept=y.mean())


def decide(x,model):
    z = (x-model["center"])/model["scale"]
    return (x[:,:,5]>0)&(z@model["beta"]+model["intercept"]>0)


def rate_matched(selected,eligible):
    count = eligible.sum(axis=1,keepdims=True)
    return eligible*(selected.sum(axis=1,keepdims=True)/np.maximum(1,count))


def measure(record,model):
    x,delta,known,raw = record
    eligible = x[:,:,5]>0
    accept = decide(x,model)
    protected = eligible&(x[:,:,4]>0)
    policies = dict(fuse=eligible,learned=accept,random=rate_matched(accept,eligible),
                    protect_first=protected,positive_only=delta>0)
    vectors = {}
    base = contributions(raw,known,.5).mean()
    stats = dict(base=base,n=len(raw))
    for name,a in policies.items():
        v = contributions(a*delta,known,.5)
        vectors[name] = v
        stats[name] = dict(score=base+v.mean(),change_pct=100*contributions(a,known,.5).mean(),
                           recurring_gain=contributions(a*delta,known,1.).mean(),
                           new_gain=contributions(a*delta,known,0.).mean(),
                           helped=int((v>1e-10).sum()),hurt=int((v< -1e-10).sum()))
    for k in ("fuse","random","protect_first"):
        vectors["learned_minus_"+k] = vectors["learned"]-vectors[k]
    return stats,vectors


def summarize(records):
    stats,groups = zip(*records.values())
    macro = dict(n=sum(s["n"] for s in stats),base=np.mean([s["base"] for s in stats]))
    for k in groups[0]:
        parts = [g[k] for g in groups]
        entry = dict(gain=np.mean([v.mean() for v in parts]),ci=paired(parts))
        for f in stats[0].get(k,{}):
            values = [s[k][f] for s in stats]
            entry[f] = sum(values) if f in ("helped","hurt") else np.mean(values)
        macro[k] = entry
    return dict(macro=macro,tasks={k:s for k,(s,g) in records.items()})


def run():
    dev = set(read(SOURCE/"workload.json")["earlier_requests"])
    assert len(dev)==77
    results = {}
    for method in ("bge","e5","bm25","diver"):
        training = [events(d,method,"train",dev) for d in TASKS[:3]]
        assert sum(len(r[3]) for r in training)==77
        model = fit(training)
        report = summarize({d:measure(events(d,method,"test",dev),model) for d in TASKS[:3]})
        assert report["macro"]["n"]==230
        results[method] = dict(model=model,**report)
        if method=="bm25":
            results["transfer"] = summarize({d:measure(events(d,method,"test",dev),model) for d in TASKS[3:]})
    return dict(features=FEATURES,results=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    output = run()
    for name,r in output["results"].items():
        m = r["macro"]
        print(name,m["n"],round(m["base"],3))
        for k,v in m.items():
            if isinstance(v,dict):
                print(k,round(v.get("score",0),3),round(v["gain"],3),np.round(v["ci"],3),
                      round(v.get("change_pct",0),2),v.get("helped"),v.get("hurt"))
    if args.check:
        from numpy.testing import assert_allclose
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    check(a[k],b[k])
            elif isinstance(a,list) and a and isinstance(a[0],str):
                assert a==b
            else:
                assert_allclose(a,b,rtol=0,atol=1e-8)
        check(output,read(DEST/"summary.json"))
    else:
        save(DEST/"summary.json",output)
