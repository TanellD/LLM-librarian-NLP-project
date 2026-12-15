"""Matched historical inputs on 77 and 230 questions. All inference is frozen."""
from index_memory import Index,ROOT,np,read,save,match,paired,contributions,argparse
from librarian.dataset import histories,DOMAINS
from score_bright12 import TARGET, auto_select
from score_prefix import prefix_lookup
from librarian.evaluation import ndcg

DEST = ROOT/"results/matched-index-v1"


def policies(d,indices,source):
    votes = read(ROOT/"results/flash12-v1/votes.json")["votes"]
    diver = read(ROOT/f"results/diver12-v1/{d}.json")["abbreviated"]
    assert diver["keys"]==[r["key"] for r in source]
    others = [read(ROOT/f"results/dense-history-v1/{m}-{d}.json")["short"] for m in ("e5","bge")]
    others.append(read(ROOT/f"results/history20-v1/{d}.json"))
    picks = {k:[] for k in ("minilm","flash","bm25","diver","diver_checked")}
    weights = []
    for i in indices:
        r = source[i]
        vote = votes[d+":"+r["key"]]
        p = r["candidates"]
        picks["minilm"].append(auto_select(p,r["logits"]))
        picks["flash"].append(p[vote-1] if vote else None)
        picks["bm25"].append(p[0])
        ranking = diver["top20"][i]
        picks["diver"].append(ranking[0])
        weights.append((1+sum(ranking[0] in other[i] for other in others))/4)
        picks["diver_checked"].append(next((j for j in ranking[:3] if j in r["gold"]),None))
    return picks,weights


def setup(model,d,split):
    info = read(DEST/f"{model}-{split}-{d}.json")
    data = read(TARGET/(d+".json"))
    allrows = data["rows"]
    positions = {d+":"+r["key"]:i for i,r in enumerate(allrows)}
    ids = [positions[k] for k in info["keys"]]
    rows = [dict(key=k,positive=allrows[i]["gold"]) for k,i in zip(info["keys"],ids,strict=True)]
    n,m = len(rows),len(info["touched"])
    g = np.zeros((n+m,n+m))
    g[:n] = info["gram_rows"]
    g[n:,:n] = g[:n,n:].T
    np.fill_diagonal(g[n:,n:],info["doc_norms"])
    # Every update uses one document key and one or more question keys.
    # Cross-document products are never used.
    idx = Index(dict(**info,gram=g,spans=[[] for _ in rows]),rows)
    hist = histories(rows,d)
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    sim = np.asarray(data["similarities"])[np.ix_(ids,ids)]
    semantic = match(sim,hist,.03)
    prefix_ids = read(ROOT/f"results/prefix-v1/{d}.json")["prefix_ids"]
    prefix = prefix_lookup([prefix_ids[i] for i in ids],hist)
    picks,weights = policies(d,ids,allrows)
    return idx,hist,known,semantic,prefix,picks,weights


def task(model,d,split):
    idx,hist,known,semantic,prefix,picks,weights = setup(model,d,split)
    baseline = contributions(idx.base[0],known,.5).mean()
    out = dict(n=idx.n,baseline=baseline,recall=contributions(idx.base[1],known,.5).mean())
    groups = {}
    records = read(ROOT/f"results/diver12-v1/{d}.json")
    def align(arm):
        r = records[arm]
        mapping = dict(zip(r["keys"],r["top20"],strict=True))
        return [mapping[row["key"].split(":",1)[1]] for row in idx.rows]
    short = align("abbreviated")
    original = align("original")
    for label,pools,c in (("cache_e5_match",short,semantic),("cache_prefix",short,prefix),
                           ("fresh_diver",original,np.broadcast_to(np.arange(idx.n),known.shape))):
        delta = np.zeros_like(known,dtype=float)
        # Handle a false match with query-specific exclusions, even across issues.
        blocked = read(DEST/f"excluded-{d}.json")
        for i,row in enumerate(idx.rows):
            omit = set(blocked[row["key"]])
            for j in np.unique(c[:,i]):
                if j>=0:
                    rank = [doc for doc in pools[j] if doc not in omit]
                    assert len(rank)>=10
                    delta[c[:,i]==j,i] = ndcg(rank,row["positive"])-idx.base[0,i]
        v = contributions(delta,known,.5)
        groups["control",label] = v
        out[label] = float(baseline+v.mean())
    for name,selected in picks.items():
        listed = sum(p in r["positive"] for p,r in zip(selected,idx.rows))
        out[name] = dict(accepted=sum(p is not None for p in selected),listed=listed)
        methods = ["mean","matched"]
        if name=="diver":
            methods += ["multi","weighted","prefix"]
        for method in methods:
            choice = prefix if method=="prefix" else semantic
            op = "matched" if method=="prefix" else method
            changes = np.array([idx.apply(h,selected,op,c,weights if op=="weighted" else None)-idx.base
                                for h,c in zip(hist,choice)])
            v = contributions(changes[:,0],known,.5)
            rec = contributions(changes[:,1],known,.5)
            groups[name,method] = v
            groups[name,method+"_recall"] = rec
            out[name][method] = dict(score=baseline+v.mean(),gain=v.mean(),recall_gain=rec.mean(),
                  repeat=contributions(changes[:,0],known,1.).mean(),new=contributions(changes[:,0],known,0.).mean(),
                  helped=int((v>1e-9).sum()),hurt=int((v< -1e-9).sum()))
    return out,groups


def summarize(data):
    stats,groups = zip(*data.values())
    macro = dict(n=sum(r["n"] for r in stats),baseline=np.mean([r["baseline"] for r in stats]),
                 recall=np.mean([r["recall"] for r in stats]))
    for name,row in stats[0].items():
        if not isinstance(row,dict):
            continue
        macro[name] = entry = {k:sum(s[name][k] for s in stats) for k in ("accepted","listed")}
        for method,values in row.items():
            if not isinstance(values,dict):
                continue
            v = {k:(sum if k in ("helped","hurt") else np.mean)([s[name][method][k] for s in stats])
                 for k in values}
            v["ci"] = paired([g[name,method] for g in groups])
            v["recall_ci"] = paired([g[name,method+"_recall"] for g in groups])
            for ref in ("matched","prefix","mean"):
                if (name,ref) in groups[0] and ref!=method:
                    diff = [g[name,method]-g[name,ref] for g in groups]
                    v["vs_"+ref] = dict(gain=np.mean([x.mean() for x in diff]),ci=paired(diff))
            entry[method] = v
    for label in ("cache_e5_match","cache_prefix","fresh_diver"):
        diff = [g["diver","mean"]-g["control",label] for g in groups]
        macro[label] = dict(score=np.mean([s[label] for s in stats]),
                            mean_minus_control=np.mean([x.mean() for x in diff]),ci=paired(diff))
    return dict(macro=macro,tasks={d:s for d,(s,g) in data.items()})


def run():
    result = {}
    for model in ("e5","bge"):
        for split in ("development","evaluation"):
            data = {d:task(model,d,split) for d in DOMAINS}
            result[model+"_"+split] = summary = summarize(data)
            m = summary["macro"]
            print(model,split,m["baseline"],flush=True)
            for k,r in m.items():
                if isinstance(r,dict) and "accepted" in r:
                    print(k,r["accepted"],r["listed"],[(key,round(v["gain"],3),np.round(v["ci"],2).tolist())
                        for key,v in r.items() if isinstance(v,dict)],flush=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output = run()
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
        compare(output,read(DEST/"summary.json"))
    else:
        save(DEST/"summary.json",output)
