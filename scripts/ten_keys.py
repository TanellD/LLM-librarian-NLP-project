"""Equal evidence: one historical key associated with ten DIVER documents."""
from matched_index import setup, DOMAINS, DEST, ROOT, read, save, ndcg, paired, np, contributions, argparse


def merged(pool,values,history,similarity,blocked):
    # One independent key per stored request. Break score ties by the earlier rank.
    # Unchanged baseline documents below position ten cannot enter the top ten.
    best = {doc:(value,0) for doc,value in zip(pool,values,strict=True)}
    for j in np.flatnonzero(np.isfinite(similarity)):
        for rank,doc in enumerate(history[j],1):
            if doc not in blocked:
                best[doc] = max(best.get(doc,(-np.inf,0)),(similarity[j],-rank))
    return sorted(best,key=lambda doc:(-best[doc][0],-best[doc][1],doc))[:10]


def closest_merge(pool,values,history,scores,blocked):
    """Exact shortcut for a unique maximum with ten distinct eligible documents."""
    j = np.argmax(scores)
    assert np.isfinite(scores[j]) and np.count_nonzero(scores==scores[j])==1
    assert len(set(history[j])-blocked)==10
    return merged(pool,values,[history[j]],[scores[j]],blocked)


def task(d,model,split):
    idx,hist,known,semantic,prefix,_,_ = setup(model,d,split)
    data = read(DEST/f"{model}-{split}-{d}.json")
    excluded = read(DEST/f"excluded-{d}.json")
    early = read(ROOT/f"results/diver12-v1/{d}.json")["abbreviated"]
    lists = {d+":"+key:p[:10] for key,p in zip(early["keys"],early["top20"],strict=True)}
    history = [lists[r["key"]] for r in idx.rows]
    sim = idx.s[:,:idx.n]
    # Cache controls choose one full list. The index compares all history keys.
    deltas = {k:np.zeros(known.shape) for k in ("keys","nearest","semantic","prefix")}
    for i,r in enumerate(idx.rows):
        blocked = set(excluded[r["key"]])
        assert not any(blocked.intersection(p) for p in history)
        cached = np.array([ndcg(p,r["positive"])-idx.base[0,i] for p in history])
        active = np.where(known,sim[i],-np.inf)
        nearest = np.argmax(active,axis=1)
        for name,c in (("nearest",nearest),("semantic",semantic[:,i]),("prefix",prefix[:,i])):
            deltas[name][:,i] = np.where(c>=0,cached[c],0)
        for t,scores in enumerate(active):
            order = merged(data["rankings"][i][:10],data["values"][i][:10],history,scores,blocked)
            assert order == closest_merge(data["rankings"][i][:10],data["values"][i][:10],
                                          history,scores,blocked)
            deltas["keys"][t,i] = ndcg(order,r["positive"])-idx.base[0,i]
    return {k:(contributions(v,known,.5),contributions(v,known,1.).mean(),
               contributions(v,known,0.).mean()) for k,v in deltas.items()}


def run():
    report = {}
    reference = read(DEST/"summary.json")
    for model in ("e5","bge"):
        for split in ("development","evaluation"):
            label = model+"_"+split
            ref = reference[label]["macro"]
            stats = [task(d,model,split) for d in DOMAINS]
            row = dict(base=ref["baseline"])
            for k in stats[0]:
                groups = [s[k][0] for s in stats]
                gain = np.mean([v.mean() for v in groups])
                diff = [s["keys"][0]-s[k][0] for s in stats]
                row[k] = dict(score=row["base"]+gain,gain=gain,ci=paired(groups),
                              repeat=np.mean([s[k][1] for s in stats]),new=np.mean([s[k][2] for s in stats]),
                              keys_minus_control=np.mean([v.mean() for v in diff]),diff_ci=paired(diff))
            for k,control in (("semantic","cache_e5_match"),("prefix","cache_prefix")):
                np.testing.assert_allclose(row[k]["score"],ref[control]["score"],rtol=0,atol=1e-9)
            report[label] = row
            print(label,row["keys"],row["semantic"],flush=True)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    output = run()
    if args.check:
        assert read(DEST/"ten.json")==output
    else:
        save(DEST/"ten.json",output)
