"""Fixed exploratory rank, agreement and repeated-passage ablations."""
from math import log2, exp, log1p
from index_memory import load,SOURCE,Index,match
from ten_keys import setup,DEST,ROOT,read,save,np,paired,contributions,ndcg,closest_merge,argparse
from score_history20 import fuse

OUT = DEST/"support.json"
TEMP = .01


def combine(lists,neighbors,sim,agreement=False,accumulate=False):
    scores = {}
    for j in neighbors:
        for doc,rank,missing in lists[j]:
            s = sim[j]-TEMP*(log2(rank)+(.5*missing if agreement else 0))
            if doc in scores:
                old = scores[doc]
                maximum = max(old,s)
                s = maximum+TEMP*log1p(exp(-abs(old-s)/TEMP)) if accumulate else maximum
            scores[doc] = s
    return scores


def promote(base,memory):
    scores = base.copy()
    for doc,s in memory.items():
        if s>scores.get(doc,-np.inf):
            scores[doc] = s
    return sorted(scores,key=scores.get,reverse=True)[:10]


def task(d,inputs,model,split):
    block,hist,known = inputs
    reword = split in ("reworded","dual")
    if reword:
        data = read(ROOT/f"results/index-memory-v1/{model}-{d}.json")
        idx = Index(data,block["queries"])
        cache = match(block["similarities"],hist,.03)
    else:
        data = read(DEST/f"{model}-{split}-{d}.json")
        idx,hist,known,cache,*_ = setup(model,d,split)
    archive = read(ROOT/f"results/diver12-v1/{d}.json")
    arm = archive["reworded" if reword else "abbreviated"]
    positions = {d+":"+k:i for i,k in enumerate(arm["keys"])}
    ids = [positions[r["key"]] for r in idx.rows]
    if reword:
        assert ids==list(range(idx.n))
    current = archive["original"]
    fresh = dict(zip(current["keys"],current["top20"],strict=True))
    others = [read(ROOT/f"results/dense-history-v1/{m}-{d}.json")["reworded" if reword else "short"]
              for m in ("e5","bge")]
    assert all(len(x)==len(positions) for x in others)
    history = [arm["top20"][j][:10] for j in ids]
    similarities = idx.s[:,:idx.n]
    if split=="dual":
        other_idx,h2,k2,*_ = setup(model,d,"development")
        assert np.array_equal(h2,hist) and np.array_equal(k2,known)
        assert [r["key"] for r in other_idx.rows]==data["keys"]
        short = archive["abbreviated"]
        positions = {d+":"+k:i for i,k in enumerate(short["keys"])}
        extra = [positions[k] for k in data["keys"]]
        history.extend(short["top20"][j][:10] for j in extra)
        for m,o in zip(("e5","bge"),others,strict=True):
            raw = read(ROOT/f"results/dense-history-v1/{m}-{d}.json")["short"]
            o.extend(raw[j] for j in extra)
        ids = list(range(2*idx.n))
        hist = np.concatenate([hist,hist+idx.n],axis=1)
        similarities = np.column_stack([similarities,other_idx.s[:,:idx.n]])
        e5 = setup("e5",d,"development")[0]
        cache = match(np.column_stack([block["similarities"],e5.s[:,:idx.n]]),hist,.03)
    active = np.tile(known,(1,2 if split=="dual" else 1))
    lists = [[(doc,r,sum(doc not in other[j] for other in others)) for r,doc in enumerate(p,1)]
             for j,p in zip(ids,history,strict=True)]
    excluded = read(DEST/f"excluded-{d}.json")
    names = ["base","cache","closest","rank_one","rank_three","agreement","support","diver","rank_sum"]
    if model=="e5":
        names.extend(["diver_cache_fusion","diver_agreement","diver_support"])
    results = {name:np.empty(known.shape) for name in names}
    changed = shared = 0
    for i,row in enumerate(idx.rows):
        gold = row["positive"]
        blocked = set(excluded[row["key"]])
        pool = fresh[row["key"].split(":",1)[1]]
        assert not any(blocked.intersection(p) for p in history+[pool])
        docs,values = data["rankings"][i][:10],data["values"][i][:10]
        base = dict(zip(docs,values,strict=True))
        results["base"][:,i] = ndcg(docs,gold)
        results["diver"][:,i] = ndcg(pool,gold)
        sim = similarities[i]
        for t,h in enumerate(hist):
            c = cache[t,i]
            results["cache"][t,i] = ndcg(history[c] if c>=0 else docs,gold)
            order = closest_merge(docs,values,history,np.where(active[t],sim,-np.inf),blocked)
            results["closest"][t,i] = ndcg(order,gold)
            top = h[np.argsort(-sim[h],kind="stable")[:3]]
            one = combine(lists,top[:1],sim)
            three = combine(lists,top,sim)
            agree = combine(lists,top,sim,True)
            total = combine(lists,top,sim,True,True)
            rank_sum = combine(lists,top,sim,False,True)
            shared += int(len(total)<30)
            rankings = {k:promote(base,v) for k,v in (("rank_one",one),("rank_three",three),
                                                       ("agreement",agree),("support",total),("rank_sum",rank_sum))}
            changed += int(rankings["support"]!=rankings["agreement"])
            for k,ranking in rankings.items():
                results[k][t,i] = ndcg(ranking,gold)
            if model=="e5":
                for k,p in (("cache_fusion",history[c] if c>=0 else []),
                            ("agreement",sorted(agree,key=agree.get,reverse=True)[:10]),
                            ("support",sorted(total,key=total.get,reverse=True)[:10])):
                    results["diver_"+k][t,i] = ndcg(fuse(pool,p) if c>=0 else pool,gold)
    return {k:np.stack([contributions(a,known,w) for w in (.5,1.,0.)]) for k,a in results.items()},[shared,changed,known.size]


def run(splits=("reworded","development","evaluation","dual")):
    output = {}
    for split in splits:
        for model in ("e5","bge"):
            samples = [task(d,b,model,split) for d,b in load(SOURCE).items()]
            groups = [a for a,_ in samples]
            label = model+"_"+split
            report = {"counts":np.sum([c for _,c in samples],axis=0).tolist()}
            for k in groups[0]:
                score,repeat,new = np.mean([g[k].mean(1) for g in groups],axis=0)
                target = "diver_support" if k.startswith("diver") and model=="e5" else "support"
                gaps = [g[target][0]-g[k][0] for g in groups]
                report[k] = dict(score=score,repeat=repeat,new=new,
                                 wins=int(sum((v>1e-9).sum() for v in gaps)),
                                 losses=int(sum((v< -1e-9).sum() for v in gaps)),
                                 gap=np.mean([v.mean() for v in gaps]),ci=paired(gaps))
            if split!="dual":
                ref = (read(DEST/"paraphrases.json")[model] if split=="reworded"
                       else read(DEST/"ten.json")[label])
                for k,v in (("closest","keys"),("cache","e5_cache" if split=="reworded" else "semantic")):
                    np.testing.assert_allclose(report[k]["score"],ref[v]["score"],rtol=0,atol=1e-9)
            output[label] = report
            print(label,report["counts"],*[round(report[k]["score"],4) for k in groups[0]],flush=True)
    return output


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        assert result==read(OUT)
    else:
        save(OUT,result)
