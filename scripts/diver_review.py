"""Offline evaluation of archived MiniLM reviews of earlier DIVER candidates."""
import argparse
from paired12 import ROOT, DEST, TARGET, TASKS, read, save, np, match, ndcg, contributions, paired, fuse, sha
from feedback_precision import sample
from score_bright12 import auto_select
from librarian.memory import promote
from review_transfer import features, transfer

OUT = ROOT/"results/diver-review-v1"
WEIGHTS = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"


def policies(candidates,scores):
    scores = np.asarray(scores)
    assert scores.shape==(len(candidates),20) and np.isfinite(scores).all()
    assert all(len(set(p))==len(p)==20 for p in candidates)
    best = scores.argmax(axis=1)
    top = scores.max(axis=1)
    margin = top-np.partition(scores,-2,axis=1)[:,-2]
    def choose(mask):
        return [p[j] if accept else None for p,j,accept in zip(candidates,best,mask,strict=True)]
    return dict(first=[p[0] for p in candidates],
                three=[auto_select(p[:3],v[:3]) for p,v in zip(candidates,scores,strict=True)],
                **{f"top20_{t}":choose(top>t) for t in (0,2,4,6,8)},
                margin=choose((top>0)&(margin>=2)),
                agree=choose((top>0)&(best==0)))


def attribution(rows,selected,choices,known,delta):
    """Where did the historical choices land in the full-question ranking?"""
    buckets = {k:dict(n=0,listed=0) for k in ("first","2-10","11-100","missing")}
    for r,x in zip(rows,selected,strict=True):
        if x is None:
            continue
        rank = r["pool"].index(x)+1 if x in r["pool"] else 101
        key = "first" if rank==1 else "2-10" if rank<=10 else "11-100" if rank<=100 else "missing"
        buckets[key]["n"] += 1
        buckets[key]["listed"] += int(x in r["gold"])
    correct = choices==np.arange(len(rows))
    assert not np.any(correct&~known)
    listed = np.array([x in r["gold"] for x,r in zip(selected,rows)])
    parts = {}
    for name,mask in (("listed",correct&listed),("unlisted",correct&~listed),
                      ("mismatch",(choices>=0)&~correct)):
        parts[name] = contributions(delta*mask,known,.5).mean()
    np.testing.assert_allclose(sum(parts.values()),contributions(delta,known,.5).mean(),atol=1e-10)
    return dict(ranks=buckets,components=parts)


def evaluate(rows,choices,known,picks,*,split_effects=False):
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    base = contributions(raw,known,.5)
    results = {}
    for name,selected in picks.items():
        delta = np.zeros(known.shape)
        changed = np.zeros(known.shape)
        for i,r in enumerate(rows):
            for j in np.unique(choices[:,i]):
                if j<0 or selected[j] not in r["pool"][1:]:
                    continue
                order = promote(r["pool"],selected[j])
                mask = choices[:,i]==j
                changed[mask,i] = 1
                delta[mask,i] = ndcg(order,r["gold"])-raw[i]
        v = contributions(delta,known,.5)
        results[name] = dict(per_query=v,gain=v.mean(),score=base.mean()+v.mean(),
                             recurring=contributions(delta,known,1.).mean(),
                             unfamiliar=contributions(delta,known,0.).mean(),
                             changed_pct=100*contributions(changed,known,.5).mean(),
                             helped=int((v>1e-10).sum()),hurt=int((v< -1e-10).sum()))
        if name=="top20_0":
            results[name].update(attribution(rows,selected,choices,known,delta))
            if split_effects:
                results[name]["split_effects"] = (contributions(delta,known,1.),
                                                   contributions(delta,known,0.))
    return base,results


def training_data(d):
    rows = read(TARGET/f"{d}.json")["rows"]
    pools = read(DEST/f"{d}.json")["abbreviated"]["top20"]
    logits = read(OUT/f"{d}.json")["logits"]
    labels = np.array([[int(x in r["gold"]) for x in p] for r,p in zip(rows,pools,strict=True)])
    return features(pools,logits,[r["candidates"] for r in rows]),labels,pools


def task(d,extra=None):
    data = read(TARGET/f"{d}.json")
    archive_path = DEST/f"{d}.json"
    scores = read(OUT/f"{d}.json")
    assert scores["archive"]==sha(archive_path) and scores["weights"]==WEIGHTS
    archive = read(archive_path)
    rows = data["rows"]
    n = len(rows)
    for arm in ("original","abbreviated"):
        assert archive[arm]["keys"]==[r["key"] for r in rows]
    history = archive["abbreviated"]["top20"]
    picks = policies(history,scores["logits"])
    errors = [abs(v-r["logits"][r["candidates"].index(doc)])
              for p,logits,r in zip(history,scores["logits"],rows,strict=True)
              for doc,v in zip(p,logits,strict=True) if doc in r["candidates"]]
    assert max(errors,default=0)<1e-4
    if extra:
        picks.update(extra)
    picks["bm25"] = [auto_select(r["candidates"],r["logits"]) for r in rows]
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    choices = match(data["similarities"],hist,.03)
    assert np.all((choices==-1)|(choices[:,:,None]==hist[:,None,:]).any(axis=2))
    fused = [dict(r,pool=fuse(r["pool"],p)) for r,p in zip(rows,archive["original"]["top20"],strict=True)]
    stats = dict(n=n,covered=sum(bool(set(r["gold"])&set(p)) for r,p in zip(rows,history)),
                 overlap=len(errors),max_error=max(errors,default=0))
    for k,selected in picks.items():
        stats[k] = dict(accepted=sum(x is not None for x in selected),
                        listed=sum(x in r["gold"] for x,r in zip(selected,rows)),
                        in_pool=sum(x in r["pool"] for x,r in zip(selected,rows)))
    return stats,{k:evaluate(rs,choices,known,picks) for k,rs in (("base",rows),("fusion",fused))}


def summarize(records):
    counts,metrics = zip(*records.values())
    result = {k:sum(s[k] for s in counts) for k in ("n","covered","overlap")}
    result["max_error"] = max(s["max_error"] for s in counts)
    for baseline in ("base","fusion"):
        groups = [m[baseline] for m in metrics]
        keys = list(groups[0][1])
        out = dict(baseline=np.mean([base.mean() for base,_ in groups]))
        samples = sample([np.stack([vals[k]["per_query"] for k in keys]) for _,vals in groups])
        for i,k in enumerate(keys):
            row = {f:sum(s[k][f] for s in counts) for f in ("accepted","listed","in_pool")}
            row["listed_pct"] = 100*row["listed"]/row["accepted"] if row["accepted"] else None
            for f in ("score","gain","recurring","unfamiliar","changed_pct"):
                row[f] = np.mean([v[k][f] for _,v in groups])
            for f in ("helped","hurt"):
                row[f] = sum(v[k][f] for _,v in groups)
            row["ci"] = np.percentile(samples[i],[2.5,97.5]).tolist()
            if k=="top20_0":
                row["ranks"] = {b:{f:sum(v[k]["ranks"][b][f] for _,v in groups)
                                   for f in ("n","listed")} for b in groups[0][1][k]["ranks"]}
                row["components"] = {f:np.mean([v[k]["components"][f] for _,v in groups])
                                      for f in ("listed","unlisted","mismatch")}
            for control in ("bm25","three","first"):
                row["vs_"+control] = dict(gain=np.mean([v[k]["gain"]-v[control]["gain"] for _,v in groups]),
                    ci=np.percentile(samples[i]-samples[keys.index(control)],[2.5,97.5]).tolist())
            out[k] = row
        result[baseline] = out
    return result


def run():
    data = {d:training_data(d) for d in TASKS}
    records = {d:task(d,transfer(data,d)) for d in TASKS}
    report = summarize(records)
    old = read(TARGET/"summary.json")["macro"]
    for k in ("score","accepted","listed","changed_pct"):
        np.testing.assert_allclose(report["base"]["bm25"][k],old["automatic"][k],atol=1e-9,rtol=0)
    prior = read(DEST/"precision.json")["short"]
    assert report["covered"]==prior["covered"]
    for key in ("base","fusion"):
        np.testing.assert_allclose(report[key]["first"]["score"],prior["default"][key]["first"]["score"])
    report["tasks"] = {}
    for d,(counts,metrics) in records.items():
        for name,(base,values) in metrics.items():
            primary = values["top20_0"]
            primary["ci"] = paired([primary["per_query"]])
            draws = sample([primary["per_query"][None,:]],draws=50000)[0]
            tail = 2.5/len(TASKS)
            primary["bonferroni_ci"] = np.percentile(draws,[tail,100-tail]).tolist()
            counts[name] = dict(baseline=base.mean(),**{k:{f:x for f,x in v.items() if f!="per_query"}
                                                      for k,v in values.items()})
        report["tasks"][d] = counts
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    options = cli.parse_args()
    result = run()
    for k in ("base","fusion"):
        print(k,result[k]["top20_0"])
    if options.check:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
