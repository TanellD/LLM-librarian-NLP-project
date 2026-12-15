"""Verify independent DIVER retrieval and replay the three historical inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from score_bright12 import ROOT, CACHE, TARGET, TASKS, abbreviate, read, save, ndcg, match, contributions, paired, np
from score_diver import REV, SOURCE, load
from score_history20 import OUT, fuse
from score_prefix import DEST as PREFIX, prefix_lookup

DEST = ROOT/"results/diver12-v1"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def validate(directory,d,arm):
    import pyarrow.parquet as pq
    record = read(TARGET/(d+".json"))
    workload = read(SOURCE/"workload.json")
    meta = read(directory/arm/(d+".json"))
    file = directory/arm/(d+".npz")
    assert meta["model"]=="AQ-MedAI/Diver-Retriever-4B-1020" and meta["revision"]==REV
    assert meta["dataset"]==workload["revision"] and meta["arm"]==arm
    assert sha(file)==meta["sha256"]
    for kind in ("examples","documents"):
        path = CACHE/f"{d}-{kind}.parquet"
        assert sha(path)==meta[kind]==record["hashes"][path.name]
    qs = pq.read_table(CACHE/f"{d}-examples.parquet",columns=["id","query","excluded_ids"]).to_pylist()
    assert len({" ".join(q["query"].split()) for q in qs})==len(qs)
    assert [q["id"] for q in qs]==[r["key"] for r in record["rows"]]
    docs = pq.read_table(CACHE/f"{d}-documents.parquet",columns=["id"])["id"].to_pylist()
    assert len(docs)==record["documents"]==meta["rows"]
    if arm=="reworded":
        prior = workload["earlier_requests"]
        qs = [q for q in qs if d+":"+q["id"] in prior]
        texts = [prior[d+":"+q["id"]] for q in qs]
    else:
        texts = [abbreviate(q["query"]) if arm=="abbreviated" else q["query"] for q in qs]
    assert meta["query_sha"]==hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    assert len(qs)==meta["queries"]
    with np.load(file,allow_pickle=False) as z:
        assert z["keys"].tolist()==[q["id"] for q in qs]
        ranks,scores = z["order"],z["scores"]
        assert ranks.shape==scores.shape==(len(qs),100) and ranks.dtype.kind in "iu"
        assert np.isfinite(scores).all() and np.max(np.abs(scores))<=1.0001
        assert (np.diff(scores,axis=1)<=0).all()
        assert ranks.min()>=0 and ranks.max()<len(docs)
        for p,q in zip(ranks.tolist(),qs,strict=True):
            assert len(set(p))==100 and set(q["excluded_ids"]).isdisjoint(docs[i] for i in p)
        return dict(meta=meta,keys=z["keys"].tolist(),top20=ranks[:,:20].tolist())


def replay(d,arm,archive,work,group=False):
    data = read(TARGET/(d+".json"))
    full = read(OUT/(d+"-full.json"))
    source = data["rows"]
    ids = {r["key"]:i for i,r in enumerate(source)}
    if arm=="reworded":
        block,hist,known = work[d]
        rows = [source[ids[r["key"].split(":",1)[1]]] for r in block["queries"]]
        if group:
            rankings = read(ROOT/"results/diver-v1/rankings.json")[d]["rankings"]
            orders = read(ROOT/"results/diver-v1/group-order.json")
            for r in rows:
                key = d+":"+r["key"]
                assert sorted(orders[key])==list(range(100))
                r["pool"] = [rankings[key][i] for i in orders[key]]
        similarity = block["similarities"]
        literal = np.array(block["controls"]["exact"])
    else:
        rows = source
        n = len(rows)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
        similarity = (full if arm=="original" else data)["similarities"]
        literal = np.where(known,np.arange(n),-1) if arm=="original" else np.full(known.shape,-1)
    keys = [r["key"] for r in rows]
    def aligned(name):
        record = archive[name]
        mapping = dict(zip(record["keys"],record["top20"],strict=True))
        assert len(mapping)==len(record["keys"])
        if name==arm:
            assert set(mapping)==set(keys)
        pools = [mapping[k] for k in keys]
        assert all(len(p)==len(set(p))==20 and min(p)>=0 and max(p)<data["documents"] for p in pools)
        return pools
    history,original = aligned(arm),aligned("original")
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    base = contributions(raw,known,.5).mean()
    stats = dict(n=len(rows),base=base,recurring_base=contributions(raw,known,1.).mean(),
                 hits=sum(bool(set(p)&set(r["gold"])) for p,r in zip(history,rows)))
    vectors = {}
    def add(name,delta):
        v = contributions(delta,known,.5)
        vectors[name] = v
        stats[name] = dict(score=base+v.mean(),gain=v.mean(),
                           recurring=contributions(raw+delta,known,1.).mean(),
                           unfamiliar=contributions(raw+delta,known,0.).mean(),
                           helped=int((v>1e-10).sum()),hurt=int((v< -1e-10).sum()))
    choices = dict(semantic=match(similarity,hist,.03),literal=literal)
    if arm=="abbreviated":
        prefix = read(PREFIX/(d+".json"))
        assert prefix["exact_hits"]==0
        choices["prefix"] = prefix_lookup(prefix["prefix_ids"],hist)
    for name,c in choices.items():
        assert np.all((c==-1)|(c[:,:,None]==hist[:,None,:]).any(axis=2))
        delta = np.zeros_like(known,dtype=float)
        for i,r in enumerate(rows):
            for j in np.unique(c[:,i]):
                if j>=0:
                    rank = fuse(r["pool"],history[j])
                    delta[c[:,i]==j,i] = ndcg(rank,r["gold"])-raw[i]
        add(name,delta)
    for name,pools in [("original_only",original),("always_combine",original),("always_prefix",history)]:
        if name=="always_prefix" and arm!="abbreviated":
            continue
        values = [ndcg(p if name=="original_only" else fuse(r["pool"],p),r["gold"])
                  for p,r in zip(pools,rows,strict=True)]
        add(name,np.array(values)-raw)
    if group:
        values = [ndcg(fuse(r["pool"],rankings[d+":"+r["key"]][:20]),r["gold"]) for r in rows]
        add("reuse_prerank",np.array(values)-raw)
    for name in list(vectors):
        if name!="semantic":
            vectors["vs_"+name] = vectors["semantic"]-vectors[name]
    return stats,vectors


def summarize(records):
    stats,groups = zip(*records.values())
    macro = {k:sum(s[k] for s in stats) for k in ("n","hits")}
    for k in ("base","recurring_base"):
        macro[k] = np.mean([s[k] for s in stats])
    for k in groups[0]:
        parts = [g[k] for g in groups]
        entry = dict(gain=np.mean([v.mean() for v in parts]),ci=paired(parts))
        for f in stats[0].get(k,{}):
            vals = [s[k][f] for s in stats]
            entry[f] = sum(vals) if f in ("helped","hurt") else np.mean(vals)
        macro[k] = entry
    return dict(macro=macro,tasks={d:s for d,(s,_) in records.items()})


def run(tasks=TASKS):
    work = load(SOURCE)
    result = {}
    group = {d:replay(d,"reworded",read(DEST/(d+".json")),work,True) for d in tasks if d in work}
    result["group_reworded"] = summarize(group)
    result["group_reworded"]["macro"]["semantic"]["sensitivity_ci"] = paired(
        [g["semantic"] for _,g in group.values()],draws=200000)
    by_arm = {}
    for arm in ("original","abbreviated","reworded"):
        records = {d:replay(d,arm,read(DEST/(d+".json")),work) for d in tasks if arm!="reworded" or d in work}
        result[arm] = summarize(records)
        by_arm[arm] = records
        if arm!="reworded" and tasks==TASKS:
            result[arm+"_nine"] = summarize({d:records[d] for d in TASKS[3:]})
            result[arm+"_three"] = summarize({d:records[d] for d in TASKS[:3]})
    for name,ds in [("original",tasks),("original_nine",tasks[3:]),("original_three",tasks[:3])]:
        if name in result:
            parts = [by_arm["original"][d][1]["semantic"]-by_arm["abbreviated"][d][1]["semantic"]
                     for d in ds]
            result[name]["macro"]["vs_abbreviated"] = dict(
                gain=np.mean([x.mean() for x in parts]),ci=paired(parts))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source",type=Path)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    tasks = TASKS[:3] if args.pilot else TASKS
    if args.source:
        for d in tasks:
            arms = ["original","abbreviated"]+(["reworded"] if d in TASKS[:3] else [])
            save(DEST/(d+".json"),{a:validate(args.source,d,a) for a in arms})
    result = run(tasks)
    for k,r in result.items():
        m = r["macro"]
        print(k,m["n"],m["base"],m["semantic"])
    if args.check:
        assert read(DEST/"summary.json")==result
    elif not args.pilot:
        save(DEST/"summary.json",result)
