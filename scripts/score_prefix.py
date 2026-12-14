"""Compare abbreviated-history lookup, automatic fusion and recomputation."""
import argparse
import hashlib
from score_bright12 import ROOT, CACHE, abbreviate
from score_history20 import OUT, TASKS, TARGET, read, save, ndcg, fuse, match, contributions, paired, np
from score_diver import REV

DEST = ROOT/"results/prefix-v1"


def prepare(d,source=None):
    import pyarrow.parquet as pq
    data = read(TARGET/(d+".json"))
    f = CACHE/(d+"-examples.parquet")
    assert hashlib.sha256(f.read_bytes()).hexdigest()==data["hashes"][f.name]
    qs = pq.read_table(f,columns=["id","query","excluded_ids"]).to_pylist()
    assert [q["id"] for q in qs]==[r["key"] for r in data["rows"]]
    full = [" ".join(q["query"].split()) for q in qs]
    short = [abbreviate(t) for t in full]
    assert set(full).isdisjoint(short)
    record = dict(prefix_ids=[short.index(t) for t in short],exact_hits=0)
    if source:
        from pathlib import Path
        src = Path(source)
        meta = read(src/(d+".json"))
        assert meta["revision"]==REV and meta["abbreviated"]
        assert meta["documents"]==data["hashes"][d+"-documents.parquet"]
        assert meta["examples"]==data["hashes"][f.name]
        path = src/(d+".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"]
        ids = pq.read_table(CACHE/(d+"-documents.parquet"),columns=["id"])["id"].to_pylist()
        with np.load(path,allow_pickle=False) as archive:
            assert archive["keys"].tolist()==[q["id"] for q in qs]
            assert np.isfinite(archive["scores"]).all() and (np.diff(archive["scores"],axis=1)<=0).all()
            pools = archive["order"][:,:20].tolist()
            for q,p in zip(qs,pools,strict=True):
                assert len(set(p))==len(p)==20 and min(p)>=0 and max(p)<len(ids)
                assert set(ids[x] for x in p).isdisjoint(q["excluded_ids"])
        record.update(diver=pools,meta=meta)
    save(DEST/(d+".json"),record)


def prefix_lookup(ids,hist):
    ids = np.asarray(ids)
    lookup = ids[hist][:,:,None]==ids[None,None,:]
    return np.where(lookup.sum(axis=1)==1,(lookup*hist[:,:,None]).sum(axis=1),-1)


def evaluate(d,method):
    data = read(TARGET/(d+".json"))
    record = read(DEST/(d+".json"))
    assert record["exact_hits"]==0
    pools = record["diver"] if method=="diver" else read(OUT/(d+".json"))
    rows = data["rows"]
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    base = contributions(raw,known,.5)
    stats = dict(n=n,base=base.mean(),recurring_base=contributions(raw,known,1.).mean(),
                 unique_prefixes=len(set(record["prefix_ids"])),
                 hits=sum(bool(set(p)&set(r["gold"])) for p,r in zip(pools,rows,strict=True)))
    groups = {}
    choices = dict(e5=match(data["similarities"],hist,.03),
                   prefix=prefix_lookup(record["prefix_ids"],hist),
                   recompute=np.broadcast_to(np.arange(n),known.shape))
    for name,c in choices.items():
        delta = np.zeros_like(c,dtype=float)
        for i,r in enumerate(rows):
            for j in np.unique(c[:,i]):
                if j>=0:
                    ranking = fuse(r["pool"],pools[j])
                    delta[c[:,i]==j,i] = ndcg(ranking,r["gold"])-raw[i]
        v = contributions(delta,known,.5)
        groups[name] = v
        stats[name] = dict(score=base.mean()+v.mean(),gain=v.mean(),
                           recurring_gain=contributions(delta,known,1.).mean(),
                           unfamiliar_gain=contributions(delta,known,0.).mean(),
                           correct_match_pct=100*np.mean(c[known]==np.where(known)[1]),
                           false_match_pct=100*np.mean(c[~known]>=0))
        if name=="recompute":
            del stats[name]["correct_match_pct"],stats[name]["false_match_pct"]
    groups["e5_vs_prefix"] = groups["e5"]-groups["prefix"]
    groups["e5_vs_recompute"] = groups["e5"]-groups["recompute"]
    return stats,groups


def run(method,tasks):
    records = {d:evaluate(d,method) for d in tasks}
    stats,groups = zip(*records.values())
    macro = {k:sum(s[k] for s in stats) for k in ("n","hits","unique_prefixes")}
    macro.update({k:np.mean([s[k] for s in stats]) for k in ("base","recurring_base")})
    for k in groups[0]:
        v = [g[k] for g in groups]
        row = {field:np.mean([s[k][field] for s in stats]) for field in stats[0].get(k,{})}
        row.update(gain=np.mean([x.mean() for x in v]),ci=paired(v))
        macro[k] = row
    return dict(macro=macro,tasks={d:r for d,(r,g) in records.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--source")
    cli.add_argument("--diver",action="store_true")
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    tasks = TASKS[:3] if args.pilot else TASKS
    method = "diver" if args.diver or args.source else "bm25"
    if args.prepare or args.source:
        for d in tasks:
            if args.source or not (DEST/(d+".json")).exists():
                prepare(d,args.source)
    result = run(method,tasks)
    print(result["macro"])
    path = DEST/(method+("-pilot" if args.pilot else "")+".json")
    if args.check:
        assert read(path)==result
    else:
        save(path,result)
