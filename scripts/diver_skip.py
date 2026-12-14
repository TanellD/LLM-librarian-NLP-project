"""Simulate avoiding reasoning-query expansion on exact repeats with an original-query cache."""
import argparse
import hashlib
from score_history20 import OUT, TASKS, TARGET, read, save, ndcg, fuse, contributions, paired, np
from score_diver import ROOT, SOURCE, CACHED, REV

DEST = ROOT/"results/diver-skip-v1"


def export():
    for d in TASKS[:3]:
        meta = read(CACHED/(d+".json"))
        path = CACHED/(d+".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"]
        assert meta["revision"]==REV
        with np.load(path,allow_pickle=False) as source:
            assert source["keys"].tolist()==[r["key"] for r in read(TARGET/(d+".json"))["rows"]]
            assert source["order"][:,:20].tolist()==read(OUT/(d+"-full.json"))["original"]
            gaps = source["scores"][:,0]-source["scores"][:,1]
            assert np.isfinite(gaps).all() and (gaps>=0).all()
            save(DEST/(d+".json"),gaps.tolist())


def policy(gaps,dev):
    threshold = np.median(gaps[dev])
    return threshold,gaps[~dev]>=threshold


def run():
    history = read(SOURCE/"workload.json")["earlier_requests"]
    tasks,groups = {},{}
    for d in TASKS[:3]:
        rows = read(TARGET/(d+".json"))["rows"]
        pools = read(OUT/(d+"-full.json"))["original"]
        gaps = np.asarray(read(DEST/(d+".json")))
        dev = np.array([d+":"+r["key"] in history for r in rows])
        threshold,confident = policy(gaps,dev)
        raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])[~dev]
        cached = np.array([ndcg(p,r["gold"]) for r,p in zip(rows,pools,strict=True)])[~dev]
        combined = np.array([ndcg(fuse(r["pool"],p),r["gold"]) for r,p in zip(rows,pools)])[~dev]
        n = len(raw)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
        skip = known & confident
        retained = np.where(known,combined,raw)
        chance = skip.sum(axis=1,keepdims=True)/known.sum(axis=1,keepdims=True)
        runs = dict(baseline=raw,always_original=cached,always_combine=combined,
                    fuse_on_repeat=retained,skip_all=np.where(known,cached,raw),
                    selective=np.where(skip,cached,retained),
                    random=retained+known*chance*(cached-combined))
        stats = dict(n=n,threshold=float(threshold),eligible=int(confident.sum()),
                     skip_pct=100*contributions(skip,known,.5).mean())
        for name,scores in runs.items():
            stats[name] = contributions(scores,known,.5).mean()
            groups.setdefault(name,[]).append(contributions(scores-raw,known,.5))
        for k in ("random","fuse_on_repeat","skip_all","always_combine"):
            groups.setdefault("vs_"+k,[]).append(contributions(runs["selective"]-runs[k],known,.5))
        tasks[d] = stats
    macro = dict(n=sum(t["n"] for t in tasks.values()),skip_pct=np.mean([t["skip_pct"] for t in tasks.values()]))
    for name,v in groups.items():
        macro[name] = dict(gain=np.mean([x.mean() for x in v]),ci=paired(v))
        if not name.startswith("vs_"):
            macro[name]["score"] = np.mean([t[name] for t in tasks.values()])
    return dict(macro=macro,tasks=tasks)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--export",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if args.export:
        export()
    report = run()
    print(report["macro"])
    if args.check:
        assert read(DEST/"summary.json")==report
    else:
        save(DEST/"summary.json",report)
