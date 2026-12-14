"""Separate caching from the benefit of using two DIVER rankings."""
from score_history20 import OUT, TASKS, TARGET, read, save, ndcg, fuse, contributions, paired, np, fusion
import argparse


def run():
    stats = {}
    groups = {}
    contrasts = {"vs_bm25":[],"vs_exact":[],"vs_always":[]}
    for d in TASKS[:3]:
        data = read(TARGET/(d+".json"))
        rows = data["rows"]
        full = read(OUT/(d+"-full.json"))
        original = full["original"]
        view = dict(data,similarities=full["similarities"])
        matched,_ = fusion(d,view,original,20)
        lexical,_ = fusion(d,view,full["bm25"],20)
        n = len(rows)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
        raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
        alt = np.array([ndcg(p,r["gold"]) for r,p in zip(rows,original,strict=True)])
        combined = np.array([ndcg(fuse(r["pool"],p),r["gold"]) for r,p in zip(rows,original)])
        # Exact repeated question strings are represented by the same issue ID.
        runs = dict(rewrite=raw,original=alt,always_fuse=combined,
                    exact_cache=np.where(known,combined,raw),
                    replace_on_repeat=np.where(known,alt,raw))
        stats[d] = {}
        for name,s in runs.items():
            v = contributions(s-raw,known,.5)
            groups.setdefault(name,[]).append(v)
            stats[d][name] = dict(score=contributions(s,known,.5).mean(),
                                  recurring=contributions(s,known,1.).mean())
        contrasts["vs_bm25"].append(matched-lexical)
        contrasts["vs_exact"].append(matched-groups["exact_cache"][-1])
        contrasts["vs_always"].append(matched-groups["always_fuse"][-1])
    macro = {k:dict(score=np.mean([s[k]["score"] for s in stats.values()]),
                    recurring=np.mean([s[k]["recurring"] for s in stats.values()]),
                    ci=paired(v)) for k,v in groups.items()}
    return dict(macro=macro,tasks=stats,contrasts={
        k:dict(gain=np.mean([v.mean() for v in parts]),ci=paired(parts)) for k,parts in contrasts.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result = run()
    print(result["macro"])
    if cli.parse_args().check:
        assert read(OUT/"controls.json")==result
    else:
        save(OUT/"controls.json",result)
