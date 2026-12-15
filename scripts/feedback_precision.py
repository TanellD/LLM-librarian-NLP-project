"""Expected feedback quality curves at fixed mean acceptance within each task."""
import argparse
from paired12 import (ROOT, SOURCE, DEST, TARGET, TASKS, read, save, np, match,
                      ndcg, contributions, load, fuse)
from librarian.memory import promote
from librarian.feedback import majority

OUT = DEST/"precision.json"
GRID = (0,10,20,30,40,50,60,70,80,90,100)


def endpoints(rows,history):
    correct,errors = [],[]
    for r,p in zip(rows,history,strict=True):
        correct.append(next((x for x in p if x in r["gold"]),None))
        errors.append(next(x for x in p if x not in r["gold"]))
    return correct,errors,sum(x is not None for x in correct)/len(rows)


def effects(rows,selected,choices,raw):
    delta = np.zeros(choices.shape)
    for i,r in enumerate(rows):
        for j in np.unique(choices[:,i]):
            if j>=0 and selected[j] in r["pool"][1:]:
                order = promote(r["pool"],selected[j])
                delta[choices[:,i]==j,i] = ndcg(order,r["gold"])-raw[i]
    return delta


def task(d,mode,work):
    data = read(TARGET/f"{d}.json")
    archive = read(DEST/f"{d}.json")
    rows = data["rows"]
    if mode=="short":
        n = len(rows)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
        sim = data["similarities"]
        votes = read(ROOT/"results/flash12-v1/votes.json")["votes"]
        observed = [r["candidates"][v-1] if (v:=votes[d+":"+r["key"]]) else None for r in rows]
    else:
        block,hist,known = work[d]
        source = {d+":"+r["key"]:r for r in rows}
        rows = [source[q["key"]] for q in block["queries"]]
        sim = block["similarities"]
        observed = [majority(q) for q in block["queries"]]
    def align(arm):
        a = archive[arm]
        lookup = dict(zip(a["keys"],a["top20"],strict=True))
        return [lookup[r["key"]] for r in rows]
    history = align("abbreviated" if mode=="short" else "reworded")
    current = align("original")
    if mode=="group":
        rankings = read(ROOT/"results/diver-v1/rankings.json")[d]["rankings"]
        orders = read(ROOT/"results/diver-v1/group-order.json")
        for r in rows:
            key = d+":"+r["key"]
            assert sorted(orders[key])==list(range(100))
            r["pool"] = [rankings[key][i] for i in orders[key]]
        current = [rankings[d+":"+r["key"]][:20] for r in rows]
    good,bad,rate = endpoints(rows,history)
    covered_bad = [x if g is not None else None for x,g in zip(bad,good,strict=True)]
    first = [p[0] for p in history]
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    fused = [dict(r,pool=fuse(r["pool"],p)) for r,p in zip(rows,current,strict=True)]
    extra = np.array([ndcg(r["pool"],r["gold"]) for r in fused])
    out = dict(n=len(rows),covered=round(len(rows)*rate),
               observed=sum(x is not None for x in observed),
               listed=sum(x in r["gold"] for x,r in zip(observed,rows)),
               first_listed=sum(x in r["gold"] for x,r in zip(first,rows)))
    def vec(a):
        return np.stack([contributions(a,known,w) for w in (.5,1.,0.)])
    parts = dict(base=vec(raw),fusion=vec(extra))
    for gate,margin in (("default",.03),("strict",.06)):
        choices = match(sim,hist,margin)
        assert np.all((choices==-1)|(choices[:,:,None]==hist[:,None,:]).any(axis=2))
        out[gate] = dict(hit=float(np.mean(choices[known]==np.where(known)[1])),
                         false=float(np.mean(choices[~known]>=0)))
        for label,rs,b in (("base",rows,raw),("fusion",fused,extra)):
            # An incorrect event is emitted with probability rate at precision zero.
            # Interpolate expectations, including abstentions, without Monte Carlo noise.
            for kind,selected,weight in (("good",good,1.),("bad",bad,rate),("observed",observed,1.),
                                         ("covered_bad",covered_bad,1.),("first",first,1.)):
                parts[gate,label,kind] = vec(effects(rs,selected,choices,b)*weight)
    return out,parts


def sample(groups,draws=10000):
    rng = np.random.default_rng(20261213)
    samples = np.zeros((draws,groups[0].shape[0]))
    for g in groups:
        n = g.shape[-1]
        ix = rng.integers(0,n,(draws,n))
        for j,v in enumerate(g):
            samples[:,j] += v[ix].mean(axis=1)/len(groups)
    return samples.T


def crossing(lo,hi):
    if lo>=0:
        return 0.
    return float(-lo/(hi-lo)) if hi>=0 else None


def summarize(records):
    stats,parts = zip(*records.values())
    result = {k:sum(s[k] for s in stats) for k in ("n","covered","observed","listed","first_listed")}
    macro = {k:np.mean([g[k].mean(axis=1) for g in parts],axis=0) for k in parts[0]}
    for label in ("base","fusion"):
        result[label] = macro[label][0]
    for gate in ("default","strict"):
        report = {k:np.mean([s[gate][k] for s in stats]) for k in ("hit","false")}
        for label in ("base","fusion"):
            keys = [(gate,label,k) for k in ("bad","good","observed","covered_bad","first")]
            a,b,o,c,f = [macro[k] for k in keys]
            offset = macro["fusion"][0]-macro[label][0]
            low,high,obs,restricted,first,control = sample([np.stack([g[k][0] for k in keys]+
                                             [g["fusion"][0]-g[label][0]]) for g in parts])
            def entry(v,s):
                return dict(score=macro[label][0]+v[0],gain=v[0],repeat=v[1],new=v[2],
                            ci=np.percentile(s,[2.5,97.5]).tolist(),
                            vs_fusion=v[0]-offset,vs_fusion_ci=np.percentile(s-control,[2.5,97.5]).tolist())
            curve = dict(observed=entry(o,obs),first=entry(f,first),break_even=crossing(a[0],b[0]),
                         covered_break_even=crossing(c[0],b[0]),
                         covered_match_fusion=crossing(c[0]-offset,b[0]-offset),
                         covered_half=entry((c+b)/2,(restricted+high)/2),
                         match_fusion=crossing(a[0]-offset,b[0]-offset))
            for pct in GRID:
                p = pct/100
                curve[str(pct)] = entry((1-p)*a+p*b,(1-p)*low+p*high)
            report[label] = curve
        result[gate] = report
    result["tasks"] = {d:dict(**s,baseline=g["base"][0].mean(),
                              zero=g["default","base","bad"][0].mean(),
                              perfect=g["default","base","good"][0].mean())
                       for d,(s,g) in records.items()}
    return result


def run():
    work = load(SOURCE)
    report = {}
    for mode in ("short","reworded","group"):
        records = {d:task(d,mode,work) for d in (TASKS if mode=="short" else TASKS[:3])}
        r = report[mode] = summarize(records)
        print(mode,r["base"],r["fusion"],r["covered"],r["observed"],r["listed"],flush=True)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        assert read(OUT)==result
    else:
        save(OUT,result)
