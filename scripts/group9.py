"""Offline confirmation and matched controls for recurring BRIGHT."""
import json
import sys
from collections import defaultdict
from group9_prepare import OUT, WORK
from bypass_validate import validate, rounded, RATES
from pipeline import ROOT, DEST, TARGET, TASKS, setup, fuse, ndcg, contributions, paired, np, read, save
from score_flash_full import LOCAL, policies
from score_prefix import DEST as PREFIX, prefix_lookup
from librarian.memory import promote, match


def single_pass(pool, groups):
    """Follow the worker's shuffled tie order using only the first ten calls."""
    scores = {}
    for ids, values in groups[:10]:
        scores.update(zip(ids, values if values is not None else [0]*10, strict=True))
    assert len(scores) == 100
    return [pool[i] for i in sorted(scores,key=scores.get,reverse=True)]


def measure(domain, pools, records):
    rows, known, choices, flash = setup(domain, "reasoning")
    archive = read(DEST/f"{domain}.json")
    history = archive["abbreviated"]["top20"]
    mini = policies(history, read(LOCAL/f"{domain}.json")["logits"])["top20_0"]
    prefix = read(PREFIX/f"{domain}.json")
    assert prefix["exact_hits"] == 0
    n = len(rows)
    rng = np.random.default_rng(20261213 + TASKS.index(domain))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    derived = prefix_lookup(prefix["prefix_ids"], hist)
    nearest = match(read(TARGET/f"{domain}.json")["similarities"],hist,0)
    values = defaultdict(lambda: np.zeros_like(known, dtype=float))
    valid = []
    for i, row in enumerate(rows):
        key, gold = row["key"], row["gold"]
        raw, rec = pools[key], records[key]
        valid.append(not rec["invalid"])
        ranked = [raw[t] for t in rec["order"]]
        fused = fuse(ranked, raw[:20])
        half = fuse(single_pass(raw,rec["groups"]),raw[:20])
        assert len(set(fused)) == 100
        def score(order):
            return ndcg(order, gold)
        base = score(fused)
        for j in np.unique(nearest[:, i]):
            values["nearest"][nearest[:, i]==j, i] = score(promote(fused,flash[j]))
        for j in np.unique(derived[:, i]):
            values["prefix"][derived[:, i]==j, i] = score(promote(fused,flash[j])) if j>=0 else base
        for j in np.unique(choices[:, i]):
            mask = choices[:, i]==j
            pick = flash[j] if j>=0 else None
            bypass = pick in raw[:10]
            after = promote(fused,pick)
            h = history[j] if j>=0 else []
            # Same feedback as Librarian, but only a small reciprocal-rank bonus.
            soft = fuse(fused,[pick]) if pick is not None else fused
            top3 = after if pick in h[:3] else fused
            top10 = after if bypass else fused
            half_post = promote(half,pick)
            # Semantic cache is constrained to the current pool, retaining the
            # remaining fused order. This also preserves all query exclusions.
            cached = [x for x in h if x in raw] + [x for x in fused if x not in h]
            ranks = dict(raw=raw, group=ranked, fusion=fused, exact=fused,
                         librarian=after, group_post=promote(ranked,pick),
                         semantic=cached, history_fusion=fuse(fused,h), soft=soft,
                         history_top3=top3, current_top10=top10,
                         half=half, half_post=half_post,
                         adaptive_half=half_post if bypass else after,
                         first=promote(fused,h[0] if h else None),
                         mini=promote(fused,mini[j] if j>=0 else None),
                         bypass=promote(raw,pick) if bypass else ranked)
            for name, order in ranks.items():
                values[name][mask,i] = score(order)
            for depth in (1,3,5,10):
                gate = pick in raw[:depth]
                values[f"skip_{depth}"][mask,i] = 100*gate
                values[f"route_{depth}"][mask,i] = score(promote(raw,pick) if gate else after)
            change = score(after)-base
            for name, order in (("before",fused),("after",after)):
                hits = [idx for idx,x in enumerate(order[:10]) if x in gold]
                values[name+"_recall10"][mask,i] = 100*len(hits)/max(len(gold),1)
                values[name+"_hit2"][mask,i] = 100*bool(hits and hits[0]<2)
                values[name+"_mrr10"][mask,i] = 100/(1+hits[0]) if hits else 0
            for bucket, condition in (("listed",pick in gold),("unlisted",pick not in gold),
                                      ("correct_issue",j==i),("wrong_issue",j!=i)):
                values[bucket+"_gain"][mask,i] = change if condition else 0
            for name, flag in dict(skip=bypass, changed=after!=fused,
                                   helped=change>0, hurt=change<0,
                                   false_promotion=after!=fused and j!=i).items():
                values[name][mask,i] = 100*flag
    delta = values["librarian"] - values["fusion"]
    balanced = sum((delta*m).sum(0)/m.sum(0) for m in (known,~known))/2
    return ({str(round(100*r)):{k:contributions(v,known,r) for k,v in values.items()}
             for r in RATES}, balanced, np.array(valid))


def contrast(vectors):
    return dict(change=np.mean([v.mean() for v in vectors]), ci=paired(vectors))


def simultaneous(tasks):
    """Two-sided max-t intervals over all fused-policy alternatives at 50%."""
    names = ["librarian","prefix","nearest","semantic","history_fusion","first",
             "mini","soft","history_top3","current_top10","half","half_post",
             "adaptive_half","route_1","route_3","route_5","route_10"]
    rng = np.random.default_rng(20261213)
    draws = 50000
    samples = np.zeros((draws,len(names)))
    estimate = np.zeros(len(names))
    for rates,_,_ in tasks.values():
        v = rates["50"]
        delta = np.stack([v[k]-v["fusion"] for k in names],axis=1)
        estimate += delta.mean(0)/len(tasks)
        for i in range(0,draws,250):
            ids = rng.integers(0,len(delta),(250,len(delta)))
            samples[i:i+250] += delta[ids].mean(1)/len(tasks)
    se = samples.std(0,ddof=1)
    assert (se>0).all()
    critical = np.percentile(np.max(np.abs((samples-estimate)/se),axis=1),95)
    return {name:dict(change=x,ci=[x-critical*s,x+critical*s])
            for name,x,s in zip(names,estimate,se,strict=True)}


def report(tasks):
    results = {}
    for rate in next(iter(tasks.values()))[0]:
        by = {d:t[0][rate] for d,t in tasks.items()}
        means = {k:np.mean([v[k].mean() for v in by.values()]) for k in next(iter(by.values()))}
        pairs = [("librarian","fusion"),("group_post","group"),("bypass","group")]
        if rate=="50":
            pairs += [("librarian",k) for k in ("semantic","history_fusion","first","mini",
                       "prefix","nearest","soft","history_top3","current_top10")]
            pairs += [("after_"+k,"before_"+k) for k in ("hit2","recall10","mrr10")]
            pairs += [(k,"fusion") for k in ("half","half_post","adaptive_half",
                       "route_1","route_3","route_5","route_10")]
            pairs += [("half_post","half"),("adaptive_half","librarian")]
        tests = {a+"_vs_"+b:contrast([v[a]-v[b] for v in by.values()]) for a,b in pairs}
        results[rate] = dict(means=means,tests=tests,
            domains={d:{k:v.mean() for k,v in t.items()} for d,t in by.items()})
    gated = [a["50"]["current_top10"]-a["50"]["fusion"] for a,_,_ in tasks.values()]
    return dict(rates=results, simultaneous=simultaneous(tasks),
                gated=contrast(gated),
                gated_valid=contrast([g[t[2]] for g,t in zip(gated,tasks.values(),strict=True)]),
                gated_leave_one_out={d:np.mean([g.mean() for j,g in enumerate(gated) if j!=i])
                                     for i,d in enumerate(tasks)},
                balanced=contrast([t[1] for t in tasks.values()]),
                valid_only=contrast([(a["50"]["librarian"]-a["50"]["fusion"])[ok]
                                     for a,_,ok in tasks.values()]))


def previous():
    old = ROOT/"results/diver-v1"
    other = ROOT/"results/bypass-validation"
    pools = {k:r for v in read(old/"rankings.json").values() for k,r in v["rankings"].items()}
    records = read(old/"group-records.json")["records"]
    assert {k:r["order"] for k,r in records.items()} == read(old/"group-order.json")
    pools.update(read(other/"candidates.json"))
    records.update(read(other/"record.json")["records"])
    assert len(pools)==len(records)==307
    return {d:measure(d,pools,records) for d in TASKS[:3]}


if __name__=="__main__":
    if "--previous" in sys.argv:
        print(rounded(report(previous())["rates"]["50"]))
        sys.exit()
    pools = read(OUT/"candidates.json")
    path = OUT/"record.json"
    record = read(WORK/"group.json" if "--import-run" in sys.argv else path)
    rec = validate(pools,record,expected=1077)
    if "--import-run" in sys.argv:
        path.write_bytes((json.dumps(record,separators=(",",":"))+"\n").encode())
    tasks = {d:measure(d,pools,rec) for d in TASKS[3:]}
    primary = report(tasks)
    for name, domains in (("stack_exchange",TASKS[3:7]),("code_math",TASKS[7:])):
        vals = [tasks[d][0]["50"] for d in domains]
        primary[name] = contrast([v["librarian"]-v["fusion"] for v in vals])
    result = rounded(dict(confirmation=primary, descriptive=report({**previous(),**tasks}),
                          invalid=sum(v["invalid"] for v in rec.values()),
                          seconds=sum(b["seconds"] for b in record["batches"])))
    if "--check" in sys.argv:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    print(result["confirmation"]["rates"]["50"]["tests"])
