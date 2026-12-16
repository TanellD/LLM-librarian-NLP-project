"""Frozen GroupRank-7B bypass evaluation and same-rate controls."""
import hashlib
import json
import random
import sys
from collections import defaultdict
from bypass_prepare import OUT, WORK
from diver_group import MODEL, REV, CODE_SHA, permutation, plan
from experience import ROOT, TARGET, TASKS, read, save, np, paired, setup, rounded, RATES
from pipeline import ndcg, fuse, match, contributions
from librarian.routing import route
from librarian.memory import promote


def validate(pools,record,partial=False,expected=230):
    payload = json.dumps(pools,separators=(",",":")).encode()
    assert record["inputs"]==hashlib.sha256(payload).hexdigest()
    assert (record["model"],record["revision"],record["source"])==(MODEL,REV,CODE_SHA)
    assert record["stop"]=={"stop":["</answer>"],"include_stop_str_in_output":True}
    pilot,other = plan(pools)
    assert record["pilot"]==pilot
    rec = record["records"]
    assert len(rec)==sum(b["n"] for b in record["batches"])
    assert list(rec)==(pilot+other)[:len(rec)]
    if not partial:
        assert set(rec)==set(pools) and len(rec)==expected
    for key,r in rec.items():
        assert len(r["groups"])==20
        assert r["invalid"]==sum(v is None for _,v in r["groups"])
        assert r["prompt"]>0 and r["generated"]>0
        rng = random.Random("666|"+key)
        order = list(range(100))
        for offset in (0,10):
            rng.shuffle(order)
            for j,(ids,v) in enumerate(r["groups"][offset:offset+10]):
                assert ids==order[10*j:10*j+10]
                assert v is None or (len(v)==10 and all(0<=x<=10 for x in v))
        assert r["order"]==permutation(r["groups"])
    assert sum(r["invalid"] for r in rec.values())==sum(b["invalid"] for b in record["batches"])
    return rec


def histories(sim,d):
    n = len(sim)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    return known,match(sim,hist,.06)


def prepare(d,pools):
    rows,_,_,selected = setup(d,"reasoning")
    dev = read(ROOT/"results/diver-v1/rankings.json")[d]["rankings"]
    ids = [i for i,r in enumerate(rows) if r["key"] not in dev]
    assert len(ids)==(76 if d=="psychology" else 77)
    sim = np.asarray(read(TARGET/f"{d}.json")["similarities"])[np.ix_(ids,ids)]
    known,choices = histories(sim,d)
    items = [dict(rows[i],pool=pools[rows[i]["key"]]) for i in ids]
    return items,known,choices,[selected[i] for i in ids]


def task(d,pools,records,exclude_invalid=False):
    rows,known,choices,selected = prepare(d,pools)
    scores = defaultdict(lambda:np.zeros(known.shape))
    for i,row in enumerate(rows):
        pool = row["pool"]
        key = row["key"]
        r = records[key]
        assert len(set(pool))==len(pool)==100
        ranked = [pool[j] for j in r["order"]]
        fused = fuse(ranked,pool[:20])
        raw,group,combo = [ndcg(v,row["gold"]) for v in (pool,ranked,fused)]
        for j in np.unique(choices[:,i]):
            mask = choices[:,i]==j
            decision = route(pool,j>=0,selected[j] if j>=0 else None,10)
            skip = decision.local
            final = ndcg(decision.ranking,row["gold"]) if skip else group
            post = ndcg(promote(fused,selected[j]),row["gold"]) if skip else combo
            post_any = ndcg(promote(fused,selected[j]),row["gold"]) if j>=0 else combo
            post_group = ndcg(promote(ranked,selected[j]),row["gold"]) if j>=0 else group
            tokens = r["prompt"]+r["generated"]
            for name,v in dict(group=group,raw=raw,fusion=combo,gate=final,
                               keep=raw if skip else group,gate_fusion=final if skip else combo,
                               post=post,post_any=post_any,post_group=post_group,
                               skip=100*skip,token_total=tokens,avoided=tokens*skip,
                               helped=100*(final>group),hurt=100*(final<group),
                               false_match=100*(skip and i!=j)).items():
                scores[name][mask,i] = v
    keep = np.array([not exclude_invalid or not records[row["key"]]["invalid"] for row in rows])
    def evaluate(rate):
        v = {k:contributions(a[:,keep],known[:,keep],rate) for k,a in scores.items()}
        p = v["skip"].mean()/100
        v["random"] = v["group"]*(1-p)+v["raw"]*p
        return v
    return evaluate,[r["key"] for r,ok in zip(rows,keep,strict=True) if ok]


PAIRS = (("gate","group"),("gate","raw"),("gate","keep"),("gate","random"),
         ("gate","fusion"),("gate_fusion","fusion"),("fusion","group"),
         ("post","fusion"),("post_any","fusion"),("post_group","group"))


def report(pools,record):
    rec = validate(pools,record)
    data = {d:task(d,pools,rec) for d in TASKS[:3]}
    result = {}
    for rate in RATES:
        by = {d:fn(rate) for d,(fn,_) in data.items()}
        means = {name:np.mean([v[name].mean() for v in by.values()]) for name in next(iter(by.values()))}
        means["token_pct"] = 100*means["avoided"]/means["token_total"]
        diff = {}
        for left,right in PAIRS:
            delta = [v[left]-v[right] for v in by.values()]
            diff[left+"-vs-"+right] = dict(gain=means[left]-means[right],ci=paired(delta))
        result[str(int(100*rate))] = dict(means=means,contrasts=diff,
            tasks={d:{k:v.mean() for k,v in vals.items()} for d,vals in by.items()})
    main = result["50"]
    clean = {d:task(d,pools,rec,True) for d in TASKS[:3]}
    vals = [fn(.5) for fn,_ in clean.values()]
    delta = [v["gate"]-v["group"] for v in vals]
    sensitivity = dict(n=sum(len(keys) for _,keys in clean.values()),
        gain=np.mean([x.mean() for x in delta]),ci=paired(delta),
        skip=np.mean([v["skip"].mean() for v in vals]))
    for a,b in (("post","fusion"),("post_any","fusion"),("post_group","group")):
        diff = [v[a]-v[b] for v in vals]
        sensitivity[a] = dict(gain=np.mean([x.mean() for x in diff]),ci=paired(diff))
    return rounded(dict(n=len(rec),invalid=sum(r["invalid"] for r in rec.values()),
        valid_only=sensitivity,
        seconds=sum(b["seconds"] for b in record["batches"]),
        prompt=sum(r["prompt"] for r in rec.values()),generated=sum(r["generated"] for r in rec.values()),
        distinct_skips=sum(int((fn(.5)["skip"]>0).sum()) for fn,_ in data.values()),
        meets_target=bool(main["means"]["skip"]>=20 and main["contrasts"]["gate-vs-group"]["ci"][0]>-1),
        rates=result))


if __name__=="__main__":
    pools = read(OUT/"candidates.json")
    if "--import-run" in sys.argv:
        import base64,zlib
        src = json.loads(zlib.decompress(base64.b64decode((WORK/"result.b64").read_bytes())))
        validate(pools,src)
        (OUT/"record.json").write_bytes((json.dumps(src,separators=(",",":"))+"\n").encode())
    result = report(pools,read(OUT/"record.json"))
    if "--check" in sys.argv:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    print(result["rates"]["50"]["means"],result["rates"]["50"]["contrasts"])
