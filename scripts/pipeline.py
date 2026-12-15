"""Replay rankings and join fixed two-passage contexts with frozen answer metrics."""
import argparse
import re
from collections import Counter
from paired12 import ROOT, DEST, TARGET, TASKS, read, save, np, match, ndcg, contributions, fuse, paired
from score_flash_full import PILOT, OUT as FLASH, choices_by_key
from librarian.memory import promote
from score_diver import SOURCE, load

OUT = ROOT/"results/pipeline-v1"
REF = TASKS[:7]
ARMS = ("reasoning","fusion","original","group")
METRICS = ("ndcg10","hit1","hit2","recall2","recall5")


def normalize(s):
    return re.findall(r"\w+",s.casefold())


def compare(answer,reference):
    a,b = normalize(answer),normalize(reference)
    if not a or not b:
        return [0.,0.]
    overlap = sum((Counter(a)&Counter(b)).values())
    dp = [0]*(len(a)+1)
    for word in b:
        prev = 0
        for j,x in enumerate(a,1):
            old = dp[j]
            dp[j] = prev+1 if word==x else max(dp[j],dp[j-1])
            prev = old
    return [200*v/(len(a)+len(b)) for v in (overlap,dp[-1])]


def setup(d,arm):
    master = read(TARGET/f"{d}.json")
    data = read(DEST/f"{d}.json")
    votes = choices_by_key(read(PILOT/"votes.json"))
    votes.update(choices_by_key(read(FLASH/"votes.json")))
    keys = [r["key"] for r in master["rows"]]
    assert keys==data["original"]["keys"]==data["abbreviated"]["keys"]
    ids = list(range(len(keys)))
    if arm in ("original","group"):
        block,hist,known = load(SOURCE)[d]
        ids = [keys.index(q["key"].split(":",1)[1]) for q in block["queries"]]
        ranks = read(ROOT/"results/diver-v1/rankings.json")[d]["rankings"]
        orders = read(ROOT/"results/diver-v1/group-order.json")
    else:
        n = len(ids)
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    choices = match(np.asarray(master["similarities"])[np.ix_(ids,ids)],hist,.06)
    selected,rows = [],[]
    for i in ids:
        r = master["rows"][i]
        k = d+":"+keys[i]
        v = votes[k]
        selected.append(data["abbreviated"]["top20"][i][v-1] if v else None)
        pool = r["pool"]
        if arm=="fusion":
            pool = fuse(pool,data["original"]["top20"][i])
        elif arm in ("original","group"):
            pool = ranks[k]
            assert sorted(orders[k])==list(range(100))
            if arm=="group":
                pool = [pool[j] for j in orders[k]]
        assert len(pool)==len(set(pool))==100
        rows.append(dict(key=k,pool=pool,gold=r["gold"]))
    return rows,known,choices,selected


def variants(rows,choices,selected):
    for i,r in enumerate(rows):
        pool = r["pool"]
        yield i,-1,pool
        for j in np.unique(choices[:,i]):
            if j>=0 and selected[j] in pool[1:]:
                yield i,int(j),promote(pool,selected[j])


def context(key,pool):
    return f"{key}/{pool[0]}/{pool[1]}"


def metrics(pool,gold):
    g = set(gold)
    hits = [len(g.intersection(pool[:k])) for k in (1,2,5)]
    return [ndcg(pool,gold),100*hits[0],100*int(hits[1]>0),
            100*hits[1]/max(1,len(g)),100*hits[2]/max(1,len(g))]


def task(d,arm,answers):
    rows,known,choices,selected = setup(d,arm)
    names = list(METRICS)
    if d in REF:
        names += ["token_f1","rouge_l"]
    before = np.zeros((len(names),len(rows)))
    after = np.zeros((len(names),*known.shape))
    changed = np.zeros(known.shape)
    for i,j,pool in variants(rows,choices,selected):
        r = rows[i]
        values = metrics(pool,r["gold"])
        if d in REF:
            values += answers[context(r["key"],pool)]
        if j==-1:
            before[:,i] = values
            after[:,:,i] = before[:,i,None]
        else:
            mask = choices[:,i]==j
            after[:,mask,i] = np.array(values)[:,None]
            changed[mask,i] = 100
    result = {"changed":contributions(changed,known,.5).mean(),"n":len(rows)}
    vectors = {}
    for k,b,a in zip(names,before,after,strict=True):
        delta = a-b
        v = contributions(delta,known,.5)
        baseline = contributions(b,known,.5).mean()
        result[k] = dict(base=baseline,score=baseline+v.mean(),gain=v.mean(),
                         recurring=contributions(delta,known,1.).mean(),
                         unfamiliar=contributions(delta,known,0.).mean())
        vectors[k] = v
    return result,vectors


def run(generated=False):
    answers = read(OUT/("answers.json" if generated else "extractive.json"))["scores"]
    report = {}
    for arm in ARMS:
        tasks = TASKS if arm in ("reasoning","fusion") else TASKS[:3]
        data = {d:task(d,arm,answers) for d in tasks}
        summary = {}
        for name,ds in (("all",tasks),("references",[d for d in tasks if d in REF])):
            out = dict(n=sum(data[d][0]["n"] for d in ds),
                       changed=np.mean([data[d][0]["changed"] for d in ds]))
            for k in data[ds[0]][1]:
                if any(k not in data[d][1] for d in ds):
                    continue
                values = [data[d][0][k] for d in ds]
                out[k] = {f:np.mean([r[f] for r in values]) for f in values[0]}
                out[k]["ci"] = paired([data[d][1][k] for d in ds])
            summary[name] = out
        if arm in ("reasoning","fusion"):
            ref = read(ROOT/"results/promotion-v1/summary.json")["full"]["base" if arm=="reasoning" else arm]
            np.testing.assert_allclose(summary["all"]["ndcg10"]["score"],ref["strict"]["score"],atol=1e-9)
        report[arm] = dict(**summary,tasks={d:data[d][0] for d in tasks})
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--generated",action="store_true")
    args = cli.parse_args()
    result = run(args.generated)
    path = OUT/("generated-summary.json" if args.generated else "summary.json")
    if args.check:
        assert result==read(path)
    else:
        save(path,result)
    for arm,r in result.items():
        print(arm,r["all"]["ndcg10"],r["references"]["token_f1"])
