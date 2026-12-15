"""Estimate the complete-policy effect by sampling historical sources, not probes."""
import argparse
import re
from paired12 import ROOT, DEST, TARGET, TASKS, read, save, np, match, ndcg, contributions, paired
from diver_review import policies, OUT as LOCAL
from librarian.memory import promote
from hashlib import sha256

OUT = ROOT/"results/flash-diver-pilot"


def parse(text):
    value = text.strip()
    # Explanations may mention passage IDs. Only allow a final explicit abstention.
    if value.endswith("\n\n0") and not re.search(r"(?m)^\s*\d+\s*$",value[:-3]):
        return 0
    if not re.fullmatch(r"(?:[0-9]|1[0-9]|20)",value):
        raise ValueError("Expected one choice")
    return int(value)


def indices(d,keys):
    def key(i):
        return sha256(("flash-diver-v1|"+d+":"+keys[i]).encode()).digest()
    return sorted(range(len(keys)),key=key)[:10]


def source_effects(rows,choices,known,selected,ids):
    # Each encounter uses at most one history. Attribute its delta to that source.
    # For the fixed half-domain histories these weights equal contributions(...,.5).
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    n = len(rows)
    assert len(ids)==len(selected)
    assert np.all(known.sum(axis=1)==n//2)
    result = np.zeros((len(ids),2))
    for a,(j,doc) in enumerate(zip(ids,selected,strict=True)):
        if doc is None:
            continue
        mask = choices==j
        assert np.all(known[mask.nonzero()[0],j])
        for i in np.flatnonzero(mask.any(axis=0)):
            r = rows[i]
            if doc not in r["pool"][1:]:
                continue
            change = ndcg(promote(r["pool"],doc),r["gold"])-raw[i]
            for k,condition in enumerate((known,~known)):
                result[a,k] += n*change*np.mean(mask[:,i]*condition[:,i]/condition.sum(axis=1))
    return result


def task(d,votes):
    data = read(TARGET/f"{d}.json")
    a = read(DEST/f"{d}.json")["abbreviated"]
    rows = data["rows"]
    n = len(rows)
    assert [r["key"] for r in rows]==a["keys"]
    ids = indices(d,a["keys"])
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    choices = match(data["similarities"],hist,.03)
    base = contributions(np.array([ndcg(r["pool"],r["gold"]) for r in rows]),known,.5).mean()
    candidates = a["top20"]
    mini = policies(candidates,read(LOCAL/f"{d}.json")["logits"])["top20_0"]
    control = source_effects(rows,choices,known,mini,range(n))
    reference = read(LOCAL/"summary.json")["tasks"][d]["base"]["top20_0"]
    np.testing.assert_allclose(control[:,:2].mean(0),[reference["recurring"],reference["unfamiliar"]],atol=1e-10)
    selected = []
    for i in ids:
        rank = votes[d+":"+a["keys"][i]]
        assert type(rank) is int and 0<=rank<=20
        selected.append(candidates[i][rank-1] if rank else None)
    stats = dict(n=n,baseline=base,covered=sum(bool(set(candidates[i])&set(rows[i]["gold"])) for i in ids))
    # Secondary sensitivity: exactly the ten pilot issues with five in memory.
    small = [rows[i] for i in ids]
    subhist = np.array([rng.permutation(10)[:5] for _ in range(100)])
    subknown = (subhist[:,:,None]==np.arange(10)).any(axis=1)
    subchoices = match(np.asarray(data["similarities"])[np.ix_(ids,ids)],subhist,.03)
    stats["small_base"] = np.mean([ndcg(r["pool"],r["gold"]) for r in small])
    vectors = {}
    for name,picks in (("flash",selected),("mini",[mini[i] for i in ids]),
                       ("first",[candidates[i][0] for i in ids])):
        v = source_effects(rows,choices,known,picks,ids)[:,:2]
        vectors[name] = v.mean(1)
        local = source_effects(small,subchoices,subknown,picks,range(10)).mean(1)
        vectors[name+"_small"] = local
        accepted = [(rows[i],doc) for i,doc in zip(ids,picks) if doc is not None]
        eligible = [(r,x) for r,x in accepted if x in r["pool"][1:]]
        stats[name] = dict(accepted=len(accepted),listed=sum(x in r["gold"] for r,x in accepted),
                           eligible=len(eligible),eligible_listed=sum(x in r["gold"] for r,x in eligible),
                           gain=v.mean(),recurring=v[:,0].mean(),unfamiliar=v[:,1].mean(),
                           small_gain=local.mean())
    return stats,vectors


def run():
    archive = read(OUT/"votes.json")
    assert archive["model"]=="deepseek-v4.1-flash"
    votes = {r["key"]:r["choice"] for r in archive["votes"]}
    assert len(votes)==len(archive["votes"])==120
    tasks = {d:task(d,votes) for d in TASKS}
    stats,groups = zip(*tasks.values())
    report = dict(baseline=np.mean([s["baseline"] for s in stats]),covered=sum(s["covered"] for s in stats),
                  input=sum(v["input"] for v in archive["votes"]),output=sum(v["output"] for v in archive["votes"]))
    report["small_base"] = np.mean([s["small_base"] for s in stats])
    for k in ("flash","mini","first"):
        row = {f:sum(s[k][f] for s in stats) for f in ("accepted","listed","eligible","eligible_listed")}
        for f in ("gain","recurring","unfamiliar","small_gain"):
            row[f] = np.mean([s[k][f] for s in stats])
        row["small_score"] = report["small_base"]+row["small_gain"]
        row["small_ci"] = paired([g[k+"_small"] for g in groups])
        row.update(score_estimate=report["baseline"]+row["gain"],
                   ci=paired([g[k] for g in groups]),flash_minus=np.mean([np.mean(g["flash"]-g[k]) for g in groups]),
                   diff_ci=paired([g["flash"]-g[k] for g in groups]))
        report[k] = row
    return dict(macro=report,tasks=dict(zip(TASKS,stats)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    output = run()
    print(output["macro"])
    if args.check:
        assert output==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",output)
