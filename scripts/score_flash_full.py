"""Paired full-history and pilot-excluded evaluation using frozen Flash choices."""
import argparse
import math
from numbers import Integral
from diver_review import OUT as LOCAL, evaluate, policies
from paired12 import ROOT, DEST, TARGET, TASKS, read, save, np, match, paired, fuse
from score_flash_diver import OUT as PILOT, indices, source_effects

OUT = ROOT/"results/flash-diver-full"


def check_archive(expected, actual, path="result"):
    """Allow rounding noise only for real-valued metrics in the JSON archive."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise AssertionError(f"{path}: different fields")
        for key, value in expected.items():
            check_archive(value, actual[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
            raise AssertionError(f"{path}: different sequence")
        for i, value in enumerate(expected):
            check_archive(value, actual[i], f"{path}[{i}]")
        return
    if type(expected) is float:
        ok = (isinstance(actual, (float, np.floating))
              and math.isfinite(actual)
              and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0))
    elif type(expected) is int:
        ok = isinstance(actual, Integral) and not isinstance(actual, bool) and actual == expected
    else:
        ok = type(expected) is type(actual) and actual == expected
    if not ok:
        raise AssertionError(f"{path}: expected {expected!r}, got {actual!r}")


def choices_by_key(record):
    assert record["model"]=="deepseek-v4.1-flash"
    votes = {v["key"]:v["choice"] for v in record["votes"]}
    assert len(votes)==len(record["votes"])
    assert all(type(v) is int and 0<=v<=20 for v in votes.values())
    return votes


def task(d,pilot,additional,exclude):
    data = read(TARGET/f"{d}.json")
    archive = read(DEST/f"{d}.json")
    keys = [r["key"] for r in data["rows"]]
    assert all(archive[a]["keys"]==keys for a in ("original","abbreviated"))
    seed_ids = set(indices(d,keys))
    ids = [i for i in range(len(keys)) if not exclude or i not in seed_ids]
    rows = [data["rows"][i] for i in ids]
    pools = [archive["abbreviated"]["top20"][i] for i in ids]
    scores = read(LOCAL/f"{d}.json")["logits"]
    mini = policies(pools,[scores[i] for i in ids])["top20_0"]
    flash = []
    for i,p in zip(ids,pools,strict=True):
        c = (pilot if i in seed_ids else additional)[d+":"+keys[i]]
        flash.append(p[c-1] if c else None)
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    matches = match(np.asarray(data["similarities"])[np.ix_(ids,ids)],hist,.03)
    fused = [dict(r,pool=fuse(r["pool"],archive["original"]["top20"][i]))
             for r,i in zip(rows,ids,strict=True)]
    picks = dict(top20_0=flash,mini=mini)
    stats = dict(n=n,accepted=sum(x is not None for x in flash),
                 listed=sum(x in r["gold"] for x,r in zip(flash,rows,strict=True)))
    vectors = {}
    for label,rs in (("base",rows),("fusion",fused)):
        base,results = evaluate(rs,matches,known,picks,split_effects=True)
        f = results["top20_0"]
        delta = f.pop("per_query")
        repeat,new = f.pop("split_effects")
        np.testing.assert_allclose(delta,(repeat+new)/2,atol=1e-10)
        # Independently sum the same changes by historical source, as in the pilot.
        source = source_effects(rs,matches,known,flash,range(n))
        np.testing.assert_allclose(source.mean(axis=0),[repeat.mean(),new.mean()],atol=1e-10)
        diff = delta-results["mini"]["per_query"]
        stats[label] = dict(**f,baseline=base.mean(),mini=results["mini"]["score"],
                            vs_mini=diff.mean(),ci=paired([delta]))
        vectors[label] = (delta,diff,repeat,new,base)
    return stats,vectors


def summarize(pilot,additional,exclude):
    records = {d:task(d,pilot,additional,exclude) for d in TASKS}
    stats,vecs = zip(*records.values())
    result = {k:sum(s[k] for s in stats) for k in ("n","accepted","listed")}
    for label in ("base","fusion"):
        rs = [s[label] for s in stats]
        row = {k:np.mean([s[k] for s in rs]) for k in ("baseline","score","gain","recurring",
                "unfamiliar","mini","vs_mini","changed_pct")}
        row["ci"] = paired([g[label][0] for g in vecs])
        row["recurring_ci"] = paired([g[label][2] for g in vecs])
        row["unfamiliar_ci"] = paired([g[label][3] for g in vecs])
        row["helped"] = sum(s["helped"] for s in rs)
        row["hurt"] = sum(s["hurt"] for s in rs)
        row["vs_mini_ci"] = paired([g[label][1] for g in vecs])
        row["components"] = {k:np.mean([s["components"][k] for s in rs]) for k in rs[0]["components"]}
        row["ranks"] = {b:{k:sum(s["ranks"][b][k] for s in rs) for k in ("n","listed")}
                        for b in rs[0]["ranks"]}
        result[label] = row
    gaps = [g["base"][4]+g["base"][0]-g["fusion"][4] for g in vecs]
    result["vs_fusion_without_memory"] = dict(gain=np.mean([g.mean() for g in gaps]),ci=paired(gaps))
    # Sensitivity to task composition, separate from within-task question resampling.
    effects = {d:v["base"][0] for d,(_,v) in records.items()}
    result["task_resample_ci"] = paired([np.array([v.mean() for v in effects.values()])])
    for d,(s,_) in records.items():
        rest = [v for k,v in effects.items() if k!=d]
        s["without_task"] = dict(gain=np.mean([v.mean() for v in rest]),ci=paired(rest))
    result["tasks"] = dict(zip(TASKS,stats))
    return result


def run():
    pilot = choices_by_key(read(PILOT/"votes.json"))
    record = read(OUT/"votes.json")
    more = choices_by_key(record)
    assert len(pilot)==120 and len(more)==1264 and not pilot.keys()&more.keys()
    full = summarize(pilot,more,False)
    rest = summarize(pilot,more,True)
    reference = read(LOCAL/"summary.json")
    for k in ("base","fusion"):
        np.testing.assert_allclose(full[k]["mini"],reference[k]["top20_0"]["score"],atol=1e-10,rtol=0)
    assert full["accepted"]-rest["accepted"]==79 and full["listed"]-rest["listed"]==32
    for report in (full,rest):
        for k in ("base","fusion"):
            ranks = report[k]["ranks"]
            assert sum(r["n"] for r in ranks.values())==report["accepted"]
            assert sum(r["listed"] for r in ranks.values())==report["listed"]
    return dict(full=full,remaining=rest,usage={k:sum(v[k] for v in record["votes"]) for k in ("input","output")})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    print(result["full"]["base"],result["remaining"]["base"],result["usage"])
    if args.check:
        check_archive(read(OUT/"summary.json"), result)
    else:
        save(OUT/"summary.json",result)
