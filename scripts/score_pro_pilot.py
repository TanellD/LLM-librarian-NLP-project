"""Same-sample review and paired cost comparisons. No network dependencies."""
import argparse
from score_flash_diver import ROOT, DEST, TARGET, TASKS, OUT as FLASH, task, read, save, paired, np

OUT = ROOT/"results/pro-diver-pilot"


def pick(policy,f,p):
    if policy=="flash":
        return f,False
    if policy=="pro":
        return p,True
    if policy=="abstain":
        return (p,True) if f==0 else (f,False)
    if policy=="below_three":
        return (p,True) if f>3 else (f,False)
    if policy=="confirm":
        return (f if f==p else 0),bool(f)
    raise ValueError(policy)


def comparison(flash,pro):
    assert len(flash)==len(pro)==120 and flash.keys()==pro.keys()
    assert all(type(v["choice"]) is int and 0<=v["choice"]<=20 for v in [*flash.values(),*pro.values()])
    gold = {}
    for d in TASKS:
        a = read(DEST/f"{d}.json")["abbreviated"]
        rows = read(TARGET/f"{d}.json")["rows"]
        for r,key,pool in zip(rows,a["keys"],a["top20"],strict=True):
            assert key==r["key"]
            gold[d+":"+key] = {j for j,x in enumerate(pool,1) if x in r["gold"]}
    draws = np.random.default_rng(20261213).integers(0,10,(12,10000,10))
    result = {}
    for policy in ("flash","pro","abstain","below_three","confirm"):
        selected = {}
        calls = peak = pro_input = pro_output = 0
        for k,f in flash.items():
            p = pro[k]
            choice,use = pick(policy,f["choice"],p["choice"])
            selected[k] = choice
            if policy!="pro":
                peak += 600*f["input"]+2400*f["output"]
            if use:
                calls += 1
                pro_input += p["input"]
                pro_output += p["output"]
                # Last Resort lists a 9x balance multiplier for the Pro alias.
                peak += 9*(1320*p["input"]+3960*p["output"])
        outcomes = np.array([[(int(bool(selected[k])),int(selected[k] in gold[k]))
                              for k in sorted(selected) if k.startswith(d+":")] for d in TASKS])
        counts = sum(outcomes[j,draws[j]].sum(1) for j in range(12))
        accepted,listed = outcomes.sum((0,1)).tolist()
        ratios = np.divide(counts[:,1],counts[:,0],where=counts[:,0]>0,
                            out=np.full(len(counts),np.nan))
        stats,vectors = zip(*(task(d,selected) for d in TASKS))
        if policy=="flash":
            ref = vectors
            ref_ratios = ratios
        row = dict(accepted=accepted,listed=listed,precision=listed/accepted if accepted else None,
                   pro_calls=calls,pro_input=pro_input,pro_output=pro_output,
                   peak_balance=peak/1e9,off_peak_balance=peak/2e9,
                   eligible=sum(s["flash"]["eligible"] for s in stats),
                   eligible_listed=sum(s["flash"]["eligible_listed"] for s in stats))
        if accepted:
            row["precision_delta_ci"] = np.nanpercentile(ratios-ref_ratios,[2.5,97.5]).tolist()
        for field,base in (("flash_small","small_base"),("flash","baseline")):
            diffs = [g[field]-f[field] for g,f in zip(vectors,ref,strict=True)]
            gains = [g[field] for g in vectors]
            row[base] = dict(score=np.mean([s[base]+g.mean() for s,g in zip(stats,gains)]),
                             gain=np.mean([g.mean() for g in gains]),ci=paired(gains),
                             vs_flash=np.mean([v.mean() for v in diffs]),vs_flash_ci=paired(diffs))
        result[policy] = row
    return result


def run():
    def votes(path,model):
        a = read(path/"votes.json")
        assert a["model"]==model and len(a["votes"])==120
        if path==OUT:
            assert a["served_by_model"]=="deepseek-v4-pro" and a["source"]=="deepseek-lastresort"
        return {v["key"]:v for v in a["votes"]}
    return comparison(votes(FLASH,"deepseek-v4.1-flash"),votes(OUT,"deepseek-v4-pro-0813"))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    for k,r in result.items():
        print(k,r["listed"],r["accepted"],r["small_base"],r["peak_balance"])
