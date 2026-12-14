"""Score only complete Flash judgments. No network access."""
from score_bright12 import ROOT, TASKS, TARGET, read, save, replay_task, paired
import argparse
import numpy as np

WORK = ROOT/"runs/flash12-choice"
OUTPUT = ROOT/"results/flash12-v1"


def collect():
    votes = {}
    input_tokens = output_tokens = 0
    for i in range(173):
        packet = read(WORK/f"{i:03d}.input")
        out = read(WORK/f"{i:03d}.json")
        if "votes" not in out:
            out = read(WORK/f"{i:03d}.retry.json")
        assert out["model"]=="deepseek-v4.1-flash" and out["sha"]==packet["sha"]
        assert packet["keys"]==out["keys"] and out["finish"]=="stop"
        input_tokens += out["input"]
        output_tokens += out["output"]
        for k,v in zip(out["keys"],out["votes"],strict=True):
            assert k not in votes
            votes[k] = v
    assert len(votes)==1384
    return dict(votes=votes,input_tokens=input_tokens,output_tokens=output_tokens)


def evaluate(votes):
    tasks = {}
    changes,contrasts,matched = [],[],[]
    for d in TASKS:
        data = read(TARGET/(d+".json"))
        decisions = []
        for row in data["rows"]:
            pick = votes[d+":"+row["key"]]
            assert type(pick)==int and 0<=pick<=3
            decisions.append(row["candidates"][pick-1] if pick else None)
        stats,groups = replay_task(d,data,{"flash":decisions})
        stats["abstained_with_positive"] = sum(
            doc is None and bool(set(r["gold"]).intersection(r["candidates"]))
            for r,doc in zip(data["rows"],decisions))
        a,b = stats["flash"]["changed_pct"],stats["automatic"]["changed_pct"]
        matched.append(min(a,b)*(groups["flash"]/a-groups["automatic"]/b)
                       if min(a,b)>0 else np.zeros_like(groups["flash"]))
        tasks[d] = stats
        changes.append(groups["flash"])
        contrasts.append(groups["flash"]-groups["automatic"])
    macro = {k:np.mean([r["flash"][k] for r in tasks.values()])
             for k in ("score","gain","recurring","unfamiliar","changed_pct")}
    macro.update({k:sum(r["flash"][k] for r in tasks.values())
                  for k in ("better","worse","listed","accepted")})
    macro.update(ci=paired(changes),base=np.mean([r["base"] for r in tasks.values()]),
                 vs_minilm=np.mean([x.mean() for x in contrasts]),vs_minilm_ci=paired(contrasts))
    macro.update(vs_rate_matched=np.mean([x.mean() for x in matched]),rate_matched_ci=paired(matched),
                 abstained_with_positive=sum(r["abstained_with_positive"] for r in tasks.values()))
    return dict(macro=macro,tasks=tasks)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = read(OUTPUT/"votes.json") if args.check else collect()
    result = evaluate(data["votes"])
    if args.check:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    check(a[k],b[k])
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        check(result,read(OUTPUT/"summary.json"))
    else:
        save(OUTPUT/"votes.json",data)
        save(OUTPUT/"summary.json",result)
    print(result["macro"])
