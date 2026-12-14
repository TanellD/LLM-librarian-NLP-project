"""Reproduce the paired review pilot from saved decisions."""
from score_bright12 import ROOT, TASKS, TARGET, read, save, auto_select, replay_task, paired
from score_flash12 import OUTPUT
import numpy as np
import argparse
from hashlib import sha256

OUT = ROOT/"results/individual-v1"


def score(single,sol):
    old = read(OUTPUT/"votes.json")["votes"]
    rows = {}
    mini = {}
    for d in TASKS:
        keys = []
        for r in read(TARGET/(d+".json"))["rows"]:
            k = d+":"+r["key"]
            keys.append(k)
            rows[k] = r
            doc = auto_select(r["candidates"],r["logits"])
            mini[k] = r["candidates"].index(doc)+1 if doc is not None else 0
        assert set(sorted(keys,key=lambda k:sha256(("individual-v1|"+k).encode()).digest())[:10])<=single.keys()
    assert len(single)==120
    hard = [k for k in single if len({single[k],mini[k],old[k]})>1]
    assert set(sol)==set(sorted(hard,key=lambda k:sha256(("sol-v1|"+k).encode()).digest())[:24])
    def summarize(keys,policies):
        result = dict(n=len(keys),available=sum(bool(set(rows[k]["gold"])&set(rows[k]["candidates"])) for k in keys))
        for name,votes in policies.items():
            assert all(type(votes[k])==int and 0<=votes[k]<=3 for k in keys)
            result[name] = dict(accepted=sum(votes[k]>0 for k in keys),
                listed=sum(rows[k]["candidates"][votes[k]-1] in rows[k]["gold"] for k in keys if votes[k]),
                different=sum(votes[k]!=old[k] for k in keys))
        return result
    policies = dict(minilm=mini,batch=old,individual=single)
    review = summarize(single,policies)
    difficult = summarize(sol,dict(**policies,sol=sol))
    groups = {"batch":[],"individual":[],"cascade":[]}
    for d in TASKS:
        data = read(TARGET/(d+".json"))
        selections = {}
        for name,votes in dict(batch=old,individual=old|single,cascade=old|single|sol).items():
            picks = []
            for r in data["rows"]:
                pick = votes[d+":"+r["key"]]
                picks.append(r["candidates"][pick-1] if pick else None)
            selections[name] = picks
        stats,values = replay_task(d,data,selections)
        for name in groups:
            groups[name].append(values[name])
    base = read(TARGET/"summary.json")["macro"]["base"]
    replay = {name:dict(score=base+np.mean([v.mean() for v in parts]),
                        vs_batch_ci=paired([a-b for a,b in zip(parts,groups["batch"])]))
              for name,parts in groups.items()}
    return dict(pilot=review,disagreement=difficult,replay=replay)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result = score(read(OUT/"flash.json"),read(OUT/"sol.json"))
    print(result)
    if cli.parse_args().check:
        assert read(OUT/"summary.json")==result
    else:
        save(OUT/"summary.json",result)
