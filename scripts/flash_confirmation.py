"""Offline confirmation of Flash choices using the already scored MiniLM lists."""
import argparse
from score_flash_full import TASKS, LOCAL, PILOT, OUT, task, read, save, choices_by_key, np, paired
from paired12 import DEST


def run():
    pilot = choices_by_key(read(PILOT/"votes.json"))
    rest = choices_by_key(read(OUT/"votes.json"))
    additional = {}
    for d in TASKS:
        keys = read(DEST/f"{d}.json")["abbreviated"]["keys"]
        for k,s in zip(keys,read(LOCAL/f"{d}.json")["logits"],strict=True):
            additional[d+":"+k] = 1+int(np.argmax(s)) if max(s)>0 else 0
    def gate(choices,policy):
        return {k:(x if policy=="all" or (policy=="agree" and x==additional[k])
                   or (policy=="no_conflict" and additional[k] in (0,x)) else 0)
                for k,x in choices.items()}
    result = {}
    for exclude in (False,True):
        group = {}
        for policy in ("all","no_conflict","agree"):
            p,r = gate(pilot,policy),gate(rest,policy)
            stats,vectors = zip(*(task(d,p,r,exclude) for d in TASKS))
            if policy=="all":
                reference = vectors
            row = {k:sum(s[k] for s in stats) for k in ("accepted","listed")}
            for label in ("base","fusion"):
                gaps = [v[label][0]-ref[label][0] for v,ref in zip(vectors,reference,strict=True)]
                row[label] = dict(score=np.mean([s[label]["score"] for s in stats]),
                                  gain=np.mean([s[label]["gain"] for s in stats]),
                                  ci=paired([v[label][0] for v in vectors]),
                                  vs_flash=np.mean([x.mean() for x in gaps]),diff_ci=paired(gaps))
            group[policy] = row
        result["remaining" if exclude else "full"] = group
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    output = run()
    if args.check:
        assert output==read(OUT/"confirmation.json")
    else:
        save(OUT/"confirmation.json",output)
    for split,group in output.items():
        for policy,r in group.items():
            print(split,policy,r["listed"],r["accepted"],r["base"])
