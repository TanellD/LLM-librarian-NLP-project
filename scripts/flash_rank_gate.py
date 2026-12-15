"""Can the historical rank of a Flash selection identify weak feedback?"""
import argparse
from score_flash_full import OUT, PILOT, TASKS, read, save, choices_by_key, task, np, paired


def run():
    early = choices_by_key(read(PILOT/"votes.json"))
    late = choices_by_key(read(OUT/"votes.json"))
    def gate(choices):
        return {k:v if v<=3 else 0 for k,v in choices.items()}
    report = {}
    for exclude in (False,True):
        full = [task(d,early,late,exclude) for d in TASKS]
        top = [task(d,gate(early),gate(late),exclude) for d in TASKS]
        row = {}
        for key in ("accepted","listed"):
            row[key] = sum(s[key] for s,_ in top)
            row["below_"+key] = sum(s[key] for s,_ in full)-row[key]
        for label in ("base","fusion"):
            stats = {k:np.mean([s[label][k] for s,_ in top]) for k in
                     ("baseline","score","gain","recurring","unfamiliar","changed_pct")}
            diffs = [t[label][0]-f[label][0] for (_,t),(_,f) in zip(top,full,strict=True)]
            stats.update(ci=paired([g[label][0] for _,g in top]),
                         vs_flash=np.mean([v.mean() for v in diffs]),vs_flash_ci=paired(diffs))
            row[label] = stats
        report["remaining" if exclude else "all"] = row
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    print(result)
    if args.check:
        assert result==read(OUT/"rank_gate.json")
    else:
        save(OUT/"rank_gate.json",result)
