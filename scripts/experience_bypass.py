"""Isolate the value of the raw ranker, the skip decision and the Flash passage."""
from experience import TASKS, OUT, events, setup, metric, apply, np, paired, read, rounded, save
from collections import defaultdict


def run():
    effects = defaultdict(list)
    for d in TASKS[:3]:
        rows,known,matches,selected = setup(d,"group")
        raw = setup(d,"original")[0]
        n = len(rows)
        values = defaultdict(lambda:np.zeros(n))
        for i,j,w in events(known,matches):
            r = rows[i]
            assert raw[i]["key"]==r["key"]
            before = metric(r["pool"],r["gold"])[0]
            cheap = metric(raw[i]["pool"],r["gold"])[0]
            mass = n*w.mean()
            values["baseline"][i] += mass*before
            values["always_raw"][i] += mass*cheap
            skip = j>=0 and selected[j] is not None
            values["skip"][i] += mass*skip
            values["skip_raw"][i] += mass*(cheap if skip else before)
            after = before
            if skip:
                rank = apply("route",r["pool"],raw[i]["pool"],[],selected[j],[])
                after = metric(rank,r["gold"])[0]
            values["route"][i] += mass*after
            values["hurt"][i] += mass*(after<before)
            values["improved"][i] += mass*(after>before)
        rate = values["skip"].mean()
        values["random_skip_raw"] = (1-rate)*values["baseline"]+rate*values["always_raw"]
        for label,v in values.items():
            effects[label].append(v)
    out = {k:np.mean([a.mean() for a in vectors]) for k,vectors in effects.items()}
    for label in ["baseline","skip_raw","always_raw","random_skip_raw"]:
        diff = [a-b for a,b in zip(effects["route"],effects[label],strict=True)]
        out["vs_"+label] = dict(gain=np.mean([x.mean() for x in diff]),ci=paired(diff))
    ref = read(OUT/"summary.json")["group"]["results"]["flash/1/route"]
    np.testing.assert_allclose([out["route"],out["skip"]*100],[ref["ndcg"],ref["bypass"]])
    return rounded(out)


if __name__=="__main__":
    import sys
    result = run()
    if "--check" in sys.argv:
        assert result==read(OUT/"bypass.json")
    else:
        save(OUT/"bypass.json",result)
    print(result)
