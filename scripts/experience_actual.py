"""Evaluate one to ten actual assessments of the same fixed public candidate sets."""
from collections import defaultdict
from experience import (OUT,RUN,ROOT,TASKS,DEST,STEPS,apply,aggregate,metric,events,paired,
                        setup,read,save,np,rounded,json)
from score_flash_diver import indices


def load_votes():
    source = read(ROOT/"results/flash-diver-pilot/votes.json")
    new = read(OUT/"flash.json")
    assert source["model"]==new["model"]=="deepseek-v4.1-flash"
    by = {v["key"]:[v["choice"]] for v in source["votes"]}
    assert len(by)==120 and len(new["votes"])==1080
    assert len({v["sha"] for v in new["votes"]})==1080
    for v in new["votes"]:
        chain = by[v["key"]]
        assert len(chain)+1==v["review"] and type(v["choice"]) is int and 0<=v["choice"]<=20
        chain.append(v["choice"])
    assert all(len(x)==10 for x in by.values())
    return by


def run(export=None):
    by = load_votes()
    blocked = read(OUT/"exclusions.json")
    groups = defaultdict(list)
    counts = defaultdict(lambda:np.zeros(2,int))
    consistency = []
    for d in TASKS:
        rows,known,choices,_ = setup(d,"reasoning")
        archive = read(DEST/f"{d}.json")["abbreviated"]
        ids = indices(d,archive["keys"])
        h = archive["top20"]
        keys = [r["key"] for r in rows]
        bank = np.zeros((len(rows),10),int)
        for i in ids:
            bank[i] = by[keys[i]]
            consistency.append(len(set(by[keys[i]])))
        # Only the 120 fixed probes, within the original full-size historical memories.
        # Suppress matches to unreviewed sources at every step, including S1.
        edges = list(events(known,choices))
        for k in STEPS:
            if k:
                top,agreed = aggregate(bank[:,:k])
                methods = dict(promote=top,inject=top,majority=agreed)
            else:
                methods = dict(base=np.zeros(len(rows),int))
            for method,sel in methods.items():
                key = f"{k}/{method}"
                for i in ids:
                    rank = sel[i]
                    if rank:
                        counts[key] += [1,int(h[i][rank-1] in rows[i]["gold"])]
                values = np.zeros((len(rows),6))
                for i,j,w in edges:
                    if i not in ids:
                        continue
                    b = rows[i]["pool"]
                    doc = h[j][sel[j]-1] if j>=0 and sel[j] else None
                    pool = apply(method,b,b,h[j],doc,blocked.get(keys[i],[]))
                    cond = known[:,i]
                    mask = choices[:,i]==j
                    mass = .5*((mask&cond).sum()/cond.sum()+(mask&~cond).sum()/(~cond).sum())
                    values[i] += mass*np.array(metric(pool,rows[i]["gold"])+[100*(pool!=b)])
                    if export:
                        print(json.dumps(dict(q=keys[i],matched=keys[j] if j>=0 else None,
                            mass=mass,reviews=k,method=method,selected=doc,documents=pool)),file=export)
                groups[key].append(values[ids])
    report = {}
    for key,arr in groups.items():
        a = np.array(arr)
        m = a.mean((0,1))
        diff = (a-np.array(groups["0/base"]))[:,:,0]
        vs_first = (a-np.array(groups["1/promote"]))[:,:,0]
        report[key] = dict(ndcg=m[0],hit2=m[1],mrr10=m[2],recall10=m[3],recall100=m[4],
                          changed=m[5],gain=diff.mean(),ci=paired(diff),
                          vs_one=vs_first.mean(),vs_one_ci=paired(vs_first),
                          accepted=int(counts[key][0]),listed=int(counts[key][1]))
    votes = np.array(list(by.values()))
    return rounded(dict(stable=consistency.count(1),distinct=float(np.mean(consistency)),
             agree_first=float(np.mean(votes[:,1:]==votes[:,:1])),results=report))


if __name__=="__main__":
    import sys
    if "--check" in sys.argv:
        assert run()==read(OUT/"actual.json")
    else:
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/"actual.jsonl").open("w") as f:
            report = run(f)
        save(OUT/"actual.json",report)
        for k,v in report["results"].items():
            print(k,round(v["gain"],3),v["accepted"],v["listed"])
