"""Which historical lists supply missing positives? Frozen, paired and offline."""
from collections import defaultdict
from experience import ROOT, TARGET, DEST, TASKS, STEPS, setup, events, read, save, np, paired, rounded
from pipeline import ndcg

OUT = ROOT/"results/discovery-v1"
FIELDS = ("attempt","listed","new_hit","lost_hit","recall_gain","front_gain","recurring_recall","unfamiliar_recall")


def inputs(d,arm):
    rows,known,choices,flash = setup(d,arm)
    a = read(DEST/f"{d}.json")
    def index(label):
        if not a.get(label):
            return {}
        return dict(zip(a[label]["keys"],a[label]["top20"],strict=True))
    short,other = index("abbreviated"),index("reworded")
    old = read(TARGET/f"{d}.json")["rows"]
    by_id = {r["key"]:i for i,r in enumerate(old)}
    enc = read(ROOT/f"results/encounters-v1/{d}.json")
    static = read(ROOT/f"results/history20-v1/{d}.json")
    assert enc["keys"]==list(by_id) and len(static)==len(old)
    sources = []
    for r,x in zip(rows,flash,strict=True):
        k = r["key"].split(":",1)[1]
        i = by_id[k]
        assert static[i][:3]==old[i]["candidates"]
        source = dict(short=short[k],flash=x,static=static[i],gold=set(r["gold"]))
        if arm=="original":
            source["other"] = other[k]
        else:
            trials = []
            used = set()
            for ref in [-1]+enc["refs"][i]:
                passage = old[i]["candidates"] if ref==-1 else enc["pools"][ref]
                scores = old[i]["logits"] if ref==-1 else enc["logits"][ref]
                trials.append([] if ref in used else list(zip(passage,scores,strict=True)))
                used.add(ref)
            assert len(trials)==10
            source["trials"] = trials
        sources.append(source)
    return rows,list(events(known,choices)),sources


def lists(source):
    yield "dense",source["short"],{}
    if "other" in source:
        yield "reworded",source["other"],{}
        yield "both",list(dict.fromkeys(source["short"]+source["other"])),{}
        return
    logits = defaultdict(list)
    for k,trial in enumerate(source["trials"],1):
        for doc,score in trial:
            logits[doc].append(score)
        if k in STEPS:
            yield f"varied{k}",list(logits),{x:tuple(v) for x,v in logits.items()}
            if 3*k<=20:
                yield f"static{3*k}",source["static"][:3*k],{}
                yield f"deep{3*k}",list(dict.fromkeys(source["short"]+source["static"][:3*k])),{}
            yield f"union{k}",list(dict.fromkeys(source["short"]+list(logits))),{}


def extract_exclusions():
    import pyarrow.parquet as pq
    from paired12 import CACHE,sha
    result = {}
    for d in TASKS:
        meta = read(TARGET/f"{d}.json")
        paths = [CACHE/f"{d}-{s}.parquet" for s in ("examples","documents")]
        assert all(sha(p)==meta["hashes"][p.name] for p in paths)
        q = {d+":"+r["id"]:set(r["excluded_ids"])-{"N/A"} for r in
             pq.read_table(paths[0],columns=["id","excluded_ids"]).to_pylist()}
        if not any(q.values()):
            continue
        docs = pq.read_table(paths[1],columns=["id"])["id"].to_pylist()
        rows,edges,sources = inputs(d,"reasoning")
        blocked = defaultdict(set)
        for i,j,_ in edges:
            if j<0:
                continue
            key = rows[i]["key"]
            assert all(docs[x] not in q[key] for x in rows[i]["pool"])
            for _,seq,_ in lists(sources[j]):
                blocked[key].update(x for x in seq if docs[x] in q[key])
        result.update({k:sorted(v) for k,v in blocked.items() if v})
    save(OUT/"blocked.json",result)


def select(name,seq,support,source,denied):
    eligible = [x for x in seq if x not in denied]
    yield "oracle",next((x for x in eligible if x in source["gold"]),None)
    if name=="dense":
        yield "flash",source["flash"] if source["flash"] in eligible else None
    if support:
        for label,count in (("mini",1),("repeat",2)):
            permitted = [x for x in eligible if sum(v>0 for v in support[x])>=count]
            yield label,max(permitted,key=lambda x:max(support[x]),default=None)


def effect(pool,gold,doc):
    if doc is None:
        return np.zeros(6)
    assert doc not in pool and len(pool)==100
    old = bool(gold.intersection(pool))
    tail = pool[:-1]+[doc]
    new = bool(gold.intersection(tail))
    delta = (int(doc in gold)-int(pool[-1] in gold))/max(1,len(gold))
    return np.array([100,100*(doc in gold),100*(new and not old),100*(old and not new),
                     100*delta,ndcg([doc]+pool[:-1],gold)-ndcg(pool,gold)])


def task(d,arm,blocked):
    rows,edges,sources = inputs(d,arm)
    n = len(rows)
    catalog = [list(lists(s)) for s in sources]
    coverage = defaultdict(lambda:np.zeros((n,5)))
    scores = defaultdict(lambda:np.zeros((n,len(FIELDS))))
    for i,r in enumerate(rows):
        pool,gold = set(r["pool"]),set(r["gold"])
        missed = not pool.intersection(gold)
        for name,seq,_ in catalog[i]:
            new = (gold & set(seq))-pool-set(blocked.get(r["key"],[]))
            coverage[name][i] = [len(seq),len(new),bool(new),missed and bool(new),missed]
    for i,j,w in edges:
        if j<0:
            continue
        r = rows[i]
        pool,gold = r["pool"],set(r["gold"])
        denied = set(pool).union(blocked.get(r["key"],[]))
        for name,seq,support in catalog[j]:
            for method,doc in select(name,seq,support,sources[j],denied):
                v = effect(pool,gold,doc)
                scores[name+"/"+method][i] += n*np.r_[w.mean()*v,w*v[4]]
    cases = []
    if arm=="reasoning":
        for i,r in enumerate(rows):
            new = set(r["gold"])-set(r["pool"])-set(blocked.get(r["key"],[]))
            found = {name:sorted(new.intersection(seq)) for name,seq,_ in catalog[i]
                     if name in ("dense","static15","varied5","varied10") and new.intersection(seq)}
            if found:
                cases.append(dict(key=r["key"],missed=not set(r["gold"]).intersection(r["pool"]),
                                  matched_mass=sum(w.mean() for a,b,w in edges if a==b==i),
                                  documents=found))
    return coverage,scores,cases


def report(domains,arm,blocked):
    data = {d:task(d,arm,blocked) for d in domains}
    counts = {}
    effects = {}
    for name in data[domains[0]][0]:
        v = np.vstack([cov[name] for cov,_,_ in data.values()])
        counts[name] = dict(zip(("slots","new_docs","issues","rescuable","missed"),map(int,v.sum(0))))
    for key in data[domains[0]][1]:
        arrays = [s[key] for _,s,_ in data.values()]
        m = np.mean([x.mean(0) for x in arrays],0)
        effects[key] = dict(zip(FIELDS,m))
        if key.split("/")[0] in ("static15","varied5","dense","union5","both","varied10","union10"):
            for k in (4,5):
                effects[key][FIELDS[k]+"_ci"] = paired([a[:,k] for a in arrays])
    comparisons = [("varied5","static15"),("union5","dense"),("union10","dense")] if arm=="reasoning" else [("both","dense")]
    if arm=="reasoning":
        comparisons.extend([("union5","deep15"),("deep15","dense")])
    contrasts = {}
    for a,b in comparisons:
        diff = [s[a+"/oracle"][:,4]-s[b+"/oracle"][:,4] for _,s,_ in data.values()]
        raw = [100*(c[a][:,2]-c[b][:,2]) for c,_,_ in data.values()]
        contrasts[f"{a}-{b}"] = dict(recall=np.mean([x.mean() for x in diff]),ci=paired(diff),
                                      coverage=np.mean([x.mean() for x in raw]),coverage_ci=paired(raw))
    return dict(n=sum(len(next(iter(c.values()))) for c,_,_ in data.values()),coverage=counts,
                effects=effects,contrasts=contrasts,
                cases=[case for _,_,cases in data.values() for case in cases],
                tasks={d:{k:int(v[:,2].sum()) for k,v in c.items()} for d,(c,_,_) in data.items()})


if __name__=="__main__":
    import sys
    if "--prepare" in sys.argv:
        extract_exclusions()
    denied = read(OUT/"blocked.json")
    result = rounded(dict(full=report(TASKS,"reasoning",denied),development=report(TASKS[:3],"original",denied)))
    if "--check" in sys.argv:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    print(result["full"]["contrasts"])
