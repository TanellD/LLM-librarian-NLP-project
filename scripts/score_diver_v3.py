"""Paired conditional replay on six fixed questions within the full biology histories."""
from diver_v3_worker import DOMAIN, MODELS, pilot, combine
from pipeline import ROOT, read, save, TARGET, setup, metrics, np
from librarian.memory import promote

DEST = ROOT/"results/diver-v3-pilot"


def score(record):
    rows,known,choices,selected = setup(DOMAIN,"reasoning")
    keys = [r["key"].split(":")[1] for r in rows]
    meta = record["meta"]
    assert meta["keys"]==pilot(keys)
    assert {k:tuple(v) for k,v in meta["models"].items()}==MODELS
    hashes = read(TARGET/f"{DOMAIN}.json")["hashes"]
    for stage,count in (("expand1",6),("expand2",6),("point",600),("group",180)):
        stats = record[stage+"-stats"]
        assert stats["n"]==count and stats["invalid"]==0
    for name in ("examples","documents"):
        assert meta[name]==hashes[f"{DOMAIN}-{name}.parquet"]
    out = {}
    for n,k in enumerate(meta["keys"]):
        i = keys.index(k)
        pool = record["hybrid"][n]["pool"]
        assert len(set(pool))==len(pool)==100 and all(0<=p<57359 for p in pool)
        scores = [record["hybrid"][n]["scores"],record["point"][n],record["group"][n]]
        assert np.shape(scores)==(3,100) and np.isfinite(scores).all()
        assert np.min(scores)>=0 and np.max(scores)<=1.000001
        for arm,order in dict(hybrid=list(range(100)),**combine(*scores)).items():
            base = [pool[j] for j in order]
            gold = rows[i]["gold"]
            before = metrics(base,gold)
            after = [promote(base,selected[j]) if j>=0 else base for j in choices[:,i]]
            changed = np.array([b!=base for b in after])
            values = np.array([metrics(b,gold) for b in after])
            rec = known[:,i]
            assert rec.any() and (~rec).any()
            mean = .5*(values[rec].mean(0)+values[~rec].mean(0))
            out.setdefault(arm,[]).append(dict(key=k,base=before[0],score=mean[0],
                hit2=before[2],new_hit2=mean[2],changed=.5*(changed[rec].mean()+changed[~rec].mean())))
    return {a:dict(questions=rr,**{k:np.mean([r[k] for r in rr]) for k in rr[0] if k!="key"}) for a,rr in out.items()}


if __name__=="__main__":
    import sys
    result = score(read(DEST/"run.json"))
    if "--check" in sys.argv:
        assert result==read(DEST/"summary.json")
    else:
        save(DEST/"summary.json",result)
    for name,item in result.items():
        print(name,{k:round(v,4) for k,v in item.items() if k!="questions"})
    if "--cost" in sys.argv:
        from pipeline import TASKS
        record = read(DEST/"run.json")
        seconds = sum(record[k+"-stats"]["seconds"] for k in ("point","group"))/6
        total = eligible = 0
        for d in TASKS:
            rows,_,matches,feedback = setup(d,"reasoning")
            total += len(rows)
            eligible += sum(any(j>=0 and feedback[j] is not None for j in np.unique(col))
                            for col in matches.T)
        for count in (total,eligible):
            hours = count*seconds/3600
            print(count,round(hours,2),"reranker hours",round(hours*5.29,2),"GPU USD")
