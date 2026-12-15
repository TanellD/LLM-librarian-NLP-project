"""Extract only exclusions affecting a possible historical match, using verified parquet IDs."""
from pipeline import TARGET, TASKS, OUT, read, save, setup, DEST
from paired12 import sha, CACHE
import pyarrow.parquet as pq

if __name__=="__main__":
    result = {}
    for d in TASKS:
        mat = read(TARGET/f"{d}.json")
        paths = [CACHE/f"{d}-{s}.parquet" for s in ("examples","documents")]
        assert all(sha(p)==mat["hashes"][p.name] for p in paths)
        qs = pq.read_table(paths[0],columns=["id","excluded_ids"]).to_pylist()
        docs = pq.read_table(paths[1],columns=["id"])["id"].to_pylist()
        rows,_,choices,_ = setup(d,"reasoning")
        history = read(DEST/f"{d}.json")["abbreviated"]["top20"]
        for i,(q,r) in enumerate(zip(qs,rows,strict=True)):
            assert r["key"]==d+":"+q["id"]
            excluded = set(q["excluded_ids"])-{"N/A"}
            assert all(docs[x] not in excluded for x in r["pool"])
            blocked = {x for j in set(choices[:,i]) if j>=0 for x in history[j] if docs[x] in excluded}
            if blocked:
                result[r["key"]] = sorted(blocked)
    save(OUT.parent/"experience-v1/exclusions.json",result)
    print(len(result),"questions with blocked historical passages")
