"""Rebuild abbreviated BM25 candidates, preserving the original prefix."""
import pyarrow.parquet as pq
from bright12_inputs import lexical, e
from score_bright12 import ROOT, TASKS, CACHE, TARGET, abbreviate, read, save

OUT = ROOT/"results/history20-v1"


def inputs(d,full=False):
    source = read(TARGET/(d+".json"))
    files = [CACHE/f"{d}-{name}.parquet" for name in ("examples","documents")]
    for path in files:
        assert e.sha(path)==source["hashes"][path.name]
    qs = pq.read_table(files[0],columns=["id","query","excluded_ids"]).to_pylist()
    docs = pq.read_table(files[1],columns=["id","content"])
    index = {key:i for i,key in enumerate(docs["id"].to_pylist())}
    assert [q["id"] for q in qs]==[r["key"] for r in source["rows"]]
    blocked = [[index[x] for x in q["excluded_ids"] if x in index] for q in qs]
    return [q["query"].strip() if full else abbreviate(q["query"]) for q in qs],docs["content"].to_pylist(),blocked


if __name__=="__main__":
    import sys
    import numpy as np
    from score_diver import CACHED, REV
    full = "--full" in sys.argv
    if full:
        e.torch.set_num_threads(4)
        e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
        e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    OUT.mkdir(exist_ok=True)
    for d in TASKS:
        queries,docs,blocked = inputs(d,full)
        pools = lexical(queries,docs,blocked,depth=20)
        rows = read(TARGET/(d+".json"))["rows"]
        if full:
            vectors = e.encode(queries,192)
            record = dict(bm25=pools,similarities=(vectors@vectors.T).tolist())
            if d in TASKS[:3]:
                meta = read(CACHED/(d+".json"))
                path = CACHED/(d+".npz")
                assert meta["revision"]==REV and e.sha(path)==meta["sha256"]
                for kind in ("documents","examples"):
                    assert meta[kind]==e.sha(CACHE/f"{d}-{kind}.parquet")
                with np.load(path,allow_pickle=False) as data:
                    assert data["keys"].tolist()==[r["key"] for r in rows]
                    record["original"] = data["order"][:,:20].tolist()
            save(OUT/(d+"-full.json"),record)
            print(d,"full",flush=True)
            continue
        assert all(p[:3]==r["candidates"] for p,r in zip(pools,rows,strict=True))
        save(OUT/(d+".json"),pools)
        print(d,sum(bool(set(p)&set(r["gold"])) for p,r in zip(pools,rows)),flush=True)
