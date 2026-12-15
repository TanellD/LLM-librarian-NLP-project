"""Build local E5 title-history transfer data with the frozen MiniLM reviewer."""
import reserved_inference as e
from index_memory import ROOT, DEST, np, save, read
from librarian.dataset import DOMAINS


def build():
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    hashes = read(ROOT/"results/reserved-e5-v1/summary.json")["inputs"]
    for d in DOMAINS:
        path = ROOT/f"data/bright-study/{d}/evaluation.json"
        cache = e.CACHE/(d+".npz")
        vector = ROOT/f"artifacts/bright-vectors/e5-{d}-documents.npy"
        assert [e.sha(p) for p in (path,cache,vector)]==[hashes[d][k] for k in ("data","predictions","documents")]
        z = np.load(cache,allow_pickle=False)
        qs = read(path)
        n = len(qs)
        assert [q["id"] for q in qs]==z["ids"][:n].tolist()
        db = np.load(vector,mmap_mode="r")
        docs = read(ROOT/"data/bright-encoding/ids.json")[d+"-documents"]
        lookup = {k:i for i,k in enumerate(docs)}
        titles,bodies = zip(*(q["query"].strip().split("\n",1) for q in qs))
        keys = e.encode(titles,192)
        selected = [int(p[v.argmax()]) if v.max()>0 else None for p,v in zip(z["candidates"],z["logits"])]
        touched = sorted(set(selected)-{None})
        vectors = np.vstack([keys,db[touched]]).astype(float)
        info = dict(keys=[d+":"+q["id"] for q in qs],selected=selected,spans=[[] for _ in qs],
                    touched=touched,gram=(vectors@vectors.T).round(10).tolist(),
                    positives=[[lookup.get(x,-1-j) for j,x in enumerate(q["gold_ids"])] for q in qs])
        for track,queries in [("full",[q["query"].strip() for q in qs]),("body",bodies)]:
            probes = e.encode(queries,512)
            scores = probes@db.T
            rankings,values,excluded = [],[],[]
            for q,v in zip(qs,scores):
                blocked = [lookup[x] for x in q["excluded_ids"] if x in lookup]
                v[blocked] = -np.inf
                order = np.argsort(-v,kind="stable")[:100+n//2]
                rankings.append(order.tolist())
                values.append(v[order].round(9).astype(float).tolist())
                excluded.append(sorted(set(touched)&set(blocked)))
            assert np.array_equal(np.array(rankings)[:,:10],z[track+"_rank"][:n,:10])
            info[track] = dict(rankings=rankings,values=values,excluded=excluded,
                               similarities=(probes@vectors.T).round(10).tolist(),
                               match=z[track+"_sim"].round(9).astype(float).tolist())
            print(d,track,flush=True)
        save(DEST/("transfer-"+d+".json"),info)


if __name__=="__main__":
    build()
