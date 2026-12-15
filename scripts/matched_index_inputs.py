"""Build full-corpus replay inputs on matched short requests for both question sets."""
import hashlib
import json
import numpy as np
import reserved_inference as e
from index_memory_inputs import encode
from score_bright12 import ROOT, TARGET, TASKS, read, save, abbreviate
from score_diver import SOURCE,load

DEST = ROOT/"results/matched-index-v1"


def build():
    e.torch.set_num_threads(4)
    ids = read(ROOT/"data/bright-encoding/ids.json")
    configs = read(ROOT/"data/bright-encoding/manifest.json")["config"]["models"]
    work = load(SOURCE)
    for cfg in configs:
        name = cfg["key"]
        path = ROOT/"models"/("models--"+cfg["model"].replace("/","--"))/"snapshots"/cfg["revision"]
        tok = e.AutoTokenizer.from_pretrained(path,local_files_only=True)
        model = e.AutoModel.from_pretrained(path,local_files_only=True).eval()
        for d in TASKS[:3]:
            source = read(TARGET/(d+".json"))["rows"]
            pos = {r["key"]:i for i,r in enumerate(source)}
            dbpath = ROOT/f"artifacts/bright-vectors/{name}-{d}-documents.npy"
            dense = read(ROOT/f"results/dense-history-v1/{name}-{d}.json")
            assert e.sha(dbpath)==dense["vector_hash"]
            db = np.load(dbpath,mmap_mode="r")
            docs = ids[d+"-documents"]
            assert docs==[r["id"] for r in read(ROOT/f"data/bright-study/{d}/documents.json")]
            index = {key:i for i,key in enumerate(docs)}
            exclusions = {d+":"+q["id"]:[index[k] for k in q["excluded_ids"] if k in index]
                          for split in ("development","evaluation")
                          for q in read(ROOT/f"data/bright-study/{d}/{split}.json")}
            save(DEST/f"excluded-{d}.json",exclusions)
            diver = read(ROOT/f"results/diver12-v1/{d}.json")["abbreviated"]
            assert diver["keys"]==[r["key"] for r in source]
            for split in ("development","evaluation"):
                dest = DEST/f"{name}-{split}-{d}.json"
                if dest.exists():
                    continue
                questions = read(ROOT/f"data/bright-study/{d}/{split}.json")
                keys = [d+":"+q["id"] for q in questions]
                if split=="development":
                    assert keys==[r["key"] for r in work[d][0]["queries"]]
                indices = [pos[q["id"]] for q in questions]
                full = [q["query"].strip() for q in questions]
                short = [abbreviate(t) for t in full]
                assert all(s!=" ".join(f.split()) for s,f in zip(short,full))
                vectors = encode(short,cfg,tok,model)
                cached = read(ROOT/f"results/index-memory-v1/{name}-{d}.json")
                if split=="development":
                    probes = np.load(ROOT/f"artifacts/bright-vectors/{name}-{d}-queries.npy")
                    assert keys==cached["keys"]
                else:
                    order = np.argsort(list(map(len,full)))
                    probes = encode([full[i] for i in order],cfg,tok,model)[np.argsort(order)]
                touched = sorted({j for i in indices for j in [*source[i]["candidates"],*diver["top20"][i][:3]]})
                allvec = np.vstack([vectors,db[touched]]).astype(float)
                assert np.allclose(np.linalg.norm(allvec,axis=1),1,atol=1e-4)
                scores = probes@db.T
                exclusions,rankings,values = [],[],[]
                for i,q,v in zip(indices,questions,scores,strict=True):
                    blocked = [index[x] for x in q["excluded_ids"] if x in index]
                    v[blocked] = -np.inf
                    rank = np.argsort(-v,kind="stable")[:100+len(keys)//2]
                    assert np.isfinite(v[rank]).all()
                    assert set(rank[:20])==set(dense["full"][i]),(name,d,q["id"])
                    rankings.append(rank.tolist())
                    values.append(v[rank].tolist())
                    exclusions.append(sorted(set(blocked)&set(touched)))
                # Gram products needed only for an updated key and its attached questions.
                n = len(keys)
                save(dest,dict(keys=keys,query_hash=hashlib.sha256(json.dumps(short).encode()).hexdigest(),
                     model=cfg["revision"],vector_hash=dense["vector_hash"],touched=touched,
                     rankings=rankings,values=values,excluded=exclusions,
                     gram_rows=(vectors.astype(float)@allvec.T).round(9).tolist(),
                     doc_norms=(allvec[n:]**2).sum(axis=1).tolist(),
                     similarities=(probes@allvec.T).round(9).tolist()))
                print(name,d,split,len(keys),len(touched),flush=True)
        del model


if __name__=="__main__":
    build()
