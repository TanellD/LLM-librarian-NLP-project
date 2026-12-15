"""Freeze sufficient inner products for offline, full-corpus key updates."""
import hashlib
import re
import numpy as np
import reserved_inference as e
from score_diver import ROOT,SOURCE,load,read,save

DEST = ROOT/"results/index-memory-v1"


@e.torch.inference_mode()
def encode(texts,cfg,tok,model):
    vectors = []
    for i in range(0,len(texts),8):
        batch = tok([cfg["query_prefix"]+s for s in texts[i:i+8]],truncation=True,
                    max_length=512,padding=True,return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        z = (hidden*batch.attention_mask.unsqueeze(-1)).sum(1) if cfg["key"]=="e5" else hidden[:,0]
        vectors.append(e.torch.nn.functional.normalize(z).numpy())
    return np.concatenate(vectors)


def units(text):
    pieces = re.split(r"(?<=[.!?])\s+|\n+",text.strip(),maxsplit=1)
    return [s.strip() for s in pieces if s.strip()]


def build():
    e.torch.set_num_threads(4)
    ids = read(ROOT/"data/bright-encoding/ids.json")
    inputs = load(SOURCE)
    earlier = read(SOURCE/"workload.json")["earlier_requests"]
    cards = [read(p) for p in sorted((ROOT/"runs/librarian-card-v1").glob("*.json"))]
    assert all(r["reported"]=="deepseek-v4.1-flash" and r["status"]==200 for r in cards)
    expansions = {r["key"]:units(r["content"]) for r in cards}
    assert len(cards)==77 and expansions.keys()==earlier.keys()
    for cfg in read(ROOT/"data/bright-encoding/manifest.json")["config"]["models"]:
        name = cfg["key"]
        path = ROOT/"models"/("models--"+cfg["model"].replace("/","--"))/"snapshots"/cfg["revision"]
        tok = e.AutoTokenizer.from_pretrained(path,local_files_only=True)
        model = e.AutoModel.from_pretrained(path,local_files_only=True).eval()
        for d,(block,_,_) in inputs.items():
            rows = block["queries"]
            keys = [r["key"] for r in rows]
            assert keys==[d+":"+k for k in ids[d+"-queries"]]
            docs = ids[d+"-documents"]
            assert docs==[r["id"] for r in read(ROOT/f"data/bright-study/{d}/documents.json")]
            index = {k:i for i,k in enumerate(docs)}
            questions = read(ROOT/f"data/bright-study/{d}/development.json")
            assert keys==[d+":"+q["id"] for q in questions]
            base = ROOT/"artifacts/bright-vectors"
            files = [base/f"{name}-{d}-{kind}.npy" for kind in ("queries","documents")]
            probes,db = [np.load(p,mmap_mode="r") for p in files]
            assert len(db)==len(docs) and len(probes)==len(rows)
            assert e.sha(files[1])==read(ROOT/f"results/dense-history-v1/{name}-{d}.json")["vector_hash"]
            texts = [earlier[k] for k in keys]
            spans = []
            for k in keys:
                spans.append(list(range(len(texts),len(texts)+len(expansions[k]))))
                texts.extend(expansions[k])
            memory = encode(texts,cfg,tok,model)
            touched = sorted({doc for r in rows for doc in [r["resolved"],*r["generated"][:3]]})
            vectors = np.vstack([memory,db[touched]]).astype(float)
            assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4)
            scores = probes@db.T
            excluded,rankings,values = [],[],[]
            for q,v in zip(questions,scores,strict=True):
                blocked = [index[k] for k in q["excluded_ids"] if k in index]
                v[blocked] = -np.inf
                order = np.argsort(-v,kind="stable")[:120]
                assert np.isfinite(v[order]).all()
                rankings.append(order.tolist())
                values.append(v[order].tolist())
                excluded.append(sorted(set(blocked)&set(touched)))
            record = dict(keys=keys,model=cfg,hashes=[e.sha(p) for p in files],docs=len(docs),
                          query_digest=hashlib.sha256(e.json.dumps(texts).encode()).hexdigest(),
                          spans=spans,touched=touched,rankings=rankings,values=values,
                          excluded=excluded,gram=(vectors@vectors.T).tolist(),
                          similarities=(probes@vectors.T).tolist())
            save(DEST/f"{name}-{d}.json",record)
            print(name,d,len(touched),len(texts),flush=True)
        del model


if __name__=="__main__":
    build()
