"""Local CPU E5 inference for question expansion and historical document enrichment."""
import argparse
import json
import numpy as np
import reserved_inference as e
from score_interventions import OUT, OUTSIDE, DOMAINS, ROOT, read, load_domain
from librarian.dataset import histories
from librarian.memory import match


@e.torch.inference_mode()
def passages(texts):
    vectors = []
    for start in range(0,len(texts),8):
        x = e.tokenizer(["passage: "+s for s in texts[start:start+8]],padding=True,
                        truncation=True,max_length=512,return_tensors="pt")
        hidden = e.encoder(**x).last_hidden_state
        pooled = (hidden*x.attention_mask.unsqueeze(-1)).sum(1)/x.attention_mask.sum(1,keepdim=True)
        vectors.extend(e.torch.nn.functional.normalize(pooled).numpy())
    return np.stack(vectors)


def rank(vectors,db,blocked,depth):
    result = []
    for start in range(0,len(vectors),32):
        matrix = vectors[start:start+32]@db.T
        for i,v in enumerate(matrix,start):
            v[blocked[i]] = -np.inf
            order = np.argsort(-v,kind="stable")[:depth]
            assert np.isfinite(v[order]).all()
            result.append((order.tolist(),v[order].tolist()))
    return result


def infer(d,stage):
    path = ROOT/"data/bright-study"/d
    docs = read(path/"documents.json")
    assert [r["id"] for r in docs]==read(ROOT/"data/bright-encoding/ids.json")[d+"-documents"]
    rows,_,_,_ = load_domain(d,"evaluation")
    cache = np.load(e.CACHE/(d+".npz"),allow_pickle=False)
    location = ROOT/f"artifacts/bright-vectors/e5-{d}-documents.npy"
    assert str(cache["vector_hash"])==e.sha(location)
    db = np.load(location,mmap_mode="r")
    full = [r["query"].strip() for r in read(path/"evaluation.json")]
    titles,bodies = zip(*(q.split("\n",1) for q in full))
    n = len(rows)
    assert [r["key"] for r in rows]==[d+":"+x for x in cache["ids"][:n]]
    metadata = read(OUTSIDE/(d+".json"))
    blocked = [metadata[r["key"]]["excluded"] for r in rows]
    accepted = {i:r["accepted"] for i,r in enumerate(rows) if r["accepted"] is not None}
    assert len(set(accepted.values()))==len(accepted)
    local = ROOT/"runs/interventions-v1"
    local.mkdir(exist_ok=True,parents=True)
    if stage==3:
        content = [docs[x]["content"] for x in accepted.values()]
        new = passages([titles[j]+"\n"+s for j,s in zip(accepted,content)])
        control = passages([" ".join(s.split()[:len(titles[j].split())])+"\n"+s
                            for j,s in zip(accepted,content)])
    results = {}
    for track,texts in (("full",full),("body",bodies)):
        tmp = local/f"{track}-{d}.npy"
        if stage==2:
            # Restore the exact original length-sorted batches for the full track.
            extra = [q["query"].strip() for q in read(path/"development.json")] if track=="full" else []
            all_vectors = e.encode(list(texts)+extra,512)
            vectors = all_vectors[:n]
            np.save(tmp,vectors)
            base = rank(all_vectors,db,blocked+[[] for _ in extra],100+len(accepted))[:n]
            expected = cache[track+"_rank"][:n]
            assert [v[:100] for v,s in base]==expected.tolist()
            choices = match(cache[track+"_sim"],histories(rows,d))
            jobs,queries,excluded = [],[],[]
            for i in range(n):
                for j in sorted(set(choices[:,i]) & accepted.keys()):
                    if accepted[j] in blocked[i]:
                        continue
                    for kind,doc in (("memory",accepted[j]),("leader",base[i][0][0])):
                        queries.append(3*vectors[i]+db[doc])
                        excluded.append(blocked[i])
                        jobs.append(f"{i}/{j}/{kind}")
            # Dividing by the feedback vector norm or four leaves order unchanged.
            orders = rank(np.stack(queries),db,excluded,100)
            results[track] = dict(base=base,choices=choices.tolist(),
                                  expanded={k:o for k,(o,_) in zip(jobs,orders)})
        else:
            vectors = np.load(tmp,allow_pickle=False)
            results[track] = dict(title=(vectors@new.T).tolist(),excerpt=(vectors@control.T).tolist())
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/f"stage{stage}-{d}.json").write_bytes(
        (json.dumps(results,separators=(",",":"),allow_nan=False)+"\n").encode())
    print(d,stage,len(accepted),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,choices=[2,3],required=True)
    args = parser.parse_args()
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    for d in DOMAINS:
        infer(d,args.stage)
