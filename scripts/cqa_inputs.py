"""One-time local retrieval. Export only document IDs, ranks and scores."""
import csv
import json
import sys
from collections import defaultdict
import numpy as np
from cqa_download import DOMAINS, DATA, HELD_OUT
from bright12_inputs import lexical, pq, e

OUT = e.ROOT/"results/cqa"


def eligible_pools(ids, pools, cutoffs, limit):
    """Discard masked -inf tail entries when fewer than limit posts predate a query."""
    return [[i for i in row[:limit] if ids[i] < cutoff]
            for row, cutoff in zip(pools, cutoffs, strict=True)]


def inputs(d):
    folder = DATA/d
    links = defaultdict(set)
    with (folder/"test.tsv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            q,doc = int(row["query-id"]),int(row["corpus-id"])
            assert int(row["score"])==1
            if doc<q:
                links[q].add(doc)
    queries = {int(x["_id"]):x["text"].strip() for x in
               pq.read_table(folder/"queries.parquet").to_pylist()}
    corpus = {int(x["_id"]):(x["title"].strip(),x["text"]) for x in
              pq.read_table(folder/"corpus.parquet").to_pylist()}
    probe = sorted(q for q,g in links.items() if len(g)>=2)
    earlier = [sorted(links[q])[1] for q in probe]
    titles = [corpus.pop(k)[0] for k in earlier]
    texts = [queries[q] for q in probe]
    gold = [sorted(links[q]-{k}) for q,k in zip(probe,earlier)]
    assert all(g and set(g)<=corpus.keys() for g in gold)
    ids = np.array(list(corpus))
    docs = [title+"\n"+body for title,body in corpus.values()]
    n = len(probe)
    print(d,n,"BM25",flush=True)
    # ID filtering restricts candidates. BM25 statistics use the static index.
    pools = lexical(texts+titles,docs,(ids>=q for q in probe+earlier),depth=100)
    raw = eligible_pools(ids, pools[:n], probe, 100)
    old = eligible_pools(ids, pools[n:], earlier, 20)
    assert all(max(ids[p])<q for p,q in zip(raw+old,probe+earlier))
    print(d,"E5",flush=True)
    vectors = e.encode(texts+titles,192)
    sim = vectors[:n]@vectors[n:].T
    indices = sorted({i for row in raw for i in row})
    passages = ["passage: "+corpus[ids[i]][0] for i in indices]
    embeddings = {}
    with e.torch.inference_mode():
        for start in range(0,len(indices),48):
            tok = e.tokenizer(passages[start:start+48],padding=True,truncation=True,
                              max_length=192,return_tensors="pt")
            states = e.encoder(**tok).last_hidden_state
            vec = (states*tok.attention_mask.unsqueeze(-1)).sum(1)
            embeddings.update(zip(indices[start:start+48],e.torch.nn.functional.normalize(vec).numpy()))
    cosines = [(np.stack([embeddings[k] for k in p])@v).tolist() for p,v in zip(raw,vectors[:n])]
    print(d,"MiniLM",flush=True)
    pairs = [(i,j,titles[i],docs[k]) for i,p in enumerate(old) for j,k in enumerate(p)]
    pairs.sort(key=lambda r:len(r[3]))
    logits = [[None] * len(pool) for pool in old]
    with e.torch.inference_mode():
        for start in range(0,len(pairs),12):
            batch = pairs[start:start+12]
            tok = e.mini_tokenizer([(q,x) for _,_,q,x in batch],padding=True,truncation=True,
                                   max_length=192,return_tensors="pt")
            for (i,j,_,_),v in zip(batch,e.verifier(**tok).logits.flatten().tolist(),strict=True):
                logits[i][j] = v
    assert all(all(x is not None for x in row) for row in logits)
    norm = lambda s:" ".join(s.lower().split())
    exact = [[j for j,t in enumerate(titles) if norm(q)==norm(t)] for q in texts]
    return dict(hashes={p.name:e.sha(p) for p in sorted(folder.iterdir()) if p.suffix in (".tsv",".parquet")},
                probes=probe,earlier=earlier,gold=gold,raw=[ids[row].tolist() for row in raw],
                old=[ids[row].tolist() for row in old], cosine=cosines,sim=sim.tolist(),
                exact=exact,logits=logits)


if __name__=="__main__":
    held_out = "--holdout" in sys.argv
    dst = e.ROOT / "runs/cqa-holdout/base" if held_out else OUT
    dst.mkdir(exist_ok=True, parents=True)
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    e.mini_tokenizer = e.AutoTokenizer.from_pretrained(e.MINI,local_files_only=True)
    e.verifier = e.AutoModelForSequenceClassification.from_pretrained(e.MINI,local_files_only=True).eval()
    for d in (HELD_OUT if held_out else DOMAINS):
        path = dst/f"{d}.json"
        if not path.exists():
            path.write_bytes((json.dumps(inputs(d),allow_nan=False,separators=(",",":"))+"\n").encode())
            print(d,"saved",flush=True)
