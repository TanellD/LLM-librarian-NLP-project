"""Frozen DIVER pool alignment and automatic historical search for twelve BRIGHT tasks."""
import json
import re
from collections import Counter
from array import array
import numpy as np
import pyarrow.parquet as pq
import reserved_inference as e
from score_bright12 import TASKS, TARGET, CACHE, abbreviate


def download(d):
    import requests
    root = "https://huggingface.co/datasets/"
    bright = root+"xlangai/BRIGHT/resolve/8c3fa985016abc6b0e914d82dd01950e0669c0b7/"
    pools = root+"SituatedEmbedding/BRIGHT-DIVER-4B-Top100-QRRanker/resolve/344555fe058139e6c04903cdb63869619ddb76f9/rerank_pool_diver/rewrite/"
    files = {f"{d}-{k}.parquet":bright+f"{k}/{d}-00000-of-00001.parquet" for k in ("examples","documents")}
    pool = d+"_emb_top100_orig_query.json"
    files[pool] = pools+pool
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest = TARGET/(d+".json")
    hashes = json.loads(manifest.read_bytes())["hashes"] if manifest.exists() else {}
    for name,url in files.items():
        path = CACHE/name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with requests.get(url,stream=True,timeout=120) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(262144):
                        f.write(chunk)
            if name in hashes and e.sha(tmp)!=hashes[name]:
                raise ValueError(name)
            tmp.replace(path)
        if name in hashes and e.sha(path)!=hashes[name]:
            raise ValueError(name)


def lexical(queries,docs,excluded,depth=3):
    def words(s):
        return re.findall(r"\w+",s.lower())
    qs = [list(dict.fromkeys(words(q))) for q in queries]
    index = {w:(array("I"),array("I")) for q in qs for w in q}
    length = np.empty(len(docs))
    for i,s in enumerate(docs):
        tokens = words(s)
        length[i] = len(tokens)
        for w,c in Counter(t for t in tokens if t in index).items():
            index[w][0].append(i)
            index[w][1].append(c)
    norm = 1.2*(.25+.75*length/length.mean())
    pools = []
    for q,block in zip(qs,excluded):
        score = np.zeros(len(docs))
        for w in q:
            ids,tf = [np.asarray(x) for x in index[w]]
            score[ids] += np.log((len(docs)+1)/(len(ids)+.5))*tf*2.2/(tf+norm[ids])
        score[block] = -np.inf
        pools.append(np.argsort(-score,kind="stable")[:depth].tolist())
    return pools


def build(d):
    paths = [CACHE/(d+suffix) for suffix in ("-examples.parquet","-documents.parquet","_emb_top100_orig_query.json")]
    examples = pq.read_table(paths[0],columns=["id","query","excluded_ids","gold_ids"]).to_pylist()
    docs = pq.read_table(paths[1],columns=["id","content"])
    index = {key:i for i,key in enumerate(docs["id"].to_pylist())}
    assert len(index)==len(docs)
    source = json.loads(paths[2].read_bytes())
    runs = {r["id"]:r for r in source}
    assert len(runs)==len(source)==len(examples) and set(runs)=={q["id"] for q in examples}
    rows,excluded,short,full = [],[],[],[]
    mismatches = 0
    for q in examples:
        r = runs[q["id"]]
        text = q["query"].strip()
        assert r["question"].strip()==text
        ids = [p["idx"] for p in r["paragraphs"]]
        assert len(set(ids))==len(ids)==100 and set(ids).isdisjoint(q["excluded_ids"])
        block = [index[x] for x in q["excluded_ids"] if x in index]
        gold = set(q["gold_ids"])
        mismatches += int(gold!=set(r["gold_ids"]))
        # Keep missing label IDs in the ideal denominator, outside the corpus range.
        rows.append(dict(key=q["id"],pool=[index[x] for x in ids],
                         gold=[index.get(x,len(index)+i) for i,x in enumerate(sorted(gold))]))
        excluded.append(block)
        short.append(abbreviate(text))
        full.append(text)
    del source,runs
    print(d,len(rows),len(index),"search",flush=True)
    texts = docs["content"].to_pylist()
    pools = lexical(short,texts,excluded)
    sim = e.encode(full,192)@e.encode(short,192).T
    print(d,"review",flush=True)
    pairs = [(i,j,short[i],texts[doc]) for i,pool in enumerate(pools) for j,doc in enumerate(pool)]
    pairs.sort(key=lambda x:len(x[3]))
    scores = np.zeros((len(rows),3))
    with e.torch.inference_mode():
        for start in range(0,len(pairs),8):
            batch = pairs[start:start+8]
            tokens = e.mini_tokenizer([(s,t) for _,_,s,t in batch],truncation=True,max_length=512,
                                      padding=True,return_tensors="pt")
            for (i,j,_,_),v in zip(batch,e.verifier(**tokens).logits.flatten().tolist()):
                scores[i,j] = v
    for i,r in enumerate(rows):
        r.update(candidates=pools[i],logits=scores[i].tolist())
        assert set(pools[i]).isdisjoint(excluded[i])
    output = dict(rows=rows,similarities=sim.tolist(),label_differences=mismatches,
                  documents=len(index),hashes={p.name:e.sha(p) for p in paths})
    (TARGET/(d+".json")).write_bytes((json.dumps(output,allow_nan=False,separators=(",",":"))+"\n").encode())
    print(d,"saved",flush=True)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--download",action="store_true")
    cli.add_argument("--rebuild",action="store_true")
    options = cli.parse_args()
    TARGET.mkdir(parents=True,exist_ok=True)
    if options.download:
        for task in TASKS:
            download(task)
    if not options.rebuild:
        raise SystemExit(0)
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    e.mini_tokenizer = e.AutoTokenizer.from_pretrained(e.MINI,local_files_only=True)
    e.verifier = e.AutoModelForSequenceClassification.from_pretrained(e.MINI,local_files_only=True).eval()
    for d in TASKS:
        build(d)
