"""Local BM25 and MiniLM for nine additional abbreviated encounters."""
import json
import numpy as np
import pyarrow.parquet as pq
from bright12_inputs import lexical, e
from score_bright12 import TASKS, TARGET, CACHE, read, abbreviate
from score_encounters import OUT, variants


def infer(task):
    old = read(TARGET/(task+".json"))
    paths = [CACHE/(task+"-"+x+".parquet") for x in ("examples","documents")]
    for p in paths:
        assert e.sha(p)==old["hashes"][p.name]
    questions = pq.read_table(paths[0],columns=["id","query","excluded_ids"]).to_pylist()
    docs = pq.read_table(paths[1],columns=["id","content"])
    index = {x:i for i,x in enumerate(docs["id"].to_pylist())}
    texts = docs["content"].to_pylist()
    del docs
    assert len(index)==old["documents"] and len(questions)==len(old["rows"])
    queries,blocked,refs = [],[],[]
    for q,r in zip(questions,old["rows"]):
        assert q["id"]==r["key"]
        earlier = abbreviate(q["query"])
        unique = {earlier:-1}
        skips = [index[x] for x in q["excluded_ids"] if x in index]
        ids = []
        for text in variants(task,q["id"],earlier):
            if text not in unique:
                unique[text] = len(queries)
                queries.append(text)
                blocked.append(skips)
            ids.append(unique[text])
        refs.append(ids)
    print(task,"search",len(queries),flush=True)
    pools = lexical(queries,texts,blocked)
    pairs = [(i,j) for i in range(len(queries)) for j in range(3)]
    pairs.sort(key=lambda ij:len(texts[pools[ij[0]][ij[1]]]))
    scores = np.empty((len(queries),3))
    print(task,"review",len(pairs),flush=True)
    with e.torch.inference_mode():
        for start in range(0,len(pairs),8):
            batch = pairs[start:start+8]
            tokens = e.mini_tokenizer([(queries[i],texts[pools[i][j]]) for i,j in batch],
                                      truncation=True,max_length=512,padding=True,return_tensors="pt")
            for (i,j),v in zip(batch,e.verifier(**tokens).logits.flatten().tolist()):
                scores[i,j] = v
    assert all(set(pool).isdisjoint(skip) for pool,skip in zip(pools,blocked))
    data = dict(keys=[q["id"] for q in questions],refs=refs,pools=pools,logits=scores.tolist())
    (OUT/(task+".json")).write_bytes((json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode())
    print(task,"done",flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    e.torch.set_num_threads(4)
    e.mini_tokenizer = e.AutoTokenizer.from_pretrained(e.MINI,local_files_only=True)
    e.verifier = e.AutoModelForSequenceClassification.from_pretrained(e.MINI,local_files_only=True).eval()
    for d in TASKS:
        if not (OUT/(d+".json")).exists():
            infer(d)
