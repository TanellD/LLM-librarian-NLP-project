"""Build compact CPU verifier scores for the feedback study from local caches."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from reserved_inference import ROOT, CACHE, MINI, DOMAINS, read
sys.path.insert(0,str(ROOT/"src"))
from librarian.dataset import histories
from librarian.memory import match

OUT = ROOT/"results/reliability-v1"
BASE = ROOT/"datasets/recurring-bright"
DIVER = ROOT/"results/diver-v1"


def build(d,split):
    dev = split == "development"
    docs = read(ROOT/f"data/bright-study/{d}/documents.json")
    assert [x["id"] for x in docs] == read(ROOT/"data/bright-encoding/ids.json")[d+"-documents"]
    texts = read(ROOT/f"data/bright-study/{d}/{split}.json")
    questions = {d+":"+q["id"]:q["query"].strip() for q in texts}
    if dev:
        block = read(BASE/"replay.json")[d]
        rows = block["queries"]
        sim = block["similarities"]
        ranks = read(DIVER/"rankings.json")[d]["rankings"]
        order = read(DIVER/"group-order.json")
        rows = [dict(r,diver=ranks[r["key"]],group=[ranks[r["key"]][i] for i in order[r["key"]]])
                for r in rows]
        names = ["nvidia","diver","group"]
    else:
        cache = np.load(CACHE/(d+".npz"),allow_pickle=False)
        raw = np.load(ROOT/f"runs/diver/retriever/{d}.npz",allow_pickle=False)
        ranks = dict(zip(raw["keys"].tolist(),raw["order"].tolist()))
        sim = cache["full_sim"].tolist()
        lookup = {v["id"]:i for i,v in enumerate(docs)}
        rows = []
        for i,q in enumerate(texts):
            assert cache["ids"][i] == q["id"]
            logits = cache["logits"][i]
            selected = int(cache["candidates"][i,np.argmax(logits)]) if logits.max()>0 else None
            rows.append(dict(key=d+":"+q["id"],e5=cache["full_rank"][i].tolist(),
                       diver=ranks[q["id"]],accepted=selected,generated=cache["candidates"][i].tolist()))
        names = ["e5","diver"]
    choices = match(sim,histories(rows,d))
    file = OUT/f"{split}-{d}.json"
    scores = [{int(k):v for k,v in row.items()} for row in read(file)["scores"]] if file.exists() else [{} for r in rows]
    pairs = []
    for i,r in enumerate(rows):
        ids = set()
        for j in set(choices[:,i]) - {-1}:
            ids.update(rows[j]["generated"][:3])
        pool = set()
        for name in names:
            pool.update(r[name][:4])
            pool.update(ids.intersection(r[name]))
        for doc in sorted(pool.difference(scores[i])):
            pairs.append((i,doc,questions[r["key"]],docs[doc]["content"]))
    pairs.sort(key=lambda p:len(p[2])+len(p[3]))
    with torch.inference_mode():
        for start in range(0,len(pairs),8):
            batch = pairs[start:start+8]
            x = tokenizer([(q,text) for _,_,q,text in batch],padding=True,truncation=True,
                          max_length=512,return_tensors="pt")
            values = model(**x).logits.flatten().tolist()
            for (i,doc,_,_),v in zip(batch,values):
                scores[i][doc] = v
    if dev:
        result = dict(keys=[r["key"] for r in rows],scores=scores)
    else:
        for r,q in zip(rows,texts):
            r["positive"] = [lookup[x] for x in q["gold_ids"]]
        result = dict(rows=rows,choices=choices.tolist(),scores=scores)
    (OUT/f"{split}-{d}.json").write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
    print(d,split,len(pairs),flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MINI,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MINI,local_files_only=True).eval()
    for split in ("development","evaluation"):
        for d in DOMAINS:
            build(d,split)
