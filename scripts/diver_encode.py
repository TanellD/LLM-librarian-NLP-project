"""GPU worker. Read only public BRIGHT text and query exclusions, never relevance labels."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

MODEL = "AQ-MedAI/Diver-Retriever-4B-1020"
REV = "3984377d297f4c3bcf5d625ea7b48feea7f58c57"
DATA = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"
DOMAINS = ("biology", "economics", "psychology")
QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
DOC = "Represent this text:"
OUT = Path(os.getenv("DIVER_OUTPUT", "output"))


def table(kind, domain, columns):
    f = hf_hub_download("xlangai/BRIGHT", f"{kind}/{domain}-00000-of-00001.parquet",
                        repo_type="dataset", revision=DATA)
    return pq.read_table(f, columns=columns).to_pylist(), hashlib.sha256(Path(f).read_bytes()).hexdigest()


@torch.inference_mode()
def embed(texts, prefix, model, tok):
    ids = tok([prefix+t for t in texts], add_special_tokens=False,
              truncation=True, max_length=16384)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    result = np.empty((len(ids), model.config.hidden_size), dtype=np.float32)
    i = 0
    next_report = 0
    budget = 8192
    begin = time.monotonic()
    while i < len(ids):
        size = len(ids[order[i]])
        batch = order[i:i+max(1,min(64,budget//size))]
        try:
            padded = tok.pad({"input_ids":[ids[j] for j in batch]},padding=True,
                             return_tensors="pt").to("cuda")
            hidden = model(**padded, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(batch),device="cuda"), padded.attention_mask.sum(1)-1]
            result[batch] = torch.nn.functional.normalize(last.float(),dim=-1).cpu().numpy()
            del padded, hidden, last
        except torch.cuda.OutOfMemoryError:
            if len(batch)==1:
                raise
            budget //= 2
            torch.cuda.empty_cache()
            continue
        i += len(batch)
        if i>=next_report:
            print("encoded",i,len(ids),size,round(time.monotonic()-begin,1),flush=True)
            next_report = i+2500
    assert np.isfinite(result).all() and np.allclose(np.linalg.norm(result,axis=1),1,atol=1e-4)
    return result, sum(map(len,ids))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print("start",torch.__version__,torch.cuda.get_device_name(0),flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV,padding_side="right")
    model = AutoModel.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,
                                      attn_implementation="sdpa",device_map="cuda").eval()
    print("loaded",model.config.hidden_size,flush=True)
    for domain in DOMAINS:
        start = time.monotonic()
        docs, dh = table("documents",domain,["id","content"])
        qs, qh = table("examples",domain,["id","query","excluded_ids"])
        print(domain,len(docs),len(qs),flush=True)
        index = {x["id"]:i for i,x in enumerate(docs)}
        keys, nq = embed([x["query"] for x in qs],QUERY,model,tok)
        matrix, nd = embed([x["content"] for x in docs],DOC,model,tok)
        scores = keys @ matrix.T
        for q,v in zip(qs,scores):
            for x in q["excluded_ids"]:
                if x in index:
                    v[index[x]] = -np.inf
        ranks = np.argsort(-scores,axis=1,kind="stable")[:,:100].astype("<u2")
        assert len(docs)<65536
        vals = np.take_along_axis(scores,ranks,axis=1)
        assert np.isfinite(vals).all()
        file = OUT/(domain+".npz")
        np.savez(file,order=ranks,scores=vals,keys=[q["id"] for q in qs])
        meta = dict(model=MODEL,revision=REV,dataset=DATA,gpu=torch.cuda.get_device_name(0),
                    documents=dh,examples=qh,rows=len(docs),queries=len(qs),tokens=nd+nq,
                    seconds=time.monotonic()-start,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        (OUT/(domain+".json")).write_text(json.dumps(meta))
        print("done",domain,meta,flush=True)
        del matrix, scores, docs
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
