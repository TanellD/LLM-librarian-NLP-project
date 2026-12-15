"""GPU worker for BRIGHT questions and optional earlier formulations, without labels."""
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


def variants(domain,qs,short,earlier):
    full = [x["query"] for x in qs]
    if not short:
        return {"original":(qs,full)}
    result = {"abbreviated":(qs,[" ".join(w[:min(24,(len(w)+1)//2)]) for w in map(str.split,full)])}
    if earlier is not None:
        result["original"] = (qs,full)
        selected = [q for q in qs if domain+":"+q["id"] in earlier]
        if selected:
            result["reworded"] = (selected,[earlier[domain+":"+q["id"]] for q in selected])
    return result


def main():
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--abbreviated",action="store_true")
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--paired",type=Path,help="JSON mapping of issue keys to previous formulations")
    args = cli.parse_args()
    earlier = json.loads(args.paired.read_bytes()) if args.paired else None
    if earlier is not None:
        assert len(earlier)==77 and all(isinstance(x,str) and x.strip() for x in earlier.values())
    short = args.abbreviated or earlier is not None
    dest = OUT/"abbreviated" if short else OUT
    dest.mkdir(parents=True,exist_ok=True)
    print("start",torch.__version__,torch.cuda.get_device_name(0),flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV,padding_side="right")
    model = AutoModel.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,
                                      attn_implementation="sdpa",device_map="cuda").eval()
    print("loaded",model.config.hidden_size,flush=True)
    domains = DOMAINS + ("pony","sustainable_living","robotics","theoremqa_theorems",
                         "earth_science","aops","theoremqa_questions","stackoverflow","leetcode") if short and not args.pilot else DOMAINS
    shared = dest/"math-vectors.npy"
    math_hash = None
    for domain in domains:
        start = time.monotonic()
        docs, dh = table("documents",domain,["id","content"])
        qs, qh = table("examples",domain,["id","query","excluded_ids"])
        print(domain,len(docs),len(qs),flush=True)
        index = {x["id"]:i for i,x in enumerate(docs)}
        arms = variants(domain,qs,short,earlier)
        blocks = [embed(texts,QUERY,model,tok) for _,texts in arms.values()]
        keys = np.concatenate([v for v,_ in blocks])
        scores = np.empty((len(keys),len(docs)),dtype=np.float32)
        nd = 0
        chunk = 10000 if short else len(docs)
        cache = None
        if domain=="aops":
            math_hash = hashlib.sha256(json.dumps(docs,ensure_ascii=False).encode()).digest()
            cache = np.lib.format.open_memmap(shared,mode="w+",dtype=np.float32,
                                              shape=(len(docs),keys.shape[1]))
        if domain=="theoremqa_questions":
            assert math_hash==hashlib.sha256(json.dumps(docs,ensure_ascii=False).encode()).digest()
            cache = np.load(shared,mmap_mode="r")
        for start_doc in range(0,len(docs),chunk):
            if domain=="theoremqa_questions":
                matrix,tokens = cache[start_doc:start_doc+chunk],0
            else:
                matrix, tokens = embed([x["content"] for x in docs[start_doc:start_doc+chunk]],DOC,model,tok)
                if domain=="aops":
                    cache[start_doc:start_doc+len(matrix)] = matrix
            scores[:,start_doc:start_doc+len(matrix)] = keys @ matrix.T
            nd += tokens
        del cache
        assert short or len(docs)<65536
        offset = 0
        for (arm,(questions,texts)),(_,nq) in zip(arms.items(),blocks):
            folder = OUT/arm if earlier is not None else dest
            folder.mkdir(exist_ok=True)
            section = scores[offset:offset+len(questions)]
            offset += len(questions)
            for q,v in zip(questions,section):
                for x in q["excluded_ids"]:
                    if x in index:
                        v[index[x]] = -np.inf
            ranks = np.stack([np.argsort(-v,kind="stable")[:100].copy() for v in section])
            ranks = ranks.astype("<u4" if short else "<u2")
            vals = np.take_along_axis(section,ranks,axis=1)
            assert np.isfinite(vals).all()
            file = folder/(domain+".npz")
            np.savez(file,order=ranks,scores=vals,keys=[q["id"] for q in questions])
            meta = dict(model=MODEL,revision=REV,dataset=DATA,gpu=torch.cuda.get_device_name(0),
                        documents=dh,examples=qh,rows=len(docs),queries=len(questions),tokens=nd+nq,
                        seconds=time.monotonic()-start,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            if arm=="abbreviated":
                meta["abbreviated"] = True
            if earlier is not None:
                meta.update(arm=arm,query_sha=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
                            query_tokens=nq,document_tokens=nd)
            (folder/(domain+".json")).write_text(json.dumps(meta))
            print("done",domain,arm,meta,flush=True)
            del section,v
        assert offset==len(keys)
        del matrix, scores, docs
        if domain=="theoremqa_questions":
            shared.unlink()
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
