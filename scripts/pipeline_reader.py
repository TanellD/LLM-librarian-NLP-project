"""Build local greedy reader outputs. Publish scores only."""
import hashlib
import json
import os
import time
os.environ["HF_HUB_OFFLINE"] = "1"
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pipeline import compare, ROOT, ARMS, REF, TASKS, OUT, setup, variants, context, read, save, TARGET
from paired12 import CACHE, sha

MODEL = ROOT/"models/flan-t5-base-7bcac57"
WORK = ROOT/"runs/pipeline-v1"


def pack(tok,q,docs):
    enc = lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    head = enc("Answer the question briefly using the two passages. Question: ")
    question = enc(q)
    if len(question)>160:
        question = question[:80]+question[-80:]
    parts = [enc("Passage 1: "),enc("Passage 2: "),enc("Answer: ")]
    room = (511-len(head)-len(question)-sum(map(len,parts)))//2
    return (head+question+parts[0]+enc(docs[0])[:room]+parts[1]+enc(docs[1])[:room]+parts[2]+[tok.eos_token_id])


def cases(d,tok):
    paths = [CACHE/f"{d}-{kind}.parquet" for kind in ("examples","documents")]
    meta = read(TARGET/f"{d}.json")
    assert all(sha(p)==meta["hashes"][p.name] for p in paths)
    qs = {d+":"+q["id"]:q for q in pq.read_table(paths[0],columns=["id","query","gold_answer"]).to_pylist()}
    docs = pq.read_table(paths[1],columns=["content"])["content"]
    inputs = {}
    for arm in (ARMS if d in TASKS[:3] else ARMS[:2]):
        rows,_,choices,sel = setup(d,arm)
        for i,j,p in variants(rows,choices,sel):
            key = rows[i]["key"]
            k = context(key,p)
            if k not in inputs:
                q = qs[key]
                assert q["gold_answer"].strip() not in ("","N/A")
                ids = pack(tok,q["query"],[docs[x].as_py() for x in p[:2]])
                assert len(ids)<=512
                inputs[k] = (ids,q["gold_answer"])
    return inputs


@torch.inference_mode()
def run():
    torch.set_num_threads(5)
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    net = AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).eval()
    WORK.mkdir(parents=True,exist_ok=True)
    weights = sha(MODEL/"model.safetensors")
    scores = {}
    start = time.monotonic()
    for d in REF:
        inputs = cases(d,tok)
        keys = sorted(inputs,key=lambda k:len(inputs[k][0]))
        print(d,len(keys),flush=True)
        for i in range(0,len(keys),8):
            batch = keys[i:i+8]
            ids = [inputs[k][0] for k in batch]
            digest = hashlib.sha256(json.dumps([weights,ids,64]).encode()).hexdigest()
            cache = WORK/f"{digest}.json"
            if not cache.exists():
                tokens = tok.pad({"input_ids":ids},padding=True,return_tensors="pt")
                seq = net.generate(**tokens,max_new_tokens=64,do_sample=False,num_beams=1)
                save(cache,tok.batch_decode(seq,skip_special_tokens=True))
            for k,answer in zip(batch,read(cache),strict=True):
                scores[k] = compare(answer,inputs[k][1])
            if i%64==0:
                print(len(scores),round(time.monotonic()-start,1),flush=True)
    save(OUT/"answers.json",dict(model="google/flan-t5-base",weights=weights,scores=scores))
    print(len(scores),"done",flush=True)


if __name__=="__main__":
    run()
