"""Six-query DIVER-v3 reconstruction. No relevance judgments used."""
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

MODELS = {
    "dense": ("AQ-MedAI/Diver-Retriever-4B","ff7f8bc8d1827734dcf2bbfab99f065be618069a"),
    "expand": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B","1df8507178afcc1bef68cd8c393f61a886323761"),
    "point": ("Qwen/Qwen2.5-32B-Instruct","5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"),
    "group": ("AQ-MedAI/Diver-GroupRank-32B","820775a5297161a08848017a01634aa05b31c09f"),
}
DOMAIN = "biology"


def pilot(ids):
    return sorted(ids,key=lambda x:hashlib.sha256(("diver-v3-pilot|biology:"+x).encode()).digest())[:6]


def fetch(key):
    from huggingface_hub import snapshot_download
    model,rev = MODELS[key]
    return snapshot_download(model,revision=rev,allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"],max_workers=5)


def save(name,obj):
    p = Path(name+".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=True,allow_nan=False))
    tmp.replace(p)


def read(name):
    return json.loads(Path(name+".json").read_text())


def scale(a):
    return (a-a.min())/max(1e-12,float(np.ptp(a)))


def order(a):
    return np.argsort(-np.asarray(a),kind="stable")


def group_scores(text):
    answer = re.findall(r"<answer>(.*?)(?:</answer>|$)",text,re.S)
    raw = re.findall(r"\{[^{}]*\}",answer[-1] if answer else text)[-1]
    pairs = json.loads(re.sub(r"(\[\d+\])\]",r"\1",raw),object_pairs_hook=list)
    v = {int(k.strip(" []")):float(x) for k,x in pairs}
    if len(v)!=20 or len(pairs)!=20 or not all(0<=v[j]<=10 for j in range(1,21)):
        raise ValueError("invalid group")
    return [v[j]/10 for j in range(1,21)]


def combine(hybrid,point,group):
    p = order(.5*np.array(point)+.5*np.array(hybrid))
    g = order(.6*np.array(group)+.4*np.array(hybrid))
    joint = order(-.6*np.log(1+p.argsort())-.4*np.log(1+g.argsort()))
    return dict(point=p.tolist(),group=g.tolist(),joint=joint.tolist())


def data():
    from diver_encode import table
    docs,dh = table("documents",DOMAIN,["id","content"])
    qs,qh = table("examples",DOMAIN,["id","query","excluded_ids"])
    keys = pilot([q["id"] for q in qs])
    lookup = {q["id"]:q for q in qs}
    qs = [lookup[k] for k in keys]
    assert len(docs)==57359 and len(set(keys))==6
    save("meta",dict(keys=keys,documents=dh,examples=qh,models=MODELS))
    return docs,qs


def dense(stage,docs,qs):
    import torch
    from diver_encode import embed,QUERY,DOC
    from transformers import AutoTokenizer, AutoModel
    path = fetch("dense")
    tok = AutoTokenizer.from_pretrained(path,padding_side="right")
    net = AutoModel.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    final = stage=="hybrid"
    cache = Path("final.npy" if final else "initial.npy")
    if not cache.exists():
        mat,n = embed([d["content"] for d in docs],DOC if final else "",net,tok)
        print("document tokens",n,flush=True)
        np.save(cache,mat)
    mat = np.load(cache)
    questions = [q["query"] for q in qs]
    if stage!="initial":
        questions = [q+"\n\n"+a for q,a in zip(questions,read("expand2" if final else "expand1"),strict=True)]
    vec,_ = embed(questions,QUERY,net,tok)
    sims = vec@mat.T
    if final:
        sparse = bm25([d["content"] for d in docs],questions)
    rows = []
    for i,q in enumerate(qs):
        allowed = np.array([j for j,d in enumerate(docs) if d["id"] not in q["excluded_ids"]])
        scores = sims[i,allowed]
        if final:
            scores = .5*scale(scores)+.5*scale(sparse[i,allowed])
        ids = order(scores)[:100]
        rows.append(dict(pool=allowed[ids].tolist(),scores=scores[ids].tolist()))
    save(stage,rows)


def bm25(corpus,questions):
    from gensim.corpora import Dictionary
    from gensim.models import LuceneBM25Model
    from gensim.similarities import SparseMatrixSimilarity
    import Stemmer
    stem = Stemmer.Stemmer("english")
    stop = set("a an and are as at be but by for if in into is it no not of on or such that the their then there these they this to was will with".split())
    def analyze(s):
        return stem.stemWords([x for x in re.findall(r"\w+",s.lower()) if x not in stop])
    tokens = [analyze(d) for d in corpus]
    vocab = Dictionary(tokens)
    model = LuceneBM25Model(dictionary=vocab,k1=.9,b=.4)
    index = SparseMatrixSimilarity(model[list(map(vocab.doc2bow,tokens))],num_docs=len(tokens),
                                   num_terms=len(vocab),normalize_queries=False,normalize_documents=False)
    return np.array([index[model[vocab.doc2bow(analyze(q))]] for q in questions])


def generation(stage,docs,qs):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    key = "expand" if stage.startswith("expand") else stage
    path = fetch(key)
    tok = AutoTokenizer.from_pretrained(path)
    prompts = read("prompts")
    limit,temp,top,maximum = dict(expand=(40960,.7,1.,32768),point=(16384,.6,.9,128),
                                  group=(32000,.3,.8,8000))[key]
    def chat(text,system=None):
        messages = [{"role":"system","content":system}] if system else []
        return tok.apply_chat_template(messages+[{"role":"user","content":text}],tokenize=False,add_generation_prompt=True)
    batch,indices = [],[]
    if key=="expand":
        rev = stage=="expand2"
        rtok = AutoTokenizer.from_pretrained(fetch("dense"))
        initial = read("initial")
        for i,q in enumerate(qs):
            old = {docs[j]["content"] for j in initial[i]["pool"][:5]} if rev else set()
            pool = read("second")[i] if rev else initial[i]
            texts = [docs[j]["content"] for j in pool["pool"] if docs[j]["content"] not in old][:5]
            demo = "\n".join(f"[{j+1}]. "+rtok.decode(rtok.encode(t,add_special_tokens=False)[:512],skip_special_tokens=True) for j,t in enumerate(texts))
            batch.append(chat(prompts[stage].format(query=q["query"],top_passages_str=demo,
                              last_round_answer=read("expand1")[i] if rev else "")))
    else:
        pools = read("hybrid")
        rng = random.Random(20261215)
        for i,q in enumerate(qs):
            texts = [docs[j]["content"] for j in pools[i]["pool"]]
            if key=="point":
                batch.extend(prompts["point"].format(q["query"],tok.decode(tok.encode(t,add_special_tokens=False)[:15000])) for t in texts)
            else:
                for _ in range(6):
                    ids = list(range(100))
                    rng.shuffle(ids)
                    for start in range(0,100,20):
                        block = ids[start:start+20]
                        indices.append((i,block))
                        ps = "".join("[{}]. {}\n\n".format(n+1,re.sub("\n+"," ",texts[j])[:3000]) for n,j in enumerate(block))
                        batch.append(chat(prompts["group"].format(QUERY=q["query"],PASSAGES=ps,TOPK=20),prompts["system"]))
    llm = LLM(model=path,dtype="bfloat16",max_model_len=limit,enforce_eager=True,
              gpu_memory_utilization=.90,max_num_seqs=96,seed=42)
    params = [SamplingParams(temperature=temp,top_p=top,max_tokens=min(maximum,limit-len(tok.encode(t))),
                             **({"stop":["</answer>"],"include_stop_str_in_output":True} if key=="group" else {})) for t in batch]
    start = time.monotonic()
    outputs = llm.generate(batch,params)
    stats = dict(n=len(batch),seconds=time.monotonic()-start,input_tokens=sum(len(o.prompt_token_ids) for o in outputs),
                 generated=sum(len(o.outputs[0].token_ids) for o in outputs),
                 length=sum(o.outputs[0].finish_reason=="length" for o in outputs),invalid=0)
    texts = [o.outputs[0].text for o in outputs]
    if key=="expand":
        values = [t.split("</think>\n")[-1].strip() for t in texts]
        assert all(values)
    elif key=="point":
        values = []
        for t in texts:
            m = re.search(r"Relevance\s*score[:\s]*(10|0?\d(\.\d+)?)",t,re.I)
            stats["invalid"] += int(m is None)
            values.append(float(m.group(1))/10 if m else 0.)
        values = np.array(values).reshape(6,100).tolist()
    else:
        values = np.zeros((6,100))
        for (i,ids),t in zip(indices,texts,strict=True):
            try:
                values[i,ids] += group_scores(t)
            except (ValueError,TypeError,IndexError,KeyError):
                stats["invalid"] += 1
        values = (values/6).tolist()
    save(stage,values)
    save(stage+"-stats",stats)
    print(stage,stats,flush=True)


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="download":
        for key in MODELS:
            print(key,fetch(key),flush=True)
    else:
        started = time.monotonic()
        docs,qs = data()
        if stage in ("initial","second","hybrid"):
            dense(stage,docs,qs)
        else:
            generation(stage,docs,qs)
        save(stage+"-elapsed",time.monotonic()-started)
        print(stage,"finished",flush=True)
