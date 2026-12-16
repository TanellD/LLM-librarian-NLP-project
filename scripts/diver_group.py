"""Run the 7B GroupRank component on frozen document row numbers with vLLM."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

MODEL = "AQ-MedAI/Diver-GroupRank-7B"
REV = "42a9504b32616f155970d5b7f349b63dc24b3e27"
DATA = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"
SRC = "https://raw.githubusercontent.com/AQ-MedAI/Diver/cfdf09ad863540f78a655880ef133c4cb28b3676/Reranker/rerank_groupwise.py"
CODE_SHA = "c9fcbc3d68fce972d00e93131d2748fe0d5207941a662e2b12007acb27ea1dfb"


def prompt_strings(source):
    if hashlib.sha256(source).hexdigest() != CODE_SHA:
        raise ValueError("Unexpected upstream prompt source")
    # Read prompt literals only. No execution of remote Python.
    out = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
            key = node.targets[0].attr
            if key in ("group_user_prompt","group_system_prompt"):
                out[key] = ast.literal_eval(node.value)
    return out["group_system_prompt"],out["group_user_prompt"]


def parse(text):
    match = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if match:
        text = match.group(1)
    try:
        raw = re.findall(r"\{[^{}]*\}", text)[-1]
        raw = re.sub(r"(\[\d+\])\]",r"\1",raw)
        pairs = json.loads(raw, object_pairs_hook=list)
        values = {int(k.strip(" []")):float(v) for k,v in pairs}
        if len(pairs) == len(values) == 10 and all(0 <= values[i] <= 10 for i in range(1,11)):
            return [values[i] for i in range(1,11)]
    except (KeyError, ValueError, IndexError, TypeError):
        pass
    return None


def plan(keys):
    def order(k):
        return hashlib.sha256(("diver-pilot-v1|"+k).encode()).hexdigest()
    domains = sorted({k.split(":")[0] for k in keys})
    pilot = [k for d in domains for k in sorted(
        [x for x in keys if x.startswith(d+":")],key=order)[:2]]
    return pilot, sorted(set(keys)-set(pilot),key=order)


def permutation(groups):
    totals = [0.0]*100
    seen = []
    for order, values in groups:
        seen.extend(order)
        if values is not None:
            for i,value in zip(order,values):
                totals[i] += value
    assert sorted(seen)==sorted(list(range(100))*2)
    # Stable tie order from first appearance in the shuffled groups.
    return sorted(seen[:100],key=lambda j:-totals[j])


def main():
    import requests
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from vllm import LLM, SamplingParams

    inputs = Path("input.json").read_bytes()
    data = json.loads(inputs)
    pilot, other = plan(data)
    print("pilot",pilot,flush=True)
    system, template = prompt_strings(requests.get(SRC,timeout=45).content)
    def read(kind,d,columns):
        f = hf_hub_download("xlangai/BRIGHT",f"{kind}/{d}-00000-of-00001.parquet",
                            revision=DATA,repo_type="dataset")
        return pq.read_table(f,columns=columns).to_pylist()

    texts = {}
    for domain in sorted({k.split(":",1)[0] for k in data}):
        docs = read("documents",domain,["content"])
        for q in read("examples",domain,["id","query"]):
            k = domain+":"+q["id"]
            if k in data:
                texts[k] = (q["query"],[re.sub(r"\n+"," ",docs[i]["content"])[:3000]
                                        for i in data[k]])
        del docs
    llm = LLM(model=MODEL,revision=REV,tokenizer_revision=REV,
              dtype="bfloat16",gpu_memory_utilization=.90,max_model_len=32000,
              enable_prefix_caching=True,seed=666)
    tok = llm.get_tokenizer()
    stop = {} if os.getenv("DIVER_UNCAPPED_ANSWER") else dict(
        stop=["</answer>"],include_stop_str_in_output=True)
    params = SamplingParams(temperature=.3,top_p=.8,max_tokens=8000,logprobs=10,seed=666,**stop)
    result = dict(model=MODEL,revision=REV,source=CODE_SHA,pilot=pilot,
                  stop=stop,inputs=hashlib.sha256(inputs).hexdigest(),records={},batches=[])
    for index, batch in enumerate([pilot]+[other[i:i+12] for i in range(0,len(other),12)]):
        messages, mapping = [], []
        for k in batch:
            q,docs = texts[k]
            rng = random.Random("666|"+k)
            ids = list(range(100))
            for _ in range(2):
                rng.shuffle(ids)
                for j in range(0,100,10):
                    group = ids[j:j+10]
                    passages = "".join(f"[{i}]. {docs[v]}\n\n" for i,v in enumerate(group,1))
                    user = template.format(TOPK=10,QUERY=q,PASSAGES=passages)
                    messages.append(tok.apply_chat_template([{"role":"system","content":system},
                        {"role":"user","content":user}],tokenize=False,add_generation_prompt=True))
                    mapping.append((k,group))
        print("batch",index,"requests",len(messages),flush=True)
        start = time.monotonic()
        outputs = llm.generate(messages,params,use_tqdm=False)
        assert len(outputs)==len(mapping)
        records = {k:dict(groups=[],generated=0,prompt=0,invalid=0) for k in batch}
        for out,(k,group) in zip(outputs,mapping):
            r = records[k]
            vals = parse(out.outputs[0].text)
            r["groups"].append((group,vals))
            r["generated"] += len(out.outputs[0].token_ids)
            r["prompt"] += len(out.prompt_token_ids)
            r["invalid"] += int(vals is None)
        for k,r in records.items():
            r["order"] = permutation(r["groups"])
        stats = dict(seconds=time.monotonic()-start,n=len(batch),
                     generated=sum(x["generated"] for x in records.values()),
                     invalid=sum(x["invalid"] for x in records.values()))
        result["batches"].append(stats)
        result["records"].update(records)
        Path("next.json").write_text(json.dumps(result,separators=(",",":")))
        Path("next.json").replace("group.json")
        print("finished batch",index,stats,flush=True)
        if index==0:
            if stats["invalid"]>len(batch):
                raise ValueError("More than 5% of pilot groups failed validation")
            print("AWAIT CONTINUE",flush=True)
            deadline = time.monotonic()+900
            while not Path("continue.flag").exists():
                if time.monotonic()>deadline:
                    raise TimeoutError("No decision after pilot")
                time.sleep(3)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
