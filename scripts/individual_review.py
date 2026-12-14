"""Paired individual-review pilot. Defaults to local preparation only."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import requests
from flash_review import ROOT, MODEL, PRICE_HASH, PROMPT, digest, parse, getkey
from score_bright12 import TASKS, TARGET, read, save, auto_select
from score_flash12 import WORK, OUTPUT

DEST = ROOT/"runs/individual-review"
SOL = "gpt-6.1-sol"
PRICES = {MODEL:(PRICE_HASH,600,2400),SOL:("d1e4359c76b0c4b6d0db986793d8e721a2749242eaa2a3eb552c3c0fb29ba5fd",2500,10000)}
SYSTEM = PROMPT.split("  Output only")[0]+" Output only one digit, 0, 1, 2 or 3."


def sample():
    keys = []
    for d in TASKS:
        ids = [d+":"+r["key"] for r in read(TARGET/(d+".json"))["rows"]]
        keys.extend(sorted(ids,key=lambda k:digest(("individual-v1|"+k).encode()))[:10])
    assert len(set(keys))==120
    return keys


def packet(model,case):
    raw = json.dumps([dict(case,case=1)],ensure_ascii=False,separators=(",",":"))
    body = dict(model=model,messages=[dict(role="system",content=SYSTEM),dict(role="user",content=raw)])
    if model==MODEL:
        body.update(temperature=0,thinking={"type":"disabled"},max_tokens=32)
    else:
        body.update(reasoning_effort="low",max_completion_tokens=512)
    data = json.dumps(body,ensure_ascii=False,separators=(",",":")).encode()
    _,i,o = PRICES[model]
    assert len(data)<200000
    allowance = 1024 if model==MODEL else 8192
    return data,(len(data)+allowance)*i+(32 if model==MODEL else 512)*o


def hard(votes):
    # Only disagreements between reviewers, never relevance labels.
    old = read(OUTPUT/"votes.json")["votes"]
    candidates = []
    for d in TASKS:
        for r in read(TARGET/(d+".json"))["rows"]:
            k = d+":"+r["key"]
            if k not in votes:
                continue
            doc = auto_select(r["candidates"],r["logits"])
            mini = r["candidates"].index(doc)+1 if doc is not None else 0
            if len({mini,old[k],votes[k]})>1:
                candidates.append(k)
    return sorted(candidates,key=lambda k:digest(("sol-v1|"+k).encode()))[:24]


def review(model,keys,paid,cap):
    cases = {}
    for i in range(173):
        source = read(WORK/f"{i:03d}.input")
        for k,c in zip(source["keys"],json.loads(source["body"]["messages"][1]["content"]),strict=True):
            assert k not in cases
            cases[k] = c
    jobs = []
    for k in keys:
        data,cost = packet(model,cases[k])
        base = DEST/(model.replace(".","_")+"-"+digest(k.encode())[:20])
        legacy = DEST/"deepseek-v4.sent"
        if model==MODEL and legacy.exists() and read(legacy)["key"]==k:
            base = legacy.with_suffix("")
        jobs.append((k,data,cost,base))
    assert len(set(b.with_suffix(".sent") for _,_,_,b in jobs))==len(keys)
    total = sum(read(f)["cost"] for f in DEST.glob("*.sent"))
    total += sum(cost for _,_,cost,b in jobs if not b.with_suffix(".sent").exists())
    print(model,len(keys),"cumulative reserved USD",total/1e9,flush=True)
    if not paid or not keys:
        return {}
    if total>cap*10**9:
        raise RuntimeError("Reservation exceeds budget")
    prices = requests.get("https://router.cheap/api/pricing",timeout=20,allow_redirects=False).json()
    entry = next(m for m in prices["data"] if m["model_name"]==model)
    price,i,o = PRICES[model]
    if prices["group_ratio"]["default"]!=1 or digest(json.dumps(entry,sort_keys=True).encode())!=price:
        raise RuntimeError("Recheck pricing")
    token = getkey()
    DEST.mkdir(exist_ok=True)
    def send(job):
        k,data,cost,b = job
        marker = b.with_suffix(".sent")
        result = b.with_suffix(".json")
        meta = dict(key=k,sha=digest(data),cost=cost)
        if not marker.exists():
            with marker.open("x") as f:
                json.dump(meta,f)
            response = requests.post("https://router.cheap/v1/chat/completions",data=data,
                headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"},
                timeout=(10,150),allow_redirects=False)
            response.raise_for_status()
            obj = response.json()
            choice = obj["choices"][0]
            save(result,dict(model=obj["model"],usage=obj["usage"],finish=choice["finish_reason"],
                             text=choice["message"]["content"],sha=meta["sha"]))
        saved = read(marker)
        assert saved["key"]==k and saved["sha"]==meta["sha"]
        out = read(result)
        assert out["model"]==model and out["sha"]==meta["sha"] and out["finish"]=="stop"
        assert out["usage"]["prompt_tokens"]*i+out["usage"]["completion_tokens"]*o<=cost
        return k,parse(out["text"],1)[0]
    votes = {}
    with ThreadPoolExecutor(6) as pool:
        for start in range(0,len(jobs),6):
            votes.update(pool.map(send,jobs[start:start+6]))
            print(len(votes),flush=True)
    return votes


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--paid",choices=("flash","both"))
    args = cli.parse_args()
    cap = 2 if args.paid=="both" else 1
    votes = review(MODEL,sample(),args.paid,cap)
    if votes:
        save(ROOT/"results/individual-v1/flash.json",votes)
        sol = review(SOL,hard(votes),args.paid=="both",cap)
        if sol:
            save(ROOT/"results/individual-v1/sol.json",sol)
