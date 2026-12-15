"""Prepare deterministic passage order perturbations. Offline unless explicitly authorized."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import numpy as np
from flash_diver_pilot import prepare, verify_price, send, MODEL, INPUT, OUTPUT, digest, read, save, OUT as PILOT
from flash_diver_full import cost
from experience import RUN, OUT

WORK = RUN/"reviews"
CAP = 6_000_000_000


def packets():
    source = prepare()
    original = read(PILOT/"votes.json")
    assert original["model"]==MODEL and len(source)==120
    jobs = []
    for k in range(2,11):
        for i,(p,v) in enumerate(zip(source,original["votes"],strict=True)):
            assert p["key"]==v["key"] and p["sha"]==v["sha"]
            body = json.loads(p["payload"])
            msg = body["messages"][1]
            data = json.loads(msg["content"])
            perm = np.random.default_rng([20261215,k,i]).permutation(20)+1
            data["passages"] = {str(j):data["passages"][str(x)] for j,x in enumerate(perm,1)}
            msg["content"] = json.dumps(data,ensure_ascii=False)
            payload = json.dumps(body,ensure_ascii=False,separators=(",",":")).encode()
            jobs.append(dict(key=p["key"],sha=digest(payload),payload=payload,k=k,perm=perm.tolist(),
                             reserve=(len(payload)+1024)*INPUT+64*OUTPUT))
    assert len({p["sha"] for p in jobs})==len(jobs)==1080
    print("estimated peak using S1 usage",9*sum(map(cost,original["votes"]))/1e9)
    return jobs


def review(job):
    i,p = job
    result = send(job,WORK)
    choice = result["choice"]
    assert 0<=choice<=20
    return dict(result,review=p["k"],choice=p["perm"][choice-1] if choice else 0)


def run(jobs):
    WORK.mkdir(parents=True,exist_ok=True)
    assert {p.name for p in WORK.glob("*.sent")}<={f"{i:03d}.sent" for i in range(len(jobs))}
    done = {i:review((i,p)) for i,p in enumerate(jobs) if (WORK/f"{i:03d}.sent").exists()}
    remaining = [(i,p) for i,p in enumerate(jobs) if i not in done]
    spent = sum(map(cost,done.values()))
    verify_price()
    pending = list(reversed(remaining))
    live = {}
    with ThreadPoolExecutor(16) as pool:
        while pending or live:
            bound = spent+sum(jobs[i]["reserve"] for i in live.values())
            while pending and len(live)<16:
                i,p = pending[-1]
                if bound+p["reserve"]>CAP:
                    break
                pending.pop()
                bound += p["reserve"]
                live[pool.submit(review,(i,p))] = i
            if not live:
                raise RuntimeError("Stop before exceeding the total cap")
            ready,_ = wait(live,return_when=FIRST_COMPLETED)
            for future in ready:
                i = live.pop(future)
                done[i] = future.result()
                spent += cost(done[i])
                if len(done)%120==0:
                    print(len(done),"verified, peak USD",spent/1e9,flush=True)
                    verify_price()
    assert len(done)==1080 and spent<=CAP
    save(OUT/"flash.json",dict(model=MODEL,votes=[done[i] for i in range(len(jobs))]))
    print("complete",spent/1e9,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paid-shuffled-reviews",action="store_true")
    args = parser.parse_args()
    jobs = packets()
    if args.paid_shuffled_reviews:
        run(jobs)
