"""Resume the remaining reviews with a conservative rolling spend limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from flash_diver_pilot import (prepare, send, verify_price, ROOT, OUT as PILOT, MODEL,
                               INPUT, OUTPUT, read, save)

CAP = 6_000_000_000
WORK = ROOT/"runs/flash-diver-full"
OUT = ROOT/"results/flash-diver-full"


def cost(v):
    if min(v["input"],v["output"])<0:
        raise ValueError("Invalid usage")
    return v["input"]*INPUT+v["output"]*OUTPUT


def plan():
    prior = read(PILOT/"votes.json")
    assert prior["model"]==MODEL
    old = prior["votes"]
    assert len(old)==120
    for p,v in zip(prepare(),old,strict=True):
        assert p["sha"]==v["sha"] and p["key"]==v["key"]
    packets = prepare(remaining=True)
    assert len({p["key"] for p in packets+old})==1384
    assert all(len(p["payload"])<900000 for p in packets)
    return sorted(packets,key=lambda x:-x["reserve"]),old


def run(packets,old):
    WORK.mkdir(parents=True,exist_ok=True)
    paths = {WORK/f"{i:03d}.sent":i for i in range(len(packets))}
    if not set(WORK.glob("*.sent")).issubset(paths):
        raise RuntimeError("Unexpected prior reservation")
    done = {}
    for path,i in paths.items():
        if path.exists():
            done[i] = send((i,packets[i]),WORK)
    pending = [i for i in reversed(range(len(packets))) if i not in done]
    verify_price()
    spent = sum(map(cost,done.values()))
    live = {}
    with ThreadPoolExecutor(12) as pool:
        while pending or live:
            bound = spent+sum(packets[i]["reserve"] for i in live.values())
            while pending and len(live)<12:
                i = pending[-1]
                if bound+packets[i]["reserve"]>CAP:
                    break
                pending.pop()
                bound += packets[i]["reserve"]
                live[pool.submit(send,(i,packets[i]),WORK)] = i
            if not live:
                raise RuntimeError("Budget limit reached")
            ready,_ = wait(live,return_when=FIRST_COMPLETED)
            for f in ready:
                i = live.pop(f)
                done[i] = f.result()
                spent += cost(done[i])
                if len(done)%50==0:
                    print("verified",len(done),"peak USD",round(spent/1e9,4),flush=True)
                if len(done)%300==0:
                    verify_price()
    assert len(done)==1264 and spent<=CAP
    save(OUT/"votes.json",dict(model=MODEL,votes=[done[i] for i in range(len(packets))]))
    print("verified",len(done),"peak USD",spent/1e9)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--paid-remaining",action="store_true")
    args = cli.parse_args()
    packets,old = plan()
    if args.paid_remaining:
        run(packets,old)
