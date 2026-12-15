"""Router.cheap only. Offline preflight unless --paid-pilot is explicit."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from flash_diver_pilot import ROOT, OUT as FLASH, prepare, verify_price, digest, read, save, send

MODEL = "deepseek-v4-pro-0813"
PRICE_HASH = "fb96c29afdb4d14fc150d68accc663b30d943cec6a2bbe56d87751a85629eb9d"
WORK = ROOT/"runs/pro-diver-pilot"
OUT = ROOT/"results/pro-diver-pilot"
INPUT,OUTPUT = 1320,3960
CAP = 20_000_000_000
MULTIPLIER = 9
SERVED = "deepseek-v4-pro"
SERVED_HASH = "a8b9e5a1b2b91885ca5ed2a4c0bdd5175d6d6b418c15203386989127457ba011"


def plan():
    prior = read(FLASH/"votes.json")["votes"]
    packets = []
    for p,v in zip(prepare(),prior,strict=True):
        assert p["sha"]==v["sha"] and p["key"]==v["key"]
        body = json.loads(p["payload"])
        body["model"] = MODEL
        payload = json.dumps(body,ensure_ascii=False,separators=(",",":")).encode()
        packets.append(dict(key=p["key"],sha=digest(payload),payload=payload,
                            reserve=(len(payload)+1024)*INPUT+body["max_tokens"]*OUTPUT))
    assert len(packets)==120
    return sorted(packets,key=lambda p:-p["reserve"])


def check_source(prices):
    sources = [s for s in prices["routing_sources"] if s["family"]=="deepseek"
               and s["status"]=="active" and MODEL in s["models"]]
    if len(sources)!=1 or sources[0]["tier"]!="deepseek-lastresort":
        raise RuntimeError("Unexpected Pro route")
    served = next(x for x in prices["data"] if x["model_name"]==SERVED)
    if digest(json.dumps(served,sort_keys=True).encode())!=SERVED_HASH:
        raise RuntimeError("Underlying Pro pricing changed")
    for s in sources:
        rates = [v for v in s["model_discounts"] if v["model"]==MODEL]
        if len(rates)!=1 or rates[0].get("served_by_model")!=SERVED:
            raise RuntimeError("Pro mapping changed")
        if rates[0]["price_multiplier"]!=MULTIPLIER or rates[0]["price_ratio"]!=.45:
            raise RuntimeError("Source-specific pricing changed")


def execute(packets,retry_denied=False):
    from concurrent.futures import wait, FIRST_COMPLETED
    check_source(verify_price(MODEL,PRICE_HASH))
    if len(packets)!=120:
        raise RuntimeError("Unexpected pilot size")
    WORK.mkdir(parents=True,exist_ok=True)
    pending = []
    done = {}
    spent = 100_000_000  # prior connectivity checks
    # Keep a separate ledger entry for every attempt, including failed ones.
    # Explicit source denials (HTTP 403, 429 or 503). Other unresolved requests
    # retain their entire reservation, even if a later attempt succeeds.
    denied = {"000.sent","119.sent","after-routing-change/119.sent","recovery/026.sent",
              "batch-1/081.sent"}
    attempts = [0]*len(packets)
    for marker in WORK.rglob("*.sent"):
        i = int(marker.stem)
        attempts[i] += 1
        p = packets[i]
        entry = read(marker)
        if entry["sha"]!=p["sha"] or entry["reserve"]<p["reserve"]:
            raise RuntimeError("Reservation mismatch")
        if not marker.with_suffix(".json").exists():
            if not retry_denied:
                raise RuntimeError("Unresolved reservation")
            if marker.relative_to(WORK).as_posix() in denied or marker.with_suffix(".rejected").exists():
                continue
            spent += MULTIPLIER*entry["reserve"]
            continue
        if i in done:
            raise RuntimeError("Duplicate response")
        done[i] = send((i,dict(p,reserve=entry["reserve"])),marker.parent,MODEL,INPUT,OUTPUT)
        spent += settled_charge(done[i],marker)
    pending = [i for i in reversed(range(120)) if i not in done]
    live = {}
    cooldown = 0
    failures = 0
    with ThreadPoolExecutor(5) as pool:
        while pending or live:
            if not live and time.monotonic()<cooldown:
                time.sleep(cooldown-time.monotonic())
            reserved = spent+sum(v[1] for v in live.values())
            while pending and len(live)<5 and time.monotonic()>=cooldown:
                i = pending[-1]
                p = packets[i]
                # Additional room for hidden reasoning billed beyond the response limit.
                p = dict(p,reserve=p["reserve"]+16384*OUTPUT)
                limit = MULTIPLIER*p["reserve"]
                if reserved+limit>CAP:
                    break
                pending.pop()
                reserved += limit
                attempts[i] += 1
                folder = WORK/f"batch-{attempts[i]}"
                folder.mkdir(exist_ok=True)
                live[pool.submit(send,(i,p),folder,MODEL,INPUT,OUTPUT)] = (i,limit,folder)
            if not live:
                raise RuntimeError("Budget reached")
            ready,_ = wait(live,return_when=FIRST_COMPLETED)
            for f in ready:
                i,limit,folder = live.pop(f)
                try:
                    done[i] = f.result()
                except RuntimeError as exc:
                    if not isinstance(exc.args[0],tuple) or exc.args[0][0] not in (429,503):
                        raise
                    if exc.args[0][0]==503 and "temporarily unavailable on the current source" not in exc.args[0][1]:
                        raise
                    save(folder/f"{i:03d}.rejected",dict(http=exc.args[0][0]))
                    failures += 1
                    if failures>=6:
                        raise
                    pending.insert(0,i)
                    cooldown = time.monotonic()+min(120,30*failures)
                    print("rate limited; backing off",failures,flush=True)
                    continue
                spent += settled_charge(done[i],folder/f"{i:03d}.sent")
                if len(done)%10==0:
                    print("verified",len(done),"ledger",round(spent/1e9,4),flush=True)
    assert len(done)==120 and spent<=CAP
    save(OUT/"votes.json",dict(model=MODEL,served_by_model=SERVED,source="deepseek-lastresort",
                               votes=[done[i] for i in range(120)]))


def charge(v):
    return MULTIPLIER*(INPUT*v["input"]+OUTPUT*v["output"])


def settled_charge(v,marker):
    # The two pinned tariff hashes specify peak windows 01-04 and 06-10 UTC.
    # Only apply the discount inside this run's verified off-peak afternoon.
    # Pending calls and missing responses retain the full peak reservation.
    start,stop = [datetime.fromtimestamp(p.stat().st_mtime,timezone.utc)
                  for p in (marker,marker.with_suffix(".json"))]
    verified = (datetime(2026,12,15,15,tzinfo=timezone.utc) <= start <= stop
                < datetime(2026,12,15,23,tzinfo=timezone.utc))
    return charge(v)//2 if verified else charge(v)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--paid-pilot",action="store_true")
    cli.add_argument("--retry-source-denials",action="store_true")
    args = cli.parse_args()
    packets = plan()
    print("Pro pilot validated",len(packets))
    if args.paid_pilot:
        execute(packets,args.retry_source_denials)
