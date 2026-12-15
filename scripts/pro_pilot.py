"""Router.cheap only. Offline preflight unless --paid-pilot is explicit."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from flash_diver_pilot import ROOT, OUT as FLASH, prepare, verify_price, digest, read, save, send

MODEL = "deepseek-v4-pro-0813"
PRICE_HASH = "fb96c29afdb4d14fc150d68accc663b30d943cec6a2bbe56d87751a85629eb9d"
WORK = ROOT/"runs/pro-diver-pilot"
OUT = ROOT/"results/pro-diver-pilot"
INPUT,OUTPUT = 1320,3960
CAP = 2_000_000_000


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
    if not sources:
        raise RuntimeError("Pro 0813 unavailable")
    for s in sources:
        rates = [v for v in s["model_discounts"] if v["model"]==MODEL]
        if len(rates)!=1 or rates[0].get("served_by_model",MODEL)!=MODEL:
            raise RuntimeError("Source cannot verify exact Pro 0813 model")
        if rates[0]["price_multiplier"]!=1 or s["relative_price_numerator"]!=s["relative_price_denominator"]:
            raise RuntimeError("Source-specific pricing requires new budget validation")


def execute(packets,retry_denied=False):
    check_source(verify_price(MODEL,PRICE_HASH))
    WORK.mkdir(parents=True,exist_ok=True)
    markers = {WORK/f"{i:03d}.sent":i for i in range(120)}
    if len(packets)!=120 or not set(WORK.glob("*.sent")).issubset(markers):
        raise RuntimeError("Unexpected reservations")
    denied = {i for path,i in markers.items() if path.exists() and not path.with_suffix(".json").exists()}
    if denied and (not retry_denied or denied!={0,119}):
        raise RuntimeError("Check the two source denials and pricing before explicitly retrying")
    retry = WORK/"after-routing-change"
    if denied:
        retry.mkdir(exist_ok=True)
    if any(p.name not in {f"{i:03d}.sent" for i in denied} for p in retry.glob("*.sent")):
        raise RuntimeError("Unexpected retry reservation")
    extra = retry/"second-source-check"
    second_denial = retry/"119.sent"
    unresolved = second_denial.exists() and not second_denial.with_suffix(".json").exists()
    if unresolved:
        if read(second_denial)!=dict(sha=packets[119]["sha"],reserve=packets[119]["reserve"]):
            raise RuntimeError("Retry reservation mismatch")
        extra.mkdir(exist_ok=True)
    if any(p.name!="119.sent" or not unresolved for p in extra.glob("*.sent")):
        raise RuntimeError("Unexpected second retry reservation")
    def folder(i):
        if unresolved and i==119:
            return extra
        return retry if i in denied else WORK
    for i in denied:
        if read(WORK/f"{i:03d}.sent")!=dict(sha=packets[i]["sha"],reserve=packets[i]["reserve"]):
            raise RuntimeError("Original reservation mismatch")
    prior = sum(packets[i]["reserve"] for i in denied)
    if unresolved:
        prior += packets[119]["reserve"]
    def review(i):
        return send((i,packets[i]),folder(i),MODEL,INPUT,OUTPUT)
    done = {i:review(i) for i in markers.values() if (folder(i)/f"{i:03d}.sent").exists()}
    pending = [i for i in range(120) if i not in done]
    with ThreadPoolExecutor(6) as pool:
        while pending:
            spent = prior+sum(v["input"]*INPUT+v["output"]*OUTPUT for v in done.values())
            batch = pending[:6 if done else 1]
            while batch and spent+sum(packets[i]["reserve"] for i in batch)>CAP:
                batch.pop()
            if not batch:
                raise RuntimeError("Budget reached")
            done.update(zip(batch,pool.map(review,batch),strict=True))
            del pending[:len(batch)]
            print("verified",len(done),flush=True)
    save(OUT/"votes.json",dict(model=MODEL,votes=[done[i] for i in range(120)]))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--paid-pilot",action="store_true")
    cli.add_argument("--retry-source-denials",action="store_true")
    args = cli.parse_args()
    packets = plan()
    print("Pro pilot validated",len(packets))
    if args.paid_pilot:
        execute(packets,args.retry_source_denials)
