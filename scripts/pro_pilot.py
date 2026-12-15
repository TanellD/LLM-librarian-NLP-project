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


def execute(packets,retry_denied=False):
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
    def folder(i):
        return retry if i in denied else WORK
    for i in denied:
        if read(WORK/f"{i:03d}.sent")!=dict(sha=packets[i]["sha"],reserve=packets[i]["reserve"]):
            raise RuntimeError("Original reservation mismatch")
    prior = sum(packets[i]["reserve"] for i in denied)
    def review(i):
        return send((i,packets[i]),folder(i),MODEL,INPUT,OUTPUT)
    done = {i:review(i) for i in markers.values() if (folder(i)/f"{i:03d}.sent").exists()}
    pending = [i for i in range(120) if i not in done]
    verify_price(MODEL,PRICE_HASH)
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
