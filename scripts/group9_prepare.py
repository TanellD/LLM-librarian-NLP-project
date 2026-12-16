"""Verify original DIVER candidates and package only row IDs and pinned code."""
import base64
import hashlib
import random
import json
import zlib
from paired12 import ROOT, DEST, TASKS, read, save, np, validate
from diver_group import prompt_strings, permutation

OUT = ROOT/"results/group9"
WORK = ROOT/"runs/group9"


def prepare():
    folder = ROOT/"runs/diver12/final12"
    pools = {}
    for d in TASKS[3:]:
        info = validate(folder,d,"original")
        assert info == read(DEST/f"{d}.json")["original"]
        with np.load(folder/"original"/f"{d}.npz",allow_pickle=False) as z:
            for key,row in zip(info["keys"],z["order"].tolist(),strict=True):
                pools[d+":"+key] = row
        print(d,len(info["keys"]),flush=True)
    assert len(pools)==1077
    save(OUT/"candidates.json",pools)
    prompts = (ROOT/"runs/diver/rerank_groupwise.py").read_bytes()
    prompt_strings(prompts)
    worker = (ROOT/"scripts/diver_group.py").read_text(encoding="utf8")
    worker = worker.replace("requests.get(SRC,timeout=45).content",'Path("prompts.txt").read_bytes()')
    files = {"input.json":json.dumps(pools,separators=(",",":")),
             "worker.py":worker,"prompts.txt":prompts.decode()}
    WORK.mkdir(exist_ok=True,parents=True)
    bundle = base64.b64encode(zlib.compress(json.dumps(files).encode(),9))
    (WORK/"bundle.txt").write_bytes(bundle)
    print(len(bundle))


def restore():
    """Restore deterministic permutations omitted during transfer and verify byte identity."""
    record = json.loads(zlib.decompress(base64.b64decode((WORK/"out64").read_bytes())))
    digest = record.pop("sha")
    for k,r in record["records"].items():
        rng = random.Random("666|"+k)
        order = list(range(100))
        for offset in (0,10):
            rng.shuffle(order)
            for j in range(10):
                r["groups"][offset+j] = [order[j*10:j*10+10], r["groups"][offset+j]]
        r["order"] = permutation(r["groups"])
    blob = json.dumps(record,separators=(",",":")).encode()
    assert hashlib.sha256(blob).hexdigest()==digest
    (WORK/"group.json").write_bytes(blob)
    print(len(record["records"]),digest)


if __name__=="__main__":
    prepare()
