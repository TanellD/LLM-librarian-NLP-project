"""Package only the worker, pinned prompt source and blinded candidate row indices."""
import base64
import hashlib
import json
import zlib
import numpy as np
from score_diver import ROOT,CACHED,OUTPUT,REV,read,save
from score_bright12 import TARGET,TASKS
from diver_group import prompt_strings

OUT = ROOT/"results/bypass-validation"
WORK = ROOT/"runs/bypass-validation"


def prepare():
    reference = read(OUTPUT/"rankings.json")
    inputs = {}
    for d in TASKS[:3]:
        master = read(TARGET/f"{d}.json")
        info = reference[d]["meta"]
        path = CACHED/f"{d}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info["sha256"]
        assert info["revision"]==REV
        for kind in ("examples","documents"):
            assert info[kind]==master["hashes"][f"{d}-{kind}.parquet"]
        dev = reference[d]["rankings"]
        with np.load(path,allow_pickle=False) as z:
            keys = z["keys"].tolist()
            assert sorted(keys)==sorted(r["key"] for r in master["rows"])
            for k,p in zip(keys,z["order"].tolist(),strict=True):
                assert len(set(p))==len(p)==100 and min(p)>=0 and max(p)<master["documents"]
                key = d+":"+k
                if key in dev:
                    assert dev[key]==p
                else:
                    inputs[key]=p
    assert len(inputs)==230
    WORK.mkdir(exist_ok=True,parents=True)
    save(OUT/"candidates.json",inputs)
    prompts = (ROOT/"runs/diver/rerank_groupwise.py").read_bytes()
    prompt_strings(prompts)
    code = (ROOT/"scripts/diver_group.py").read_text(encoding="utf8")
    code = code.replace("requests.get(SRC,timeout=45).content",'Path("prompts.txt").read_bytes()')
    compile(code,"worker.py","exec")
    files = {"input.json":json.dumps(inputs,separators=(",",":")),"worker.py":code,
             "prompts.txt":prompts.decode("utf8")}
    bundle = base64.b64encode(zlib.compress(json.dumps(files).encode(),9)).decode()
    (WORK/"bundle.txt").write_text(bundle)
    print(len(inputs),len(bundle),hashlib.sha256(files["input.json"].encode()).hexdigest())


if __name__=="__main__":
    prepare()
