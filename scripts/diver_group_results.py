"""Prepare a label-free GroupRank input and validate its recovered output."""
import argparse
import hashlib
import json
from pathlib import Path
from diver_group import MODEL, REV, CODE_SHA, permutation, plan
from score_diver import ROOT, OUTPUT, read, save

CACHE = ROOT/"runs/diver"


def prepare():
    source = read(OUTPUT/"rankings.json")
    rankings = {k:row for b in source.values() for k,row in b["rankings"].items()}
    assert len(rankings)==77
    assert all(len(set(v))==len(v)==100 for v in rankings.values())
    blob = json.dumps(rankings,separators=(",",":")).encode()
    CACHE.mkdir(exist_ok=True,parents=True)
    (CACHE/"input.json").write_bytes(blob)
    print("GroupRank input",hashlib.sha256(blob).hexdigest(),len(blob))
    print("pilot",plan(rankings)[0])


def compare_pilot(result):
    initial = read(OUTPUT/"pilot-default.json")
    for key in ("inputs","model","revision","source","pilot"):
        assert initial[key] == result[key]
    equal_groups = equal_scores = equal_orders = 0
    for k in result["pilot"]:
        a,b = initial["records"][k], result["records"][k]
        assert len(a["groups"]) == len(b["groups"]) == 20
        assert a["prompt"] == b["prompt"]
        for (ids,x),(other,y) in zip(a["groups"],b["groups"]):
            assert ids == other
            equal_groups += int(x == y)
            if x is not None and y is not None:
                equal_scores += sum(i==j for i,j in zip(x,y))
        equal_orders += int(a["order"] == b["order"])
    return dict(initial=initial["batches"][0],equal_groups=equal_groups,
                equal_scores=equal_scores,equal_orders=equal_orders)


def validate(file,check=False):
    result = read(file)
    source = read(OUTPUT/"rankings.json")
    data = json.dumps({k:v for b in source.values() for k,v in b["rankings"].items()},
                      separators=(",",":")).encode()
    assert result["inputs"] == hashlib.sha256(data).hexdigest()
    pilot, other = plan(json.loads(data))
    assert result["pilot"] == pilot
    assert result["model"] == MODEL and result["revision"] == REV and result["source"] == CODE_SHA
    rows = result["records"]
    assert set(rows) == set((pilot+other)[:len(rows)])
    assert sum(b["n"] for b in result["batches"]) == len(rows)
    orders = {}
    for k,r in rows.items():
        assert len(r["groups"]) == 20
        assert r["invalid"] == sum(v is None for _,v in r["groups"])
        assert r["generated"] > 0 and r["prompt"] > 0
        for order, values in r["groups"]:
            assert len(order)==10
            assert values is None or (len(values)==10 and all(0<=v<=10 for v in values))
        for offset in (0,10):
            assert sorted(i for g,_ in r["groups"][offset:offset+10] for i in g)==list(range(100))
        assert r["order"] == permutation(r["groups"])
        orders[k] = r["order"]
    assert sum(b["invalid"] for b in result["batches"])==sum(r["invalid"] for r in rows.values())
    summary = {k:result[k] for k in ("model","revision","source","inputs","pilot","batches")}
    summary["stop"] = result.get("stop",{})
    summary.update({s:sum(r[s] for r in rows.values()) for s in ("prompt","generated","invalid")})
    summary["queries"] = len(rows)
    print(summary)
    if len(rows)==77:
        summary["pilot_comparison"] = compare_pilot(result)
        summary["tokens"] = {k:r["prompt"]+r["generated"] for k,r in rows.items()}
        if check:
            assert summary == read(OUTPUT/"group-stats.json")
            assert orders == read(OUTPUT/"group-order.json")
        else:
            (OUTPUT/"group-records.json").write_bytes((json.dumps(result,separators=(",",":"))+"\n").encode())
            save(OUTPUT/"group-stats.json",summary)
            save(OUTPUT/"group-order.json",orders)
    else:
        if check:
            raise ValueError("Expected all 77 queries")
        print("Incomplete coverage, no aggregate score exported")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.check:
        validate(OUTPUT/"group-records.json",True)
    elif args.validate:
        validate(args.validate)
    else:
        prepare()
