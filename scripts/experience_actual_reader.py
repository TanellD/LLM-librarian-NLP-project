"""Score a fixed extractive reader on archived Flash prefixes and prepare blind generation jobs."""
from experience import TASKS, RUN, OUT, read, save, json, np, rounded, paired
from pipeline import TARGET, REF, compare, context
from pipeline_extract import extract
from paired12 import CACHE, sha
from collections import defaultdict


def inputs(rows):
    import pyarrow.parquet as pq
    from hashlib import sha256
    scores = {}
    with (RUN/"actual_reader_inputs.jsonl").open("w",encoding="utf8") as out:
        for d in REF:
            paths = [CACHE/f"{d}-{s}.parquet" for s in ("examples","documents")]
            meta = read(TARGET/f"{d}.json")
            assert all(sha(p)==meta["hashes"][p.name] for p in paths)
            qs = {d+":"+r["id"]:r for r in pq.read_table(paths[0],columns=["id","query","gold_answer"]).to_pylist()}
            docs = pq.read_table(paths[1],columns=["content"])["content"]
            for row in rows:
                q = row["q"]
                if q not in qs:
                    continue
                key = context(q,row["documents"])
                if key in scores:
                    continue
                query = qs[q]["query"]
                passages = [docs[i].as_py() for i in row["documents"][:2]]
                scores[key] = compare(extract(query,passages),qs[q]["gold_answer"])
                print(json.dumps(dict(id=sha256(key.encode()).hexdigest(),question=query,
                    passages=passages),ensure_ascii=False),file=out)
            del docs
    save(OUT/"actual-contexts.json",scores)
    return scores


def score(rows,scores):
    by = defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
    for row in rows:
        q = row["q"]
        if q.partition(":")[0] not in REF:
            continue
        key = context(q,row["documents"])
        vals = scores[key]
        by[f'{row["reviews"]}/{row["method"]}'][q] += row["mass"]*np.array([*vals,1.])
    keys = sorted(by["0/base"])
    assert len(keys)==70
    result = {}
    for method,values in by.items():
        assert sorted(values)==keys
        v = np.stack([values[q] for q in keys])
        np.testing.assert_allclose(v[:,2],1.)
        r = dict(token_f1=v[:,0].mean(),lcs=v[:,1].mean())
        for label,base in (("base","0/base"),("single","1/promote")):
            diff = (v[:,0]-[by[base][q][0] for q in keys]).reshape(7,10)
            r[label] = dict(gain=diff.mean(),ci=paired(diff))
        result[method] = r
    return rounded(dict(n=len(keys),contexts=len(scores),results=result))


if __name__=="__main__":
    import sys
    rows = [json.loads(s) for s in (RUN/"actual.jsonl").read_text().splitlines()]
    if "--check" in sys.argv:
        assert score(rows,read(OUT/"actual-contexts.json"))==read(OUT/"actual-reader.json")
    else:
        report = score(rows,inputs(rows))
        save(OUT/"actual-reader.json",report)
        print(report["contexts"],report["results"]["5/majority"])
