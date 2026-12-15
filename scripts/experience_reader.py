"""Create deduplicated reader jobs from the first simulation seed and score a local control."""
from collections import defaultdict
import json
import sqlite3
from experience import OUT, RUN, TASKS, setup, events, np, read, save, rounded, paired
from pipeline import REF, TARGET, compare, context
from pipeline_extract import extract
from paired12 import CACHE, sha


def build():
    import pyarrow.parquet as pq
    db = sqlite3.connect(RUN/"snapshots.sqlite")
    assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    rankings = {k:json.loads(v) for k,v in db.execute("select id,docs from rankings")}
    scores = {}
    stats = {}
    jobs = RUN/"reader_inputs.jsonl"
    with jobs.open("w",encoding="utf8") as f:
        for d in TASKS:
            paths = [CACHE/f"{d}-{s}.parquet" for s in ("examples","documents")]
            meta = read(TARGET/f"{d}.json")
            assert all(sha(p)==meta["hashes"][p.name] for p in paths)
            qs = {d+":"+r["id"]:r for r in pq.read_table(paths[0],columns=["id","query","gold_answer"]).to_pylist()}
            docs = pq.read_table(paths[1],columns=["content"])["content"]
            unique = {}
            for q,rid in db.execute("select distinct q,ranking from snapshots where q like ?",(d+":%",)):
                pool = rankings[rid]
                unique[context(q,pool)] = q,pool[:2]
            stats[d] = len(unique)
            for k,(q,ids) in sorted(unique.items()):
                query = qs[q]["query"]
                refs = qs[q]["gold_answer"].strip()
                passages = [docs[i].as_py() for i in ids]
                # No labels, method names, histories or reference answers go to the reader.
                print(json.dumps(dict(key=k,question=query,passages=passages),ensure_ascii=False),file=f)
                if d in REF:
                    assert refs not in ("","N/A")
                    scores[k] = compare(extract(query,passages),refs)
            del docs
    db.close()
    print(stats,sum(stats.values()),len(scores))
    save(OUT/"reader.json",dict(jobs=stats,scores=scores))


def evaluate(scores):
    db = sqlite3.connect(RUN/"snapshots.sqlite")
    rankings = {k:json.loads(v) for k,v in db.execute("select id,docs from rankings")}
    report = {}
    for arm,domains in (("reasoning",REF),("group",TASKS[:3])):
        vectors = defaultdict(list)
        for d in domains:
            rows,known,matches,_ = setup(d,arm)
            n = len(rows)
            weights = {(rows[i]["key"],rows[j]["key"] if j>=0 else ""):(i,n*w.mean())
                       for i,j,w in events(known,matches)}
            by_method = defaultdict(lambda:np.zeros((n,3)))
            for q,src,label,k,method,rid in db.execute(
                    "SELECT q,source,scenario,reviews,method,ranking FROM snapshots WHERE arm=? AND q LIKE ?",
                    (arm,d+":%")):
                i,w = weights[q,src]
                token,lcs = scores[context(q,rankings[rid])]
                by_method[f"{label}/{k}/{method}"][i] += (w*token,w*lcs,w)
            for name,v in by_method.items():
                np.testing.assert_allclose(v[:,2].mean(),1.)
                vectors[name].append(v[:,:2])
        report[arm] = {}
        for name,vs in vectors.items():
            assert len(vs)==len(domains)
            diffs = [a[:,0]-b[:,0] for a,b in zip(vs,vectors["static/0/base"],strict=True)]
            r = dict(token_f1=np.mean([v[:,0].mean() for v in vs]),lcs=np.mean([v[:,1].mean() for v in vs]),
                     gain=np.mean([x.mean() for x in diffs]))
            if name in ("flash/1/inject","flash/1/promote","flash/1/route","p80/5/majority",
                        "p80/10/majority","oracle/1/inject","p80/5/route","p80-shared/5/majority"):
                r["ci"] = paired(diffs)
            report[arm][name] = r
    db.close()
    return rounded(report)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--build",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if args.build:
        build()
    report = evaluate(read(OUT/"reader.json")["scores"])
    if args.check:
        assert report==read(OUT/"extractive.json")
    else:
        save(OUT/"extractive.json",report)
    print(report["reasoning"]["flash/1/promote"])
