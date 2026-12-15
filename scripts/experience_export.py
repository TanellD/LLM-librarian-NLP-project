"""Export inspectable rows, candidate pools and costs from the materialized seed."""
import csv
from experience import RUN, OUT, TASKS, read, save, json, sqlite3, STEPS


def run():
    db = sqlite3.connect(RUN/"snapshots.sqlite")
    db.execute("PRAGMA query_only=ON")
    candidates = set()
    # Exact ordered ranking IDs identify pointwise pairs, reranker lists and reader inputs.
    query = """SELECT DISTINCT s.q,s.ranking,r.docs FROM snapshots s
               JOIN rankings r ON s.ranking=r.id ORDER BY s.q,s.ranking"""
    contexts,pairs,sets = set(),set(),set()
    with (RUN/"rankings.jsonl").open("w",encoding="utf8") as f:
        for q,rid,docs in db.execute(query):
            pool = json.loads(docs)
            assert len(set(pool))==len(pool)==100
            assert rid not in candidates
            candidates.add(rid)
            contexts.add((q,*pool[:2]))
            pairs.update((q,x) for x in pool)
            sets.add((q,tuple(sorted(pool))))
            print(json.dumps(dict(q=q,ranking=rid,documents=pool)),file=f)
    counts = dict(rankings=len(candidates),contexts=len(contexts),pairs=len(pairs),sets=len(sets))
    assert counts["contexts"]==sum(read(OUT/"reader.json")["jobs"].values())
    for t in ("histories","snapshots","questions"):
        counts[t] = db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    query = """SELECT q,question,recurring,source,scenario,reviews,method,docs,selected
               FROM dataset WHERE arm='reasoning' AND history=0
               AND ((scenario='static' AND method='base') OR
                    (scenario='flash' AND method='promote') OR
                    (scenario='p80' AND method='majority'))
               ORDER BY q,reviews,scenario"""
    records = list(db.execute(query))
    assert len(records)==8*1384
    with (RUN/"example.jsonl").open("w",encoding="utf8") as f:
        for q,text,rec,src,label,k,method,docs,sel in records:
            print(json.dumps(dict(question_id=q,question=text,recurring=bool(rec),matched_source=src or None,
                     scenario=label,reviews=k,method=method,selected=sel,documents=json.loads(docs)),ensure_ascii=False),file=f)
    db.close()
    with (OUT/"curves.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["arm","scenario","reviews","policy","recurrence","ndcg10","gain"])
        for arm,report in read(OUT/"summary.json").items():
            base = report["results"]["static/0/base"]["rates"]
            for name,row in report["results"].items():
                for rate,score,b in zip((0,10,25,50,75,100),row["rates"],base,strict=True):
                    w.writerow([arm,*name.split("/"),rate,score,round(score-b,7)])
    print(counts)
    save(OUT/"counts.json",counts)


if __name__=="__main__":
    run()
