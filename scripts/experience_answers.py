"""Blind local audit pack and paired lexical scoring. No network access."""
from collections import Counter
from hashlib import sha256
import csv
import random
from experience import RUN, OUT, json, save, read, rounded
from experience_actual_reader import score
from pipeline import REF, TARGET, compare
from paired12 import CACHE, sha


def build():
    import pyarrow.parquet as pq
    refs = {}
    for d in REF:
        p = CACHE/f"{d}-examples.parquet"
        assert sha(p)==read(TARGET/f"{d}.json")["hashes"][p.name]
        for q in pq.read_table(p,columns=["id","query","gold_answer"]).to_pylist():
            refs[d+":"+q["id"]] = q
    inputs = {x["id"]:x for x in map(json.loads,(RUN/"actual_reader_inputs.jsonl").read_text(encoding="utf8").splitlines())}
    results = {}
    usage = Counter()
    blind = []
    for key in read(OUT/"actual-contexts.json"):
        q = refs[key.rsplit("/",2)[0]]
        uid = sha256(key.encode()).hexdigest()
        r = read(RUN/"generated"/f"{uid}.json")
        inp = inputs[uid]
        assert q["query"]==inp["question"] and r["model"]=="deepseek-v4.1-flash"
        text = r["answer"]
        usage.update(dict(input=r["input"],output=r["output"],truncated=int(r["finish"]=="length")))
        results[key] = compare(text,q["gold_answer"])
        blind.append([uid,q["query"],text,q["gold_answer"],*inp["passages"],"","",""])
    random.Random(20261215).shuffle(blind)
    assert len(blind)==137
    # JSONL preserves the original text. The CSV contains only blind IDs and grading fields.
    with (RUN/"blind.jsonl").open("w",encoding="utf8") as out:
        for uid,q,a,ref,p1,p2,*_ in blind:
            print(json.dumps(dict(id=uid,question=q,answer=a,reference=ref,passages=[p1,p2]),
                             ensure_ascii=False),file=out)
    with (RUN/"ratings.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","correctness_0_1_2","grounding_0_1_2","notes"])
        w.writerows([[x[0],"","",""] for x in blind])
    save(OUT/"generated-contexts.json",dict(usage=dict(usage),scores=results))


if __name__=="__main__":
    import sys
    if "--build" in sys.argv:
        build()
    from experience_actual import run
    from io import StringIO
    f = StringIO()
    run(f)
    data = read(OUT/"generated-contexts.json")
    report = score(list(map(json.loads,f.getvalue().splitlines())),data["scores"])
    if "--check" in sys.argv:
        assert report==read(OUT/"generated.json")
    else:
        save(OUT/"generated.json",report)
    print(data["usage"])
    for k in ("0/base","1/promote","5/majority","10/majority","10/promote"):
        print(k,report["results"][k])
