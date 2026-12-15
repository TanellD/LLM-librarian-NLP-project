"""Local extractive control, without fitting on reference answers."""
from collections import Counter
from math import sqrt
import re

from paired12 import CACHE, sha
from pipeline import (ARMS, REF, TASKS, OUT, TARGET, setup, variants, context,
                      read, save, normalize, compare)


def extract(question, passages):
    q = Counter(normalize(question))
    best, answer = -1, ""
    for passage in passages:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage):
            tokens = normalize(sentence)[:64]
            if not tokens:
                continue
            counts = Counter(tokens)
            # Query norm is constant. Earlier sentences win exact ties.
            score = sum(q[t]*n for t,n in counts.items())/sqrt(sum(n*n for n in counts.values()))
            if score > best:
                best, answer = score, " ".join(tokens)
    return answer


def run():
    import pyarrow.parquet as pq
    scores = {}
    for d in REF:
        paths = [CACHE/f"{d}-{kind}.parquet" for kind in ("examples","documents")]
        meta = read(TARGET/f"{d}.json")
        assert all(sha(p)==meta["hashes"][p.name] for p in paths)
        qs = {d+":"+q["id"]:q for q in pq.read_table(paths[0],columns=["id","query","gold_answer"]).to_pylist()}
        docs = pq.read_table(paths[1],columns=["content"])["content"]
        for arm in (ARMS if d in TASKS[:3] else ARMS[:2]):
            rows,_,choices,sel = setup(d,arm)
            for i,_,pool in variants(rows,choices,sel):
                key = rows[i]["key"]
                k = context(key,pool)
                if k not in scores:
                    q = qs[key]
                    assert q["gold_answer"].strip() not in ("","N/A")
                    answer = extract(q["query"],[docs[x].as_py() for x in pool[:2]])
                    scores[k] = compare(answer,q["gold_answer"])
        del docs
        print(d,len(scores),flush=True)
    save(OUT/"extractive.json",dict(model="sentence-tf-cosine-64",scores=scores))


if __name__=="__main__":
    run()
