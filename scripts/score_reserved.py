"""Score frozen E5 predictions and build a private local question browser."""
import hashlib
import json
import html
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from librarian.dataset import DOMAINS, histories
from librarian.memory import match, promote
from librarian.evaluation import contributions, ndcg, paired

CACHE = ROOT / "runs/reserved-e5-v1"
OUT = ROOT / "results/reserved-e5-v1"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate():
    contrasts = {}
    static = {}
    fingerprints = {}
    cards = []
    ids = read(ROOT / "data/bright-encoding/ids.json")
    for d in DOMAINS:
        path = ROOT / "data/bright-study" / d
        qs = read(path / "evaluation.json")
        allqs = qs + read(path / "development.json")
        n = len(qs)
        cache = CACHE / (d+".npz")
        data = np.load(cache, allow_pickle=False)
        assert list(data["ids"]) == [q["id"] for q in allqs]
        fingerprints[d] = {"data": digest(path / "evaluation.json"),
                           "documents": str(data["vector_hash"]), "predictions": digest(cache)}
        docs = ids[d+"-documents"]
        lookup = {doc: i for i, doc in enumerate(docs)}
        gold = [set(q["gold_ids"]) for q in allqs]
        ranks = [[docs[j] for j in pool] for pool in data["full_rank"]]
        full = [ndcg(pool, g) for pool, g in zip(ranks, gold)]
        static[d] = dict(total=len(allqs), reserved=n, all_mean=np.mean(full),
                         reserved_mean=np.mean(full[:n]), development_mean=np.mean(full[n:]))
        early = [[docs[j] for j in arr] for arr in data["candidates"]]
        auto = [row[int(np.argmax(v))] if v.max() > 0 else None
                for row,v in zip(early, data["logits"])]
        selected = dict(minilm=auto, first=[row[0] for row in early],
                        oracle3=[next((doc for doc in row if doc in g), None)
                                 for row,g in zip(early, gold)],
                        supplied=[min(gold[i], key=lambda x: hashlib.sha256(
                            ("feedback|"+d+":"+q["id"]+"|"+x).encode()).hexdigest())
                                  for i,q in enumerate(qs)])
        for i, q in enumerate(qs):
            assert not set(early[i]).intersection(q["excluded_ids"])
            assert selected["supplied"][i] in lookup
            title, body = q["query"].strip().split("\n",1)
            cards.append('<details><summary>'+html.escape(d+" "+q["id"]+" | "+title)+
                         '</summary><p>'+html.escape(body)+'</p></details>')
        hist = histories(qs, d)
        known = (hist[:,:,None] == np.arange(n)).any(axis=1)
        for track in ["full","body"]:
            choices = match(data[track+"_sim"], hist)
            orders = [[docs[j] for j in row] for row in data[track+"_rank"][:n]]
            assert all(len(set(r)) == 100 and not set(r).intersection(q["excluded_ids"])
                       for q,r in zip(qs, orders))
            raw = np.array([ndcg(order, g) for order,g in zip(orders, gold)])
            for method, accepted in selected.items():
                delta = np.zeros_like(choices, dtype=float)
                for i, order in enumerate(orders):
                    for j in np.unique(choices[:, i]):
                        if j >= 0 and accepted[j] in order:
                            moved = promote(order, accepted[j])
                            delta[choices[:,i] == j,i] = ndcg(moved,gold[i]) - raw[i]
                x = contributions(delta, known, .5)
                record = dict(raw=contributions(raw,known,.5).mean(), gain=x.mean(),
                              recurring=contributions(delta,known,1).mean(),
                              unfamiliar=contributions(delta,known,0).mean(),
                              matched=float(((choices==np.arange(n)) & known).sum()/known.sum()),
                              accepted=sum(v is not None for v in accepted),
                              correct=sum(v in g for v,g in zip(accepted,gold)))
                contrasts.setdefault((track,method),[]).append((x,record))
    res = {"static":static,"inputs":fingerprints}
    for (track,m), groups in contrasts.items():
        rows = [r for x,r in groups]
        entry = {k:float(np.mean([v[k] for v in rows])) for k in
                 ["raw","gain","recurring","unfamiliar","matched"]}
        entry["score"] = entry["raw"] + entry["gain"]
        entry["ci"] = paired([x for x,r in groups])
        entry["domains"] = dict(zip(DOMAINS, rows))
        res.setdefault(track,{})[m] = entry
        print(track,m,*(round(entry[k],3) for k in ["raw","score","gain","matched"]),
              np.round(entry["ci"],3))
    print(static)
    assert len(cards)==230
    return res,cards


if __name__=="__main__":
    results,cards = evaluate()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"summary.json").write_bytes((json.dumps(results,indent=2,allow_nan=False)+"\n").encode())
    (CACHE/"questions.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<title>BRIGHT | 230 reserved questions</title>
<style>body{max-width:840px;font:17px/1.55 system-ui;margin:4% auto;color:#1a3346}
summary{cursor:pointer;padding:10px;color:#075b63}p{white-space:pre-wrap}
details{border-bottom:1px solid #bad0d6}input{width:96%;padding:10px;font-size:17px}</style>
<h1>BRIGHT | 230 reserved questions</h1>
<p>Biology 77, economics 77, psychology 76. Select a title to read the full question. Passage judgments are hidden.</p>
<input type="search" placeholder="Filter by topic, domain or ID" aria-label="Filter questions">
"""+"".join(cards)+"""<script>document.querySelector('input').oninput=function(){
for(const d of document.querySelectorAll('details')) d.hidden=!d.textContent.toLowerCase().includes(this.value.toLowerCase())
}</script></html>""",encoding="utf8")
