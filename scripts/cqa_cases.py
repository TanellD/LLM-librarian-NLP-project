"""Reproduce the report's CQADupStack case studies without distributing post text."""
import sys

import numpy as np

from cqa_replay import DOMAINS, OUT, auto_select, fuse, match_prior, ndcg, promote, read, save


def trace_forum(forum):
    data = read(OUT / f"{forum}.json")
    n = len(data["probes"])
    rng = np.random.default_rng(20261213 + DOMAINS.index(forum))
    histories = np.array([rng.permutation(n)[:n // 2] for _ in range(100)])
    _, best, _, _ = match_prior(data, histories)
    selected = [auto_select(ids, logits) for ids, logits in
                zip(data["old"], data["logits"], strict=True)]
    for i, raw in enumerate(data["raw"]):
        order = np.argsort(-np.asarray(data["cosine"][i]), kind="stable")
        fused = fuse([raw[k] for k in order], raw[:20])
        gold = data["gold"][i]
        before = ndcg(fused, gold)
        for j in np.unique(best[:, i]):
            if j < 0 or selected[j] not in raw[:10]:
                continue
            doc = selected[j]
            promoted = promote(fused, doc)
            after = ndcg(promoted, gold)
            if before == after:
                continue
            hits = np.flatnonzero(best[:, i] == j)
            yield dict(forum=forum, probe=data["probes"][i], key=data["earlier"][j],
                       same_issue=bool(i == j), choice=doc, gold=gold,
                       raw_rank=raw.index(doc) + 1, fused_rank=fused.index(doc) + 1,
                       gold_before=[fused.index(x)+1 for x in gold if x in fused],
                       gold_after=[promoted.index(x)+1 for x in gold if x in promoted],
                       first_history=int(hits[0]+1), histories=len(hits),
                       before=round(before, 6), after=round(after, 6))


if __name__ == "__main__":
    rows = [row for forum in DOMAINS for row in trace_forum(forum)]
    path = OUT / "cases.json"
    if "--check" in sys.argv:
        assert rows == read(path)
    else:
        save(path, rows)
    print("Distinct probes with at least one nonzero change:",
          len({(r["forum"], r["probe"]) for r in rows}))
    for label, direction in [("improved", 1), ("declined", -1)]:
        subset = [r for r in rows if direction * (r["after"] - r["before"]) > 0]
        print(label, len(subset), "probe-key pairs,", sum(r["histories"] for r in subset),
              "unweighted observations")
