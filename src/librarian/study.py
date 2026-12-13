"""Recompute the paper tables from frozen retrieval and review inputs."""
import numpy as np

from .evaluation import contributions, ndcg, paired
from .feedback import majority, review
from .memory import match, promote


def replay(block, choices, events, expanded=False, allow_insert=False):
    rows = block["queries"]
    raw = np.empty(len(rows))
    scores = np.zeros_like(choices, dtype=float)
    for i, row in enumerate(rows):
        pool = row["nvidia"]
        gold = row["positive"] + (row["extra"] if expanded else [])
        raw[i] = ndcg(pool, gold)
        scores[:, i] = raw[i]
        for j in np.unique(choices[:, i]):
            if j < 0:
                continue
            delta = 0.0
            for doc, prob in events[j]:
                if doc is None or (doc not in pool and not allow_insert):
                    continue
                order = promote(pool, doc) if doc in pool else [doc] + pool
                delta += prob * (ndcg(order, gold) - raw[i])
            scores[choices[:, i] == j, i] += delta
    return raw, scores


def study(data, config):
    matches = {d: match(block["similarities"], hist, config["margin"])
               for d, (block, hist, _) in data.items()}

    def evaluate(policy, control=None, recurrence=.5, expanded=False, allow_insert=False):
        diffs, baselines, checks, listed, unlisted = [], [], 0, 0, 0
        for d, (block, hist, known) in data.items():
            events = []
            for row in block["queries"]:
                options, cost = policy(row)
                checks += cost
                events.append(options)
                for doc, prob in options:
                    if doc is not None:
                        if doc in row["positive"]:
                            listed += prob
                        else:
                            unlisted += prob
            choices = np.array(block["controls"][control]) if control else matches[d]
            if choices.shape != known.shape or not np.all(
                (choices == -1) | (choices[:, :, None] == hist[:, None, :]).any(axis=2)
            ):
                raise ValueError("A memory choice is outside its history")
            raw, scores = replay(block, choices, events, expanded, allow_insert)
            baselines.append(contributions(raw, known, recurrence).mean())
            diffs.append(contributions(scores - raw, known, recurrence))
        gain = np.mean([x.mean() for x in diffs])
        base = np.mean(baselines)
        return dict(nvidia=base, score=base+gain, gain=gain, ci=paired(diffs),
                    listed=listed, unlisted=unlisted, expected_checks=checks)

    def resolved(row):
        return [(row["resolved"], 1)], 0

    def panel(row):
        return [(majority(row), 1)], 0

    results = {
        "baselines": {name: evaluate(resolved, control=name, allow_insert=True)
                      for name in ("exact", "tfidf", "bm25", "cosine", "margin")},
        "memory": {"resolved": evaluate(resolved, allow_insert=True),
                   "resolved_top100": evaluate(resolved), "three_checks": evaluate(review)},
        "feedback": {},
        "recurrence": {str(p): evaluate(review, recurrence=p) for p in config["traffic"]},
        "automated": {"official": evaluate(panel), "pooled": evaluate(panel, expanded=True)},
        "ablations": {
            "original_three": evaluate(lambda r: review(r, source="original")),
            "unchecked": evaluate(lambda r: ([(r["generated"][0], 1)], 0)),
            "generated_ten": evaluate(lambda r: review(r, cap=10)),
        },
    }
    for fp, fn in config["errors"]:
        results["feedback"][f"{fp}/{fn}"] = evaluate(
            lambda r: review(r, false_accept=fp, false_reject=fn))
    return results
