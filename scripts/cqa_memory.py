"""Reproduce the CQADupStack memory comparisons from model outputs on CPU."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cqa_replay import (DOMAINS, OUT as BASE, auto_select, contributions, fuse,
                        match_prior, ndcg, promote, read)

OUT = BASE.parent / "cqa-memory"
SEED = 20261213
DRAWS = 10000
# Ascending permissiveness. An explicit off option wins a tie, then the larger cutoff.
CUTS = np.r_[np.inf, np.arange(100, 69, -1) / 100]
FIXED = ("fusion", "librarian", "no_margin", "erm", "mean", "matched_list",
         "matched_reviewed_list", "raw_match_pct", "key_update_pct")
TUNED = ("proximity", "reviewed_cache")
NAMES = FIXED + TUNED + tuple(k + "_hit_pct" for k in TUNED)


def nearest_available(data, hist):
    """A list cache can serve a hit even if just one item predates the probe."""
    times = np.asarray(data["earlier"])
    probes = np.asarray(data["probes"])
    sim = np.asarray(data["sim"])
    before = times[hist]
    winner = np.full((len(hist), len(probes)), -1, int)
    score = np.full(winner.shape, -np.inf)
    for i, t in enumerate(probes):
        vals = np.where(before < t, sim[i, hist], -np.inf)
        cols = np.argmax(vals, axis=1)
        rows = np.arange(len(hist))
        score[:, i] = np.minimum(1., vals[rows, cols])
        ok = np.isfinite(score[:, i])
        winner[ok, i] = hist[rows[ok], cols[ok]]
    return winner, score


def expansion_weights(gram, j, spans):
    """Adapt Hu et al. (5)-(7), normalizing over the positive gains only."""
    if not spans:
        return {}
    g = gram
    cols = np.asarray(spans)
    norm = np.sqrt(g[0, 0] + g[cols, cols] + 2*g[0, cols])
    gains = (g[j, 0] + g[j, cols]) / norm - g[j, 0]
    keep = gains > 0
    if not keep.any():
        return {}
    weights = np.exp(gains[keep])
    weights /= weights.sum()
    return dict(zip(cols[keep], weights * gains[keep], strict=True))


def updated_key(gram, gains, active, mean):
    """Coefficients of the normalized key in the archived vector basis."""
    v = np.zeros(len(gram))
    v[0] = 1
    if mean:
        v[np.asarray(active)+1] = 1 / len(active)
    else:
        totals = defaultdict(float)
        for j in active:
            for key, gain in gains[j].items():
                totals[key] += gain
        if not totals:
            return None
        for key in sorted(totals, key=lambda x: (-totals[x], x))[:2]:
            v[key] = 1
    return v / np.sqrt(v @ gram @ v)


def index_updates(data, hist, blocks, selections):
    """Build E5 updates only for affected candidates, keyed by probe and history."""
    all_writes = defaultdict(list)
    for j, doc in enumerate(selections):
        if doc is not None:
            all_writes[doc].append(j)
    assert {b["doc"]: b["keys"] for b in blocks} == dict(all_writes)
    assert len(all_writes) == len(blocks)
    mask = np.zeros((len(hist), len(selections)), dtype=bool)
    mask[np.arange(len(hist))[:, None], hist] = True
    dates = np.asarray(data["earlier"])
    changes = defaultdict(list)
    for b in blocks:
        doc, keys = b["doc"], b["keys"]
        g = np.asarray(b["gram"])
        assert np.allclose(g.diagonal(), 1) and np.allclose(g, g.T)
        assert len(b["spans"]) == len(keys)
        gains = [expansion_weights(g, j+1, spans) for j, spans in enumerate(b["spans"])]
        assert b["rows"] == [i for i, r in enumerate(data["raw"]) if doc in r]
        cache = {}
        for i, products in zip(b["rows"], b["products"], strict=True):
            col = data["raw"][i].index(doc)
            assert abs(products[0] - data["cosine"][i][col]) < 5e-5
            eligible = mask[:, keys] & (dates[keys] < data["probes"][i])
            patterns, inv = np.unique(eligible, axis=0, return_inverse=True)
            for z, active in enumerate(patterns):
                inds = tuple(np.flatnonzero(active))
                if not inds:
                    continue
                if inds not in cache:
                    cache[inds] = tuple(updated_key(g, gains, inds, avg) for avg in (False, True))
                rows = np.flatnonzero(inv.reshape(-1) == z)
                for k, vec in enumerate(cache[inds]):
                    if vec is not None:
                        changes[k, i].append((rows, col, float(products @ vec)))
    return changes


def ranking(raw, cos):
    order = np.argsort(-np.asarray(cos), kind="stable")
    return fuse([raw[z] for z in order], raw[:20])


def apply_updates(raw, cos, edits, gold, base, count):
    values = np.full(count, base)
    changed = np.zeros(count, bool)
    if edits:
        scores = np.tile(cos, (count, 1))
        for rows, col, value in edits:
            scores[rows, col] = value
            changed[rows] = True
        unique, inv = np.unique(scores[changed], axis=0, return_inverse=True)
        vals = [ndcg(ranking(raw, s), gold) for s in unique]
        values[changed] = np.asarray(vals)[inv.reshape(-1)]
    return values, changed


def forum(d, inputs):
    data = read(BASE / (d + ".json"))
    archive = read(inputs / (d + ".json"))
    digest = hashlib.sha256((BASE / (d + ".json")).read_bytes()).hexdigest()
    if archive["source"] != digest:
        raise ValueError(f"{d}: input archive is paired with different CQADupStack rankings")
    n = len(data["probes"])
    assert len(set(data["earlier"])) == len(set(data["probes"])) == n
    rng = np.random.default_rng(SEED + DOMAINS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known, matched, closest, _ = match_prior(data, hist)
    nearest, sim = nearest_available(data, hist)
    assert np.all(nearest[closest >= 0] == closest[closest >= 0])
    pick = [auto_select(r, v) for r, v in zip(data["old"], data["logits"], strict=True)]
    cached = archive["lists"]
    assert len(cached) == n
    excluded = set(data["earlier"])
    for j, row in enumerate(cached):
        assert set(data["old"][j]) <= set(row) and len(row) == len(set(row)) <= 100
        assert max(row) < data["earlier"][j]
        assert excluded.isdisjoint(row)
    reviewed = [promote(r, p) for r, p in zip(cached, pick, strict=True)]
    changes = index_updates(data, hist, archive["blocks"], pick)
    cols = {k: np.zeros_like(known, float) for k in (*FIXED, *TUNED)}
    cols["raw_match_pct"] = 100. * (matched >= 0)
    for i, raw in enumerate(data["raw"]):
        gold, cos = data["gold"][i], data["cosine"][i]
        assert len(raw) == len(set(raw)) == len(cos) == 100
        assert gold and max(raw + gold) < data["probes"][i] and excluded.isdisjoint(raw + gold)
        fused = ranking(raw, cos)
        base = ndcg(fused, gold)
        for name in ("fusion", "librarian", "no_margin", "matched_list",
                     "matched_reviewed_list", *TUNED):
            cols[name][:, i] = base
        for j in np.unique(nearest[:, i]):
            if j < 0:
                continue
            assert data["earlier"][j] < data["probes"][i]
            hit = nearest[:, i] == j
            accepted = matched[:, i] == j
            cols["proximity"][hit, i] = ndcg(cached[j], gold)
            cols["reviewed_cache"][hit, i] = ndcg(reviewed[j], gold)
            cols["matched_list"][accepted, i] = ndcg(cached[j], gold)
            cols["matched_reviewed_list"][accepted, i] = ndcg(reviewed[j], gold)
            if pick[j] in raw[:10]:
                move = ndcg(promote(fused, pick[j]), gold)
                cols["librarian"][accepted, i] = move
                cols["no_margin"][closest[:, i] == j, i] = move
        for z, method in enumerate(("erm", "mean")):
            vals, flags = apply_updates(raw, cos, changes[z, i], gold, base, len(hist))
            cols[method][:, i] = vals
            if z == 0:
                cols["key_update_pct"][:, i] = 100 * flags
    fixed = [contributions(cols[k], known, .5) for k in FIXED]
    # For cache hits return the whole earlier list. The cache is never warmed by test probes.
    grid = [[] for _ in range(3)]
    for cutoff in CUTS:
        hit = sim >= cutoff
        for z, k in enumerate(TUNED):
            grid[z].append(contributions(np.where(hit, cols[k], cols["fusion"]), known, .5))
        grid[2].append(contributions(100. * hit, known, .5))
    result = np.vstack([*fixed, *[np.asarray(x) for x in grid]]).T
    ref = read(BASE / "summary.json")["rates"]["50"]["domains"][d]
    for z, k in enumerate(["base", "selective", "nearest"]):
        np.testing.assert_allclose(result[:, z].mean(), ref[k], atol=1e-7, rtol=0)
    return result


def select(fold_scores):
    """Input dimensions are draws, forums, statistics. Refit on the other forums."""
    n = len(FIXED)
    grid = fold_scores[:, :, n:].reshape(*fold_scores.shape[:2], 3, len(CUTS))
    # Explicit exclusion keeps a forum's test scores out of its own threshold choice.
    train = np.stack([np.delete(grid[:, :, :2], i, axis=1).mean(1)
                      for i in range(grid.shape[1])], axis=1)
    cuts = np.argmax(train.round(12), axis=-1)
    score = np.take_along_axis(grid[:, :, :2], cuts[..., None], axis=-1)[..., 0]
    hits = np.take_along_axis(grid[:, :, 2], cuts, axis=-1)
    return np.concatenate([fold_scores[:, :, :n], score, hits], axis=-1), cuts


def resample(groups):
    rng = np.random.default_rng(SEED)
    cube = np.empty((DRAWS+1, len(groups), groups[0].shape[1]))
    for col, v in enumerate(groups):
        n = len(v)
        cube[0, col] = v.mean(0)
        for start in range(1, DRAWS+1, 250):
            ids = rng.integers(0, n, size=(min(250, DRAWS+1-start), n))
            # Multiplicities preserve all arms and all history outcomes for one question.
            weights = np.zeros((len(ids), n))
            np.add.at(weights, (np.arange(len(ids))[:, None], ids), 1.)
            cube[start:start+len(ids), col] = (weights / n) @ v
    return cube


def report(groups):
    cube = resample(groups)
    rows, cuts = select(cube)
    scores = rows.mean(1)
    def describe(arr):
        return {k: round(float(x), 6) for k, x in zip(NAMES, arr, strict=True)}

    def contrast(a, b, level):
        v = scores[:, NAMES.index(a)] - scores[:, NAMES.index(b)]
        q = (100-level)/2
        limits = np.percentile(v[1:], [q, 100-q])
        return dict(delta=round(float(v[0]), 6), level=level, ci=limits.round(6).tolist())

    results = dict(n=sum(len(v) for v in groups), histories=100, recurrence=.5,
                   bootstrap_draws=DRAWS, seed=SEED, means=describe(scores[0]),
                   primary={k: contrast("librarian", k, 97.5) for k in ("proximity", "erm")},
                   vs_fusion={k: contrast(k, "fusion", 95) for k in NAMES
                              if k != "fusion" and not k.endswith("_pct")},
                   secondary={k: contrast("librarian", k, 95)
                              for k in ("reviewed_cache", "matched_list", "matched_reviewed_list",
                                        "mean", "no_margin")},
                   post_hoc_vs_erm={k: contrast(k, "erm", 95) for k in ("mean", "no_margin")},
                   post_hoc_no_margin={k: contrast("no_margin", k, 95) for k in ("proximity", "mean")},
                   forums={})
    for i, d in enumerate(DOMAINS):
        thresholds = {name: ("off" if idx == 0 else float(CUTS[idx]))
                      for name, idx in zip(TUNED, cuts[0, i], strict=True)}
        results["forums"][d] = dict(n=len(groups[i]), thresholds=thresholds,
                                    means=describe(rows[0, i]))
    assert results["n"] == 914
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUT / "inputs")
    parser.add_argument("--out", type=Path, default=OUT / "summary.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    groups = [forum(d, args.inputs) for d in DOMAINS]
    result = report(groups)
    if args.check:
        if result != read(args.out):
            raise SystemExit("The paired comparisons differ from the archive.")
        print("Verified all 914 probes and eight forum folds.")
    else:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["means"])
    print(result["primary"])
