"""Offline paired replay with an extra MiniLM stage on the same forum histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import cqa_memory as mem
from cqa_download import HELD_OUT

OUT = mem.OUT.parent / "cqa-tokens"
CACHES = ("proximity", "reviewed_cache")
RULES = ("librarian", "no_margin")
ARMS = ("fusion", *CACHES, "erm", "mean", *RULES, "librarian_skip", "no_margin_skip")
REVIEWS = set(ARMS) - {"fusion", "proximity"}


def digest(path):
    """Hash the JSON with repository LF endings, including on Windows."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inputs(d, *, root=None):
    if root is None:
        old = mem.BASE / f"{d}.json"
        additions = mem.OUT / "inputs" / f"{d}.json"
        j = mem.DOMAINS.index(d)
    else:
        old = root / "base" / f"{d}.json"
        additions = root / "memory" / f"{d}.json"
        j = len(mem.DOMAINS) + HELD_OUT.index(d)
    data = mem.read(old)
    archive = mem.read(additions)
    if archive["source"] != digest(old):
        raise ValueError(f"{d}: original archive changed")
    n = len(data["probes"])
    rng = np.random.default_rng(mem.SEED + j)
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    picks = [mem.auto_select(r, s) for r, s in zip(data["old"], data["logits"], strict=True)]
    return data, archive, hist, picks, digest(additions)


def views(data, archive, hist, picks):
    """Yield the current list and the two index policies' shortlists for each probe."""
    changes = mem.index_updates(data, hist, archive["blocks"], picks)
    for i, raw in enumerate(data["raw"]):
        cos = data["cosine"][i]
        base = mem.ranking(raw, cos)
        arms = {}
        for z, method in enumerate(("erm", "mean")):
            scores = np.tile(cos, (len(hist), 1))
            for rows, col, value in changes[z, i]:
                scores[rows, col] = value
            unique, inv = np.unique(scores, axis=0, return_inverse=True)
            top = [tuple(mem.ranking(raw, row)[:10]) for row in unique]
            arms[method] = [top[k] for k in inv.reshape(-1)]
        yield base, arms


def rerank(ranking, scores):
    """Score exactly ten pairs, preserving the input order at tied logits."""
    top = ranking[:10]
    if len(top) != 10 or len(set(top)) != 10:
        raise ValueError("Ten distinct candidates required")
    order = sorted(top, key=lambda doc: -scores[doc][0])
    return order + list(ranking[10:]), sum(scores[doc][1] for doc in top)


def promote_pair(raw, base, ranked, pick, target):
    """The only difference between the two policies is the extra reranking pass."""
    if pick is None or pick not in raw[:10]:
        return None
    return (mem.ndcg(mem.promote(ranked, pick), target),
            mem.ndcg(mem.promote(base, pick), target))


def preparation(hist, records, picks):
    # One snapshot supports a full sweep of the probes. Historical costs are not
    # charged again for each probe, nor restricted to keys that eventually match.
    assert len(records) == len(picks)
    for h, pick in zip(records, picks, strict=True):
        assert len(h["flan"]) == (2 if pick is not None else 0)
        assert 0 < h["mini"] <= 20 * 192 and 0 < h["key"] <= 192
        assert all(0 < x <= 192 and 0 < y <= 32 for x, y in h["flan"])
        assert all(0 < x <= 192 for x in h["expansion"])
    def per_probe(values):
        return np.asarray(values)[hist].sum(axis=1).mean() / len(records)
    return dict(entries=hist.shape[1] / len(records),
                mini=per_probe([r["mini"] for r in records]),
                key=per_probe([r["key"] for r in records]),
                expansion=per_probe([sum(r["expansion"]) for r in records]),
                prompt=per_probe([sum(x for x, _ in r["flan"]) for r in records]),
                output=per_probe([sum(y for _, y in r["flan"]) for r in records]))


def forum(d, folder, *, root=None, cutoff=None, recurrence=.5):
    data, archive, hist, picks, sha = inputs(d, root=root)
    tokens = mem.read(folder / f"{d}.json")
    ref = mem.read(mem.OUT / "summary.json")["forums"][d] if root is None else None
    if (ref is None) != (cutoff is not None):
        raise ValueError("Only held-out forums use the frozen cutoff")
    if tokens["source"] != sha or tokens["generated_sha256"] != archive["generated_sha256"]:
        raise ValueError(f"{d}: changed retrieval or generation inputs")
    n = len(picks)
    assert len(tokens["queries"]) == len(tokens["pairs"]) == n
    if ref is not None:
        if recurrence != .5:
            raise ValueError("The development replay uses 50% recurrence")
        assert n == ref["n"]
    known, matched, nearest_two, _ = mem.match_prior(data, hist)
    winners, sim = mem.nearest_available(data, hist)
    hits = {}
    for arm in CACHES:
        cut = ref["thresholds"][arm] if ref is not None else cutoff
        hits[arm] = sim >= (np.inf if cut == "off" else cut)
    shape = (len(hist), n, len(ARMS))
    quality, count, skipped = [np.zeros(shape) for _ in range(3)]
    originals = {k: np.zeros(known.shape) for k in ARMS if not k.endswith("_skip")}
    for i, (base, alternatives) in enumerate(views(data, archive, hist, picks)):
        raw, target = data["raw"][i], data["gold"][i]
        scores = {doc: (value, size) for doc, value, size in tokens["pairs"][i]}
        assert len(scores) == len(tokens["pairs"][i]) and scores.keys() <= set(raw)
        assert all(np.isfinite(v) and 0 < size <= 192 for v, size in scores.values())
        ranked, cost = rerank(base, scores)
        quality[:, i] = mem.ndcg(ranked, target)
        count[:, i] = cost
        for k in originals:
            originals[k][:, i] = mem.ndcg(base, target)
        for method, lists in alternatives.items():
            z = ARMS.index(method)
            outcomes = {}
            for j, short in enumerate(lists):
                if short not in outcomes:
                    result, size = rerank(short, scores)
                    outcomes[short] = (mem.ndcg(result, target), size, mem.ndcg(short, target))
                quality[j, i, z], count[j, i, z], originals[method][j, i] = outcomes[short]
        for key in np.unique(winners[:, i]):
            if key < 0:
                continue
            assert data["earlier"][key] < data["probes"][i]
            pick = picks[key]
            for method in CACHES:
                z = ARMS.index(method)
                mask = (winners[:, i] == key) & hits[method][:, i]
                old = archive["lists"][key]
                if method == "reviewed_cache":
                    old = mem.promote(old, pick)
                quality[mask, i, z] = originals[method][mask, i] = mem.ndcg(old, target)
                count[mask, i, z] = 0
                skipped[mask, i, z] = 100
            pair = promote_pair(raw, base, ranked, pick, target)
            if pair is not None:
                for method, match in zip(RULES, (matched, nearest_two), strict=True):
                    mask = match[:, i] == key
                    a, b = ARMS.index(method), ARMS.index(method+"_skip")
                    quality[mask, i, a] = pair[0]
                    quality[mask, i, b] = originals[method][mask, i] = pair[1]
                    count[mask, i, b] = 0
                    skipped[mask, i, b] = 100
    if ref is not None:
        for k, v in originals.items():
            np.testing.assert_allclose(mem.contributions(v, known, .5).mean(), ref["means"][k],
                                       rtol=0, atol=6e-7)
    combined = np.column_stack([mem.contributions(v[:, :, j], known, recurrence)
                                for v in (quality, count, skipped) for j in range(len(ARMS))])
    for method in CACHES:
        expected = (ref["means"][method+"_hit_pct"] if ref is not None else
                    mem.contributions(100. * hits[method], known, recurrence).mean())
        np.testing.assert_allclose(combined[:, 2*len(ARMS)+ARMS.index(method)].mean(),
                                   expected, atol=6e-7, rtol=0)
    prep = preparation(hist, tokens["history"], picks)
    prep["current"] = mem.contributions(np.broadcast_to(tokens["queries"], known.shape),
                                        known, recurrence).mean()
    audit = dict(probes=n, pairs=sum(map(len, tokens["pairs"])),
                 accepted=sum(x is not None for x in picks),
                 mini=sum(r["mini"] for r in tokens["history"]),
                 prompt=sum(x for r in tokens["history"] for x, _ in r["flan"]),
                 output=sum(y for r in tokens["history"] for _, y in r["flan"]))
    return combined, prep, audit


def rounded(x):
    return round(float(x), 6)


def interval(v):
    return dict(value=rounded(v[0]), ci=[rounded(x) for x in np.percentile(v[1:], [2.5, 97.5])])


def volume(arm, current, prep):
    """Per 1,000 incoming requests. Keep tokenizers and phases separate."""
    def scale(key, active):
        return rounded(prep[key] * 1000) if active else 0
    return dict(mini_rerank=rounded(current*1000), mini_review=scale("mini", arm in REVIEWS),
                e5_query=scale("current", True), e5_key=scale("key", arm != "fusion"),
                e5_expansion=scale("expansion", arm == "erm"),
                flan_input=scale("prompt", arm == "erm"), flan_output=scale("output", arm == "erm"))


def price(work, rates, *, reuse_reviews=False):
    """Scenario cost per 1,000 requests with explicit, model-specific rates per million."""
    if len(rates) != 4 or not all(math.isfinite(p) and p >= 0 for p in rates):
        raise ValueError("Expected four finite nonnegative prices per million tokens.")
    mini, e5, prompt, output = rates
    reviews = 0 if reuse_reviews else work["mini_review"]
    return (mini * (work["mini_rerank"] + reviews)
            + e5 * (work["e5_query"] + work["e5_key"] + work["e5_expansion"])
            + prompt * work["flan_input"] + output * work["flan_output"]) / 1_000_000


def report(folder):
    results = {d: forum(d, folder) for d in mem.DOMAINS}
    result, _, _ = summarize(results)
    assert result["archive"]["probes"] == 914 and result["archive"]["accepted"] == 757
    return result


def summarize(results):
    """Use identical aggregation and paired resampling for either split, never pool them."""
    first = next(iter(results.values()))
    prep = {k: np.mean([r[1][k] for r in results.values()]) for k in first[1]}
    totals = {k: sum(r[2][k] for r in results.values()) for k in first[2]}
    cube = mem.resample([r[0] for r in results.values()])
    point = cube[0].reshape(len(results), 3, len(ARMS))
    quality, count, skipped = cube.mean(axis=1).reshape(-1, 3, len(ARMS)).transpose(1, 0, 2)
    result = dict(archive=totals, bootstrap_draws=mem.DRAWS, seed=mem.SEED,
                  writes_per_1000=rounded(prep["entries"]*1000), arms={}, paired={}, forums={})
    for k, arm in enumerate(ARMS):
        result["arms"][arm] = dict(ndcg=rounded(quality[0, k]), skipped_pct=rounded(skipped[0, k]),
                                    saved_pct=interval(100*(1-count[:, k]/count[:, 0])),
                                    per_1000=volume(arm, count[0, k], prep))
    for a in (*RULES, "librarian_skip", "no_margin_skip"):
        targets = ["fusion", "proximity", "erm", "mean"]
        if a.endswith("_skip"):
            targets.append(a.removesuffix("_skip"))
        for b in targets:
            i, j = ARMS.index(a), ARMS.index(b)
            result["paired"][a+"_vs_"+b] = dict(
                quality=interval(quality[:, i]-quality[:, j]),
                rerank_saved_pct=interval(100*(1-count[:, i]/count[:, j])))
    for j, (d, (_, local, audit)) in enumerate(results.items()):
        result["forums"][d] = dict(archive=audit, arms={
            arm: dict(ndcg=rounded(point[j, 0, k]), skipped_pct=rounded(point[j, 2, k]),
                      per_1000=volume(arm, point[j, 1, k], local))
            for k, arm in enumerate(ARMS)})
    return result, quality, count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUT/"inputs")
    parser.add_argument("--out", type=Path, default=OUT/"summary.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rates", type=float, nargs=4, metavar=("MINILM", "E5", "FLAN_IN", "FLAN_OUT"),
                        help="Optional USD per million model tokens for a pricing scenario")
    args = parser.parse_args()
    result = report(args.inputs)
    if args.check:
        if result != mem.read(args.out):
            raise SystemExit("Token workload or paired estimates differ from the archive.")
        print("Verified MiniLM reranking and preparation for all eight forums.")
    else:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                            encoding="utf8", newline="\n")
    print(result["archive"])
    for arm, row in result["arms"].items():
        print(arm, row["ndcg"], row["saved_pct"])
    if args.rates is not None:
        print("Scenario USD per 1,000 requests, model stages only. New reviews / reused reviews")
        for arm, row in result["arms"].items():
            work = row["per_1000"]
            print(arm, f'{price(work, args.rates):.6f}',
                  f'{price(work, args.rates, reuse_reviews=True):.6f}')
