"""Check the two prespecified endpoints on four held-out CQADupStack forums."""
import argparse
import json
from pathlib import Path

import numpy as np

import cqa_tokens as study
from cqa_download import HELD_OUT

OUT = study.OUT.parent / "cqa-holdout"
SIZE = {"english": 243, "gaming": 160, "physics": 141, "stats": 40}
# IDs with fewer eligible documents than the historical or current search depth.
SHORT_OLD = {"english": {166: 33, 192: 40, 331: 65}, "gaming": {45: 11},
             "physics": {}, "stats": {138: 42, 375: 99}}
SHORT_CURRENT = {"gaming": {176: 43}}
PLAN = "308b0f9c3d4cf2c16ce6e78a766baec4ad80aa27"
CANDIDATE = "no_margin_skip"
CONTROL = "no_margin"
COMPETITORS = ("proximity", "erm", "mean")
TOLERANCE = 0.10
CUTOFF = 0.93


def validate(root, d):
    """Check membership, time ordering, variable list depths and the frozen model inputs."""
    data, archive, hist, _, _ = study.inputs(d, root=root)
    earlier, probes = data["earlier"], data["probes"]
    n = SIZE[d]
    assert len(earlier) == len(set(earlier)) == len(probes) == len(set(probes)) == n
    assert set(earlier).isdisjoint(probes)
    assert len(archive["lists"]) == n and hist.shape == (100, n//2)
    assert all(len(set(row)) == n//2 for row in hist)
    excluded = set(earlier)
    targets = set()
    for i, (t, q) in enumerate(zip(earlier, probes, strict=True)):
        raw, old, gold = data["raw"][i], data["old"][i], data["gold"][i]
        stored = archive["lists"][i]
        assert len(raw) == len(set(raw)) == len(data["cosine"][i]) == SHORT_CURRENT.get(d, {}).get(q, 100)
        assert len(stored) == len(set(stored)) == SHORT_OLD[d].get(t, 100)
        assert len(old) == len(set(old)) == len(data["logits"][i]) == min(20, len(stored))
        assert set(old) <= set(stored) and max(stored) < t < q
        assert len(gold) == len(set(gold)) and max(raw + gold) < q
        assert sorted(gold + [t])[1] == t
        assert excluded.isdisjoint(raw + stored + gold)
        assert targets.isdisjoint(gold)
        targets.update(gold)
    return {"targets": len(targets), "short_historical_lists": len(SHORT_OLD[d]),
            "short_current_lists": len(SHORT_CURRENT.get(d, {})),
            "historical_pairs": sum(map(len, data["old"]))}


def decisions(quality_lowers, saving_lower):
    """The global first claim needs all three contrasts. Compare before rounding."""
    if set(quality_lowers) != set(COMPETITORS):
        raise ValueError("All and only the three frozen comparators are required")
    if not np.isfinite([*quality_lowers.values(), saving_lower]).all():
        raise ValueError("Nonfinite endpoint")
    h1 = all(bound > -TOLERANCE for bound in quality_lowers.values())
    h2 = bool(saving_lower > 0)
    return {"H1": h1, "H2": h2, "both": h1 and h2}


def evaluate(root):
    if tuple(SIZE) != HELD_OUT or set(HELD_OUT).intersection(study.mem.DOMAINS):
        raise ValueError("Invalid evaluation split or ordering")
    audit = {d: validate(root, d) for d in HELD_OUT}
    token_inputs = [study.mem.read(root / "tokens" / f"{d}.json") for d in HELD_OUT]
    for name in ("mini_model", "mini_tokenizer"):
        assert len({r[name] for r in token_inputs}) == 1
    results = {d: study.forum(d, root / "tokens", root=root, cutoff=CUTOFF) for d in HELD_OUT}
    result, quality, count = study.summarize(results)
    assert result["archive"]["probes"] == 584 and study.mem.DRAWS == 10000
    assert study.mem.SEED == 20261213
    candidate = study.ARMS.index(CANDIDATE)
    control = study.ARMS.index(CONTROL)
    assert np.array_equal(count[:, control], count[:, study.ARMS.index("fusion")])
    assert np.all(count[:, candidate] <= count[:, control])
    quality_lowers = {k: float(np.percentile(quality[1:, candidate]-quality[1:, study.ARMS.index(k)], 2.5))
                      for k in COMPETITORS}
    saving_lower = float(np.percentile(100*(1-count[1:, candidate]/count[1:, control]), 2.5))
    result["protocol"] = dict(commit=PLAN, candidate=CANDIDATE, competitors=list(COMPETITORS),
                              control=CONTROL, tolerance=TOLERANCE, cache_cutoff=CUTOFF,
                              histories=100, recurrence=.5, lower_percentile=2.5,
                              history_seeds={d: study.mem.SEED+8+i for i, d in enumerate(HELD_OUT)})
    result["eligibility"] = audit
    result["decision"] = decisions(quality_lowers, saving_lower)
    for arm in result["arms"].values():
        work = arm["per_1000"]
        work["mini_total"] = study.rounded(work["mini_review"] + work["mini_rerank"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUT / "inputs")
    parser.add_argument("--out", type=Path, default=OUT / "summary.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.inputs)
    if args.check:
        if result != study.mem.read(args.out):
            raise SystemExit("Four-forum verification failed.")
        print("Verified 584 held-out questions, four forums and both decisions.")
    else:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                            encoding="utf8", newline="\n")
    for key in (*COMPETITORS, CONTROL):
        print(key, result["paired"][CANDIDATE+"_vs_"+key])
    print(result["decision"])
