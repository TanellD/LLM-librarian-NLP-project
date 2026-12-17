"""Post hoc precision and MiniLM cost scenarios for the frozen four-forum test."""
import argparse
import json
import math

import numpy as np

import cqa_holdout as h

s = h.study
TARGET = h.OUT / "sensitivity.json"
RATES = (0, 10, 25, 50, 75, 100)


def sensitivity(differences):
    """Recenter paired draws. Shift all three means, holding the errors and CI offsets fixed."""
    if (differences.ndim != 2 or differences.shape[1] != len(h.COMPETITORS)
            or not np.isfinite(differences).all()):
        raise ValueError("Expected three finite paired contrasts per draw")
    errors = differences[1:] - differences[0]
    lower_offset = np.percentile(errors, 2.5, axis=0)
    # With a common true difference g, pass when g + error + offset > -tolerance
    # for every alternative. Use the same draw for all three, not marginal powers.
    threshold = -h.TOLERANCE - lower_offset - errors
    hardest = threshold.max(axis=1)
    return {
        "lower_offsets": dict(zip(h.COMPETITORS, map(s.rounded, lower_offset))),
        "common_gain_at_80_pct": s.rounded(np.percentile(hardest, 80)),
        "joint_pass_pct": {f"{gain:.2f}": s.rounded(100 * np.mean(hardest < gain))
                           for gain in (0., .1, .2, .3, .4, .5, .6, .7, .8)},
    }


def cost(review, baseline, bypass):
    """Charge reviews once, then repeat a sweep at the same expected workload."""
    if not (math.isfinite(review) and review > 0 and math.isfinite(baseline)
            and baseline > 0 and 0 <= bypass <= baseline):
        raise ValueError("Invalid MiniLM counts")
    saved = baseline - bypass
    crossing = review / saved if saved else None
    return {
        "baseline": s.rounded(baseline), "bypass": s.rounded(bypass),
        "avoided_per_sweep": s.rounded(saved),
        "break_even": s.rounded(crossing) if saved else None,
        "first_positive_sweep": math.floor(crossing) + 1 if saved else None,
        "net_saved_pct": {str(k): s.rounded(100 * (saved - review / k) / baseline)
                          for k in (1, 5, 10, 14, 15, 20, 30)},
    }


def replay(root, reference):
    def forums(rate):
        return {d: s.forum(d, root / "tokens", root=root, cutoff=h.CUTOFF, recurrence=rate)
                for d in h.HELD_OUT}

    primary, quality, _ = s.summarize(forums(.5))
    if primary["paired"] != reference["paired"]:
        raise ValueError("Four-forum paired contrasts do not match the frozen test")
    idx = s.ARMS.index
    differences = quality[:, [idx(h.CANDIDATE)]] - quality[:, [idx(k) for k in h.COMPETITORS]]
    # Contributions in Eq. 4 are affine in the recurrence weight. Reweight
    # token counts before division. Do not interpolate percentages or crossings.
    endpoints = []
    for rate in (0., 1.):
        groups = forums(rate)
        means = np.mean([r[0].mean(0) for r in groups.values()], axis=0)
        counts = 1000 * means.reshape(3, len(s.ARMS))[1]
        endpoints.append(counts[[idx("fusion"), idx(h.CANDIDATE)]])
    review = primary["arms"][h.CANDIDATE]["per_1000"]["mini_review"]
    scenarios = {}
    for rate in RATES:
        baseline, bypass = np.average(endpoints, axis=0, weights=[100-rate, rate])
        scenarios[str(rate)] = cost(review, baseline, bypass)
    for arm, key in [("fusion", "baseline"), (h.CANDIDATE, "bypass")]:
        if scenarios["50"][key] != reference["arms"][arm]["per_1000"]["mini_rerank"]:
            raise ValueError("The endpoint mixture does not reproduce the primary counts")
    return dict(questions=primary["archive"]["probes"], seed=primary["seed"],
                bootstrap_draws=primary["bootstrap_draws"], margin=h.TOLERANCE,
                conditional_power=sensitivity(differences),
                review_per_1000=review, scenarios=scenarios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = replay(h.OUT / "inputs", s.mem.read(h.OUT / "summary.json"))
    if args.check:
        if report != s.mem.read(TARGET):
            raise SystemExit("Sensitivity summaries differ from the stored results.")
    else:
        TARGET.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                          encoding="utf8", newline="\n")
    print(report["conditional_power"])
    for k, v in report["scenarios"].items():
        print(k, v["avoided_per_sweep"], v["break_even"])
