# Previously reserved BRIGHT questions

The author opened all 230 questions on 13 December 2026 after freezing the development study at d1dd237. See the [protocol](../../docs/reserved-protocol.md), [aggregate data](summary.json) and [external comparison](../../docs/leaderboard-and-cost.md).

This is a transfer test. E5-small-v2 retrieves from each full domain. The historical key is the first line. The full post contains that line. Removing it tests sensitivity to wording overlap. Both views reuse the full post's positives. The title search, verifier choices, two probe views and similarities were stored before scoring. The supervised reference conditions use evaluation labels and are ineligible for a leaderboard comparison.

| Probe | Policy | nDCG@10 | Paired change | 95% interval |
|---|---|---:|---:|---:|
| Full | E5 alone | 6.17 | — | — |
| Full | MiniLM | 6.21 | +0.04 | −0.10 to +0.20 |
| Full | First result | 6.54 | +0.37 | −0.12 to +1.03 |
| Full | First positive in three | 7.31 | +1.14 | +0.49 to +1.95 |
| Full | Supplied positive | 10.60 | +4.43 | +3.11 to +5.85 |
| Body | E5 alone | 5.56 | — | — |
| Body | MiniLM | 5.43 | −0.12 | −0.36 to +0.04 |
| Body | First result | 5.54 | −0.01 | −0.41 to +0.46 |
| Body | First positive in three | 6.22 | +0.67 | +0.19 to +1.28 |
| Body | Supplied positive | 7.61 | +2.06 | +1.14 to +3.09 |

Changes use unrounded values. E5 matched 94.6% of recurring issues with the repeated title and 69.1% without it. MiniLM accepted 105 passages, nine of which were official positives. Only 27 of 230 top-three sets contained a labelled positive. Both earlier retrieval coverage and acceptance quality limit the benefit.

## Local rerun

This experiment requires the original local files. The standard bundled development replay is unchanged. The test used Python 3.11, Torch 2.15.0 CPU, Transformers 4.57.6 and NumPy 1.26.4. The local E5 checkpoint and document vectors are described in [reproduction](../../docs/reproduction.md). The reviewer is [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a). Its weights hash is 821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae.

Use the original data/bright-study splits, data/bright-encoding/ids.json and artifacts/bright-vectors E5 matrices. Run `python scripts/reserved_inference.py` then `python scripts/score_reserved.py`. Inference reuses existing domain files in runs/reserved-e5-v1. Use a separate clean workspace for a fresh run. Scoring builds a searchable local questions.html there. Original question text stays outside Git.

I checked all 24 domain-level changes with a separate direct replay over all histories. The 77 development queries recovered the same E5 top-ten sets as their earlier cached vectors, with minor differences in order. The 230 questions are now exposed and cannot serve again as untouched validation for subsequent tuning.
