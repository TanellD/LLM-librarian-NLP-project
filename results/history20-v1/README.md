# What does deeper history add?

The same 100 histories, 50% recurrence, E5 margin 0.03 and published DIVER-Retriever-4B reasoning-query pools as [the original replay](../bright12-v1/README.md) are used throughout. All values are task means of nDCG@10 times 100. The top-20 search reproduces every original top-three prefix. A usable hit is a listed positive also present at ranks 2–100 of the later pool, before matching.

| Historical BM25 depth on abbreviated requests | Hit / 1,384 | Usable | Label-assisted selection | Weighted rank fusion |
|---|---:|---:|---:|---:|
| 3 | 131 | 62 | 33.06 | 32.20 |
| 20 | 344 | 188 | 34.03 | 31.97 |

DIVER alone scores 32.58. Selecting the first historical positive according to official labels and promoting it when present gives an extra +0.97 [0.73, 1.24] from depth alone. This is a diagnostic using privileged information. The automatic arm adds 0.1/(60 + historical rank) to 1/(60 + current rank) for overlapping documents after a match. No documents are inserted. Depth 20 loses 0.61 points [−0.85, −0.37]. The reviewer pilot used the same three candidates as the prior study.

## Separate exact-repeat workload

Full questions are used on both sides. On all twelve tasks, full BM25 covers 509 questions at 20. Reusing the probe's own reasoning-query pool covers 932 and is a consistency control only. The independent original-query DIVER-Retriever-4B run is available for biology, economics and psychology (307 questions). Original-query DIVER covers 235 versus BM25's 91 under identical full input. Both use the same reasoning-query probe ranking. The matcher has access to the repeated question verbatim.

| Three tasks only | Overall |
|---|---:|
| Reasoning-query DIVER | 41.34 |
| Original-query DIVER | 41.29 |
| E5 match and BM25 fusion at 20 | 40.96 |
| E5 match and original-query DIVER fusion at 20 | 42.37 |
| Exact issue cache with original-query DIVER fusion | 42.38 |
| Compute both rankings for every question | 43.41 |

The E5 gain is +1.03 [0.58, 1.49] with positive estimates in all three tasks. Exact cache uses issue identity as a simulation of a perfect exact match. The gain is consistent with combining complementary rankings. Computing both rankings always performs better overall. No speedup was measured. These exploratory comparisons cannot establish transfer to abbreviated history, a new formulation or the full DIVER-v3 system.

## Reproduction

Run `python scripts/score_history20.py --check` and `python scripts/history_controls.py --check` with the tracked data. To regenerate historical lists locally with the original parquet files, E5 and three original DIVER archives, run `python scripts/expand_history.py` and then `python scripts/expand_history.py --full`. The optional GPU worker `scripts/diver_encode.py --abbreviated` is prepared for a separate experiment and was not run. No full-query lists are substituted for abbreviated DIVER retrieval.
