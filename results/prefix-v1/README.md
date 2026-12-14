# Does finding more repeats help retrieval?

All scores are macro nDCG@10 multiplied by 100. Each replay uses the published DIVER-Retriever-4B reasoning-query ranking, 100 histories, balanced recurrence, and the same weighted [fusion rule](../history20-v1/README.md). Intervals are paired 95% bootstraps over questions conditional on the fixed histories. The experiments below use different corpora subsets, historical requests and retrieval methods.

## Synthetic prefixes on twelve tasks

Of 1,384 requests, 1,379 prefixes are distinct within their tasks. No complete question equals any stored prefix in its task after whitespace normalization. A literal cache therefore returns the unchanged baseline. The prefix-aware control repeats the synthetic shortening function on the incoming question and looks for one unique stored match. This control knows the construction rule and has no access to relevance judgments. It abstains on collisions in the active history.

| Lookup with historical BM25 top 20 | Correct on repeats | False match on new issues | Score | Difference from baseline |
|---|---:|---:|---:|---:|
| No memory or literal cache | 0% | 0% | 32.58 | 0 |
| E5-small-v2, margin 0.03 | 87.41% | 4.35% | 31.97 | −0.61 [−0.85, −0.37] |
| Prefix-aware cache | 99.70% | 0.36% | 31.95 | −0.63 [−0.88, −0.39] |
| Recompute BM25 on every shortened query | — | — | 31.38 | −1.20 [−1.69, −0.72] |

The E5 difference against prefix lookup was +0.018 [−0.030, +0.068]. Matching nearly every repeat did not recover the baseline. The recomputation arm simulates retrieval with frozen lists. No latency or dollar savings were measured. It uses the synthetic prefix derived from each current query, even when no history exists.

## Reworded development questions

The [original 77 issues](../../datasets/recurring-bright/README.md) use synthetic earlier formulations. The historical list comes from BM25 and E5-small-v2 combined by reciprocal rank fusion. The expanded condition uses the recorded DeepSeek V4.1 Flash expansion. No new API calls were made.

| Historical policy | Score | Difference |
|---|---:|---:|
| No memory or literal cache | 43.84 | 0 |
| E5 match, unexpanded history | 43.64 | −0.19 [−0.91, +0.53] |
| E5 match, expanded history | 43.81 | −0.02 [−1.27, +1.16] |
| Perfect issue match, expanded history | 44.04 | +0.20 [−1.36, +1.70] |

E5 found 71.34% of repeats and falsely matched 4.72% of unfamiliar issues. Even the identity diagnostic is inconclusive. The three-task full-repeat DIVER fusion result uses a different historical retriever and more questions, so the difference cannot be attributed to wording alone.

## Replay

Run `python scripts/score_prefix.py --check` and `python scripts/score_reworded.py --check`. The prefix IDs encode within-task text equality. The GPU experiment is separate. Run the worker with `--abbreviated` and supply its abbreviated output directory to `scripts/score_prefix.py --source PATH`. For a three-domain run use `--pilot` on both commands. The worker shares document vectors only after checking identical math corpora. The scorer checks revision, archive hash, BRIGHT file hashes, ordering and exclusions.
