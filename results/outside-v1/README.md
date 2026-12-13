# Can history recover evidence missing from the top 100?

The [protocol](../../docs/outside-top100.md) follows the [six-candidate replay](../sequence-v1/README.md). All results use previously examined data. The operational comparison keeps the same histories, matching margin, 50% recurrence, MiniLM verifier, equal domain weights and official labels. Confidence intervals use 10,000 paired question bootstrap draws. They are exploratory and unadjusted for multiple comparisons.

## Availability before verification

A complete miss means the current top 100 has no official positive. A missing passage can also be an additional positive on a question with some evidence already retrieved. Counts here assume the correct history is available. The last two columns count only complete misses.

| Current ranking | Complete misses | Questions with any missing positive in mixed six | Recoverable from mixed six | Recoverable at 100 per engine |
|---|---:|---:|---:|---:|
| NVIDIA Reasoning-3B, 77 | 6 | 1 | 0 | 0 |
| DIVER 4B, 77 | 6 | 0 | 0 | 0 |
| E5-small-v2, 230 | 151 | 11 | 8 | 46 |
| DIVER 4B, 230 | 25 | 1 | 1 | 3 |

GroupRank permutes the same DIVER pool. Mixed six uses the previously frozen historical candidates. The deeper diagnostic uses E5-small-v2 and BM25 on the title or abbreviated request, omitting generated explanations. Depth is per engine, with duplicates removed by union. The figure compares depths for the 230 title histories.

![Complete misses with at least one earlier positive by historical retrieval depth](../figures/outside.svg)

## Automatic insertion

On a match, the outside-only policy considers only unseen passages among the six. The MiniLM score on the full question must beat zero and the current leader. At most one passage moves to first place. An insertion drops the final result. All policies enforce the incoming question's official exclusions. Joint selection also permits promotion from within the existing pool. The BM25 control draws the same number of unseen challengers from a fresh full-question search on the same matched requests. The ideal selector uses evaluation labels to choose the best unseen historical passage or abstain.

| Ranking | In-pool only | Outside only [95% interval] | Joint | Fresh BM25 | Ideal outside |
|---|---:|---:|---:|---:|---:|
| Reasoning-3B, 77 | −0.56 | −0.64 [−1.30, −0.14] | −0.79 | −0.70 | +0.03 |
| DIVER 4B, 77 | +0.40 | −0.59 [−1.25, −0.09] | +0.20 | −0.58 | 0.00 |
| DIVER + GroupRank 7B, 77 | +0.17 | −0.49 [−0.96, −0.13] | +0.09 | −0.48 | 0.00 |
| E5, 230 | +0.76 | −0.04 [−0.26, +0.22] | +0.37 | +0.25 | +1.03 |
| DIVER 4B, 230 | −0.67 | −0.63 [−0.96, −0.33] | −0.98 | −0.45 | +0.09 |

Entries are changes in nDCG@10 points versus the unmodified ranking. Inserting a wrong first result can displace an existing positive. On the E5 title workload, outside-only insertion helped two questions and hurt 12. One helped question originally had no positive. DIVER improved on zero and declined on 21. Counts aggregate unique questions across all histories. Changes in recall@100 were +0.08 points on E5 and −0.07 points on DIVER. Recall@100 is the fraction of all listed positives found within 100 results, averaged with the replay weights. Missing annotations remain a limitation.

## Deeper search and agreement

After the six-passage test, I compared the union of the two historical top-100 lists with a current full-question BM25 top 100. The history side can contain up to twice as many passages. Each cell counts complete misses with at least one listed positive in the specified sources.

| Ranking | History only | Current BM25 only | Both sources | Neither |
|---|---:|---:|---:|---:|
| E5, 230 | 14 | 19 | 32 | 86 |
| DIVER 4B, 230 | 2 | 2 | 1 | 20 |

The exploratory agreement rule requires a passage outside the current retriever pool and present in both the historical union and current BM25. Among these, choose the highest sum of reciprocal ranks with constant 60 across the three lists, breaking ties by current BM25 rank. Apply the same MiniLM check. The control checks the first unseen current BM25 result on exactly those requests.

E5 recovered two complete misses, with +0.08 nDCG@10 [−0.17, +0.41] versus +0.25 for the control. DIVER recovered none, with −0.38 [−0.64, −0.16] versus −0.35. Agreement cannot recover history-only cases. The existence of a relevant passage in both sources also does not imply that it is the same passage.

## Replay

Run `python scripts/score_outside.py --check` with the repository's NumPy requirements. [summary.json](summary.json) includes paired policy contrasts, per-domain gains, recall changes and traffic counts. The compact files contain row numbers, exclusions, historical rankings, controls and incremental logits, without passage text.

Optional CPU inference requires the original local study caches and models. Run `scripts/outside_inputs.py`, then `scripts/outside_agreement.py`, then `scripts/score_outside.py`. The verifier and corpus row conventions follow the earlier study. No new paid inference was used.
