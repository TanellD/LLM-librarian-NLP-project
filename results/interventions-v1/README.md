# Candidate, query and document interventions

The [plan](../../docs/index-interventions.md) covers three exploratory experiments on the previously opened workloads. Scores use the same official labels, equal domain weights, 100 histories and 50% recurrence as the earlier replay. Paired 95% intervals resample questions within domains. All comparisons are exploratory and the intervals are unadjusted for multiple comparisons.

## 1. Candidate augmentation

Score the current top seven with MS MARCO MiniLM-L6-v2. On a match, add the unseen passages from the six mixed historical candidates to the reranking input. Sort the enlarged head by decreasing logit, breaking ties in input order. Preserve the remaining order and truncate to 100. The fresh BM25 control adds the same number of new candidates on exactly the same requests. The first two columns separate changes due to MiniLM itself from the extra effect of memory.

| nDCG@10 | Original | Rerank seven | Seven + fresh BM25 | Seven + history |
|---|---:|---:|---:|---:|
| NVIDIA Reasoning-3B, 77 | 53.08 | 43.06 | 40.78 | 41.18 |
| DIVER 4B, 77 | 46.50 | 37.32 | 35.22 | 35.31 |
| DIVER 4B + GroupRank 7B, 77 | 46.70 | 40.65 | 38.52 | 38.01 |
| E5-small-v2, 230 | 6.17 | 7.11 | 7.65 | 7.09 |
| DIVER 4B, 230 | 39.54 | 32.70 | 28.93 | 28.04 |

History did not improve on reranking seven alone. On E5 the difference was −0.02 [−0.65, +0.65]. On the same 230 questions DIVER lost 4.66 points [−5.55, −3.82]. MiniLM itself weakened the stronger baselines, so these results apply to this reranker and head size.

## 2. Query expansion

The remaining experiments reuse 230 title histories with E5-small-v2. MiniLM originally accepted 105 documents across all possible histories. A matched issue contributes its accepted passage only when available and permitted by the incoming question's exclusions. Use the sum of three times the normalized query embedding and one normalized historical passage embedding. Rank the entire domain by dot product. The control uses the current leader in place of the historical passage on the same requests. Computing that leader requires an initial ranking, so the comparison measures quality and does not establish equal latency.

| Incoming text | Original | Current leader | Historical passage | Change vs original [95% interval] |
|---|---:|---:|---:|---:|
| Full | 6.17 | 6.31 | 6.72 | +0.55 [−0.08, +1.29] |
| Body only | 5.56 | 5.88 | 5.91 | +0.36 [−0.30, +1.07] |

Body-only recall@100 rose from 14.94 to 16.14 points, a gain of 1.20 [0.20, 2.31]. The advantage over current-leader feedback was +0.52 [−0.48, +1.61]. Body-only probes reuse the original relevance judgments. The main nDCG@10 comparisons remain uncertain.

## 3. Document enrichment

Prepend the earlier title and a newline to each accepted document before embedding with the standard E5 passage prefix and 512-token limit. For each history, replace only vectors for its active accepted documents. Every probe searches the changed index without requiring an online match. The control repeats the opening words of the same passage, matched by word count. Verified explanations were unavailable for these 230 histories. The experiment only changes the title prefix.

| Incoming text | Original | Repeated opening | Historical title | Change vs original [95% interval] |
|---|---:|---:|---:|---:|
| Full | 6.17 | 6.04 | 6.45 | +0.28 [−0.06, +0.86] |
| Body only | 5.56 | 5.39 | 5.55 | −0.004 [−0.22, +0.21] |

The full-question advantage over repeated openings was +0.41 [+0.01, +1.02]. The repeated-opening control itself degraded retrieval. Removing title overlap left essentially no benefit over the original index.

### Feedback quality diagnostic

After the main comparisons, I used the earlier issue's official labels to separate nine listed associations from 96 unlisted ones. With only listed associations, full-query expansion gained 0.68 points and document enrichment gained 0.35. With only unlisted associations, the changes were −0.13 and −0.06. For body-only probes the corresponding gains were +0.43 and +0.07 for listed associations, −0.08 and −0.07 for unlisted ones. This analysis uses benchmark labels unavailable at serving time. Unlisted documents can still be useful.

## Reproduction

Run `python scripts/score_interventions.py --check` using the repository's NumPy requirements. [summary.json](summary.json) gives unrounded scores and contrasts. Candidate replay uses the existing outside-pool and sequence records. Stage 2 files contain frozen rankings, similarities and history choices. Stage 3 files contain replacement similarities in accepted-issue order. With at most M changed documents per domain, the original leading 100 + M results and all modified scores suffice to reconstruct the exact top 100. Tests compare this method with a full array rebuild.

For optional local inference with the original study caches, run `python scripts/intervention_inputs.py --stage 2` and then `python scripts/intervention_inputs.py --stage 3`. The second command reuses the first command's query vectors. Original length-sorted encoding batches and ranking batches are restored, and every starting top 100 is checked against the frozen cache. No remote inference was used.
