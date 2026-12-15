# Offline MiniLM review of historical DIVER candidates

On 1,384 abbreviated historical requests, reviewing the first 20 DIVER results raised the listed share from 12.8% with BM25's first three results to 19.2%. The downstream score fell from **32.58 without feedback to 32.09** (paired change −0.493 [−0.714, −0.266]). The difference against the BM25 policy was −0.032 [−0.231, +0.169]. The [protocol](protocol.md) separates the primary rule from the exploratory comparisons.

![Selection and paired changes](../figures/diver_review.svg)

## What happened on a match?

The primary rule accepted 661 passages, close to the [simulation's](../diver12-v1/precision.md) 654 expected acceptances. Of 127 listed selections, 47 already ranked first for the current question. Another 20 were outside the top 100. Only 60 could be promoted on a correct match. This helps explain why a single precision threshold cannot guarantee gains.

| Position for the same full question | Selected | Listed |
|---|---:|---:|
| First | 115 | 47 |
| 2–10 | 217 | 37 |
| 11–100 | 197 | 23 |
| Outside the pool | 132 | 20 |

Correct matches with listed passages added 0.353 points. Correct matches with unlisted passages lost 0.829 points. Wrong matches lost 0.017 points. The net change on recurring questions was −0.952 and on unfamiliar questions −0.034. The primary rule improved 48 and hurt 181 questions on average over histories. Adding it to the stronger two-ranking fusion also reduced the score from 33.39 to 32.88 (−0.510 [−0.729, −0.286]).

## Selection and downstream retrieval

The [published reasoning-query top 100](../diver12-v1/README.md) from DIVER-Retriever-4B supplies the current ranking. The earlier request contains the first half of the words rounded up, capped at 24. Its DIVER list comes from the independent AQ-MedAI/Diver-Retriever-4B-1020 run. MiniLM sees the shortened request and each historical candidate, truncated together to 512 tokens. It accepts the largest positive logit. The agreement and margin rules also require a positive logit. The E5-small-v2 matcher requires a 0.03 cosine margin. On a match the selected passage moves to rank one only within the current top hundred.

| Historical rule | Listed / accepted | Listed share | Rankings changed | Score | Change [95% interval] |
|---|---:|---:|---:|---:|---:|
| BM25 top 3 | 74 / 579 | 12.8% | 9.89% | 32.12 | -0.461 [-0.65, -0.27] |
| DIVER first result, unchecked | 203 / 1384 | 14.7% | 25.92% | 31.46 | -1.117 [-1.43, -0.81] |
| DIVER top 3 | 95 / 464 | 20.5% | 9.83% | 32.21 | -0.367 [-0.54, -0.19] |
| DIVER top 20 | 127 / 661 | 19.2% | 14.31% | 32.09 | -0.493 [-0.71, -0.27] |
| Logit above 2 | 82 / 406 | 20.2% | 8.89% | 32.29 | -0.286 [-0.46, -0.10] |
| Logit above 4 | 42 / 175 | 24.0% | 3.39% | 32.46 | -0.121 [-0.22, -0.02] |
| Logit above 6 | 20 / 58 | 34.5% | 0.85% | 32.57 | -0.012 [-0.05, +0.03] |
| Logit above 8 | 9 / 17 | 52.9% | 0.12% | 32.57 | -0.007 [-0.02, +0.00] |
| Logit gap at least 2 | 50 / 169 | 29.6% | 2.41% | 32.52 | -0.056 [-0.15, +0.04] |
| MiniLM and DIVER agree at rank 1 | 47 / 151 | 31.1% | 2.57% | 32.50 | -0.080 [-0.19, +0.04] |
| Other tasks, cutoff 0.30 | 20 / 87 | 23.0% | 1.65% | 32.48 | -0.100 [-0.18, -0.03] |
| Other tasks, cutoff 0.40 | 2 / 5 | 40.0% | 0.05% | 32.58 | +0.002 [+0.00, +0.01] |
| Other tasks, cutoff 0.50 | 0 / 0 | - | 0.00% | 32.58 | +0.000 [+0.00, +0.00] |
| Other tasks, cutoff 0.60 | 0 / 0 | - | 0.00% | 32.58 | +0.000 [+0.00, +0.00] |

## Primary rule by task

| Task | Listed / accepted | DIVER | With feedback | Change [95% interval] | Simultaneous interval |
|---|---:|---:|---:|---:|---:|
| biology | 12 / 56 | 53.58 | 52.45 | -1.131 [-1.84, -0.45] | [-2.17, -0.14] |
| economics | 6 / 68 | 29.37 | 28.39 | -0.979 [-2.01, +0.02] | [-2.57, +0.48] |
| psychology | 5 / 26 | 41.08 | 40.69 | -0.394 [-0.97, +0.20] | [-1.28, +0.52] |
| earth_science | 9 / 49 | 56.66 | 54.82 | -1.834 [-2.65, -1.10] | [-3.08, -0.81] |
| robotics | 16 / 84 | 21.54 | 21.95 | +0.416 [-0.72, +1.81] | [-1.14, +2.69] |
| stackoverflow | 9 / 67 | 28.32 | 27.22 | -1.103 [-2.25, +0.25] | [-2.78, +0.96] |
| sustainable_living | 7 / 51 | 25.97 | 25.19 | -0.779 [-1.46, -0.20] | [-1.83, +0.00] |
| leetcode | 24 / 74 | 33.50 | 33.69 | +0.190 [-0.45, +0.98] | [-0.71, +1.43] |
| pony | 27 / 58 | 12.11 | 12.53 | +0.420 [+0.05, +0.95] | [-0.04, +1.27] |
| aops | 10 / 93 | 9.55 | 9.60 | +0.052 [-0.46, +0.67] | [-0.69, +0.99] |
| theoremqa_questions | 2 / 34 | 39.35 | 38.59 | -0.758 [-1.26, -0.34] | [-1.52, -0.18] |
| theoremqa_theorems | 0 / 1 | 39.91 | 39.89 | -0.017 [-0.05, +0.00] | [-0.09, +0.00] |

Scores are nDCG@10 × 100, averaged equally across tasks using the same 100 histories and 50% recurrence. Listed shares pool accepted passages. Unlisted passages may be relevant. Intervals use 10,000 paired question bootstrap draws conditional on histories and reviewer outputs. Simultaneous intervals use 50,000 draws and Bonferroni adjustment for the 12 primary task comparisons. None of the positive task effects survived adjustment. Secondary rules are exploratory.

## Transfer across tasks

After the first four tasks I added a separate leave-one-task-out logistic regression trained on the other tasks' official labels. Features are log rank and reciprocal rank for DIVER and MiniLM, MiniLM logit, difference from the best alternative logit and membership in the earlier BM25 top three. Training columns are standardized. The L2 penalty coefficient is one with an unpenalized intercept. Each request yields at most one selection. Neither this predictor nor the rank-only control accepted anything at 0.60. At 0.40 the full predictor selected only five passages and the lower paired bound was exactly zero. This offers no evidence of a reliable improvement. Tasks were previously examined and the intervals do not resample model training.

## Reproduction

Run `python scripts/diver_review.py --check` to replay [the complete report](summary.json) from frozen logits. It verifies the BM25 and unchecked first-result baselines. Across 809 pairs shared with the BM25 run the maximum absolute logit discrepancy was below 0.000004. The CPU run used no paid inference.

To rebuild the logits in an empty output directory, `python scripts/diver_review_inputs.py` requires the cached BRIGHT Parquet files, [historical rankings](../diver12-v1/) and local [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) snapshot under `models/minilm-verifier-233902d`. The builder skips already scored tasks after checking the ranking and model hashes. Each JSON row follows the corresponding historical top-twenty order. Run `python scripts/plot_diver_review.py --paper` with Matplotlib to regenerate the figure.
