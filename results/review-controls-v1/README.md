# Do extra reviews help once passage order is controlled?

**Keep one review in the original retriever order for the current policy.** With the same 20 passages on every pass, four extra shuffled reviews reduced mean nDCG@10 by 0.59 [−1.05, −0.18] relative to that first review. When both conditions used shuffled assessments, five versus one gave −0.03 [−0.25, +0.18]. This exploratory evidence supports retaining the first selection. The study does not establish that shuffling alone caused the difference because the initial review was collected earlier.

![Review subsets and bypass constraints](../figures/review-controls.svg)

## Observed reviews and generation

All 120 pilot questions use the same 100 within-task histories and 50% recurrence. Each row averages all subsets of the required size from nine shuffled assessments, keeping the original assessment first except in the shuffled-only column. Five reviews with the original have 126 possible sets. No set counts as a new question. Baseline is reasoning-query DIVER-Retriever-4B.

| Reviews | Promote within top 100 | Allow injection | Confirm first choice | Shuffled only, promote | Confirmation answer F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 34.28 | 34.28 | 34.28 | 34.28 | 18.20 |
| 1 | 34.78 | 34.54 | 34.78 | 34.06 | 18.26 |
| 2 | 34.53 | 34.24 | 34.43 | 34.08 | 18.18 |
| 3 | 34.31 | 33.97 | 34.50 | 34.00 | 18.16 |
| 4 | 34.28 | 33.89 | 34.44 | 34.05 | 18.16 |
| 5 | 34.19 | 33.78 | 34.50 | 34.03 | 18.15 |
| 10 | 34.24 | 33.78 | 34.39 | — | 18.08 |

The first four score columns are nDCG@10. Promotion and injection use the most votes, with ties broken by original retrieval rank. Confirmation keeps the initial passage only with a strict majority among non-abstentions and never replaces it. The five-review difference between confirmation and the initial selection was −0.28 [−0.71, +0.11]. Injecting the most-voted passage at S5 changed Recall@100 by zero on this sample and reduced nDCG@10 by 1.00 [−1.62, −0.46] versus one in-pool promotion.

Confirmation can always reuse a baseline or S1 answer from the 137 cached DeepSeek V4.1 Flash answers on 70 questions. S5 versus S0 gave −0.057 token F1 [−0.261, +0.135]. For S5 plurality promotion, only 98.97% of the weighted contexts have answers. Its F1 is bounded by 17.87–18.90 allowing missing outcomes to range from 0 to 100. Missing contexts are never scored as observed answers. Independent correctness and grounding judgments remain outstanding.

## Matched simulation

On those same 120 probes, the [feedback simulator](../experience-v1/protocol.md) at 80% target precision scored 35.83 with one in-pool promotion and 36.51 with five. When subsequent reviews copied the first with probability 0.75, five scored 35.96. With 33% target precision, one scored 34.17 and five scored 34.37. All are 20-seed simulations using coverage from the pilot subset. The simulator concentrates correct votes on the first positive and disperses errors. The measured Flash votes did not reproduce that learning curve.

## Adaptive bypass

Use the archived single Flash decision on each of the 77 GroupRank-7B development questions. On a confident match, skip reranking if the selected passage is within the stated original-query DIVER-Retriever-4B-1020 rank. Move it first in the raw ranking. Otherwise retain the complete reranked list. Any rank also permits injection from outside the top 100.

| Eligible raw rank | Calls skipped | Prompt and output tokens avoided | nDCG@10 | Gain interval |
|---|---:|---:|---:|---:|
| Never | 0% | 0% | 46.70 | — |
| 1 | 17.27% | 17.60% | 48.00 | [−0.27, 2.97] |
| 1–3 | 28.71% | 28.63% | 47.61 | [−1.01, 2.92] |
| 1–10 | 37.30% | 37.40% | 48.14 | [−0.82, 3.70] |
| 1–100 | 39.11% | 38.67% | 47.70 | [−1.36, 3.38] |
| Any | 39.66% | 39.27% | 47.45 | [−1.71, 3.18] |

These are potential savings in reranking alone. No threshold establishes preserved quality. The top-ten choice is exploratory. Only nine questions have both real multi-review ballots and GroupRank results. Their descriptive scores are separate in the overlap section of [summary.json](summary.json). No new DIVER-v3 inference was performed.

## Reproduction

Run `python scripts/review_controls.py --check` with the repository requirements. The script verifies all chronological promotion and injection scores against the previous study before checking the new results. Use `python scripts/plot_review_controls.py` with Matplotlib to regenerate the figure. The [protocol](protocol.md) specifies the contrasts. Intervals are paired within-task question bootstraps with 10,000 draws, conditional on saved histories and ballots and unadjusted for multiple comparisons. All five analyses ran locally using existing outputs.
