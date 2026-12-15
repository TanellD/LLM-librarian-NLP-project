# How reliable must historical feedback be?

At 50% recurrence across 1,384 shortened BRIGHT questions, the simulated break-even precision ranged from **25.8% to 34.3%** against reasoning-query DIVER-Retriever-4B. To match a stronger memory-free control incorporating the current original-query ranking, it ranged from **41.3% to 48.1%**. These are point estimates under two error models, not confidence limits or measured reviewer performance.

![Expected scores under two baseline choices](../figures/feedback_precision.svg)

| Simulated listed share | DIVER + feedback | Two current rankings + feedback |
|---|---:|---:|
| No feedback | 32.58 | 33.39 |
| 0% | 31.23 | 31.97 |
| 30% | 32.80 | 33.46 |
| 50% | 33.84 | 34.46 |
| 60% | 34.36 | 34.95 |
| 70% | 34.89 | 35.45 |
| 80% | 35.41 | 35.95 |
| 90% | 35.93 | 36.44 |
| 100% | 36.45 | 36.94 |

The primary comparison uses the [published reasoning-query rankings and archived original-query results](README.md). The second column of scores adds memory to the stronger control itself. At 50% precision it gained 1.07 points [0.81, 1.33] over 33.39. When adding memory only to the reasoning-query ranking, the first ten-point grid value with a positive lower paired interval against 33.39 was 60% (+0.98 [0.49, 1.46]). At 50% the lower bound was −0.014. All intervals are exploratory, pointwise and conditional on fixed histories and candidates.

## What precision means

For each task let c be the fraction of historical DIVER top twenties containing at least one listed passage. Overall 654/1,384 requests were covered. At target p, the first listed passage is accepted with probability p on covered requests. The first unlisted passage is accepted with probability (1−p)c on every request. The two events are mutually exclusive. Remaining probability is abstention. The task mean acceptance is c and the expected listed count divided by expected acceptances is p. An alternative assigns errors only to covered requests with probability 1−p. Both are label-assisted simulations. A missing label does not prove irrelevance. Neither procedure is a deployable reviewer.

E5-small-v2 matches a full question to an earlier request with a cosine margin of 0.03. The selected passage moves to rank one only within the current top 100. Doubling the margin cut false matches on unfamiliar questions from 4.35% to 0.47%, but correct recurring matches fell from 87.41% to 66.67%. At 60% simulated precision with the default gate, gains against DIVER were +3.57 on recurring questions and +0.01 on unfamiliar questions.

## Observed decisions and transfer

Using the first shortened DIVER result without review gave 31.46. The [recorded Flash decisions](../flash12-v1/README.md) scored 32.40, with 14 listed among 117 accepted from BM25 top threes. The different candidates and coverage prevent reading their performance off the simulated curve. The strict gate still scored only 32.44.

On 77 reworded development questions the simulated break-even estimates were 26.9% against reasoning-query DIVER and 36.4% against DIVER-GroupRank-7B. Matching GroupRank fused with its pre-reranking order required 80.3% when adding feedback only to GroupRank. The archived three-reviewer majority on expanded hybrid candidates scored 46.62 versus GroupRank's 46.70. These results do not evaluate DIVER-v3-GroupRank or establish a leaderboard improvement.

## Reproduction

Run `python scripts/feedback_precision.py --check` for [the full curves](precision.json) and `python scripts/plot_precision.py --paper` with Matplotlib for the chart. The 100 histories follow the [paired replay](../../scripts/paired12.py). Scores average domains equally. Gains are integrated analytically over the feedback mixture, with 10,000 paired question resamples within tasks. Intervals omit new-task variation, reviewer sampling and multiple-comparison correction. The JSON task fields zero and perfect are changes against the baseline.
