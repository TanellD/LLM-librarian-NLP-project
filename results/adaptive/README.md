# When should a reviewed passage move to first place?

**Keep the fixed rule for now.** The learned promotion model scored 31.80
versus 31.98 for the top-ten rule. The paired difference was −0.179 points
(95% interval −0.392 to +0.009). It did not meet the [planned criterion](protocol.md)
for paid validation. This was an offline study with no new model calls.

## Equal access to historical evidence

All comparisons start with the same full DIVER-GroupRank-7B ranking fused
with the raw DIVER-Retriever-4B-1020 ranking. The table reports task-macro
nDCG@10 on shortened histories at 50% recurrence, restricted to nine domains.
The fixed policies can only promote a passage already in the raw top ten.

| Method | Score | Fixed E5 + Flash minus method, paired 95% interval |
|---|---:|---:|
| No history | 31.547 | +0.433 [+0.133, +0.739] |
| Prefix reconstruction + Flash | 31.981 | −0.002 [−0.129, +0.114] |
| Nearest E5 match without a margin + Flash | 31.957 | +0.022 [−0.108, +0.139] |
| E5 + Flash, small reciprocal-rank bonus | 31.801 | +0.178 [+0.025, +0.359] |
| E5 + first historical DIVER result | 30.964 | +1.015 [+0.660, +1.367] |
| E5 + MiniLM selection | 31.311 | +0.668 [+0.360, +0.986] |
| E5 + Flash, fixed promotion | 31.979 | Reference |

Prefix reconstruction derives the shortened key from the later question and
requires a unique match in history. It uses knowledge of how the synthetic
data were made. The first-result and MiniLM comparisons change the feedback
source while retaining the E5 margin and top-ten restriction. These contrasts
favor the reviewer more clearly than the semantic matcher.

## Where the fixed rule helped

| Evaluation tasks | Gain over fusion | Nominal 95% interval |
|---|---:|---:|
| Earth science, robotics, Stack Overflow, sustainable living | +0.983 | [+0.345, +1.645] |
| LeetCode, Pony | +0.048 | [−0.132, +0.227] |
| AoPS, TheoremQA questions and theorems | −0.045 | [−0.227, +0.107] |

All four additional Stack Exchange tasks had positive point estimates.
Promotions with raw rank 1–10 contributed +0.433 points. Extending promotion
to ranks 11–100 would have added −0.147 points on shortened histories.
This decomposition depends on the earlier search. In the fresh BM25
paraphrase condition, ranks 11–100 contributed +0.097 instead.

## Prediction and transfer

Training used 307 issues, of which 184 had an actionable choice at least
once. Among 1,077 evaluation issues, 332 had an actionable choice with
shortened histories. Histories of the same question stay together in each
bootstrap sample. The model uses only pre-promotion features at inference.
Fitting uses benchmark labels on the training domains, so this method has
an additional supervision cost.

The logistic model predicted whether an actionable choice was listed as
relevant. Brier loss was 0.187 versus 0.214 for a constant prediction equal
to the training prevalence (lower is better). The weighted predicted rate
was 26.8% and the observed rate was 28.1%. This assesses benchmark membership.
An unlisted document can still be useful.

The separate ridge model predicts the nDCG change from promotion. It can
promote anywhere in the top 100, always retaining both reranker passes.

| Historical input, nine evaluation tasks | Fixed | Adaptive | Adaptive minus fixed, 95% interval |
|---|---:|---:|---:|
| Shortened | 31.979 | 31.801 | −0.179 [−0.392, +0.009] |
| Paraphrased keys with cached reviews | 31.904 | 31.799 | −0.104 [−0.325, +0.093] |
| Paraphrases with fresh BM25 reviews | 31.770 | 31.826 | +0.057 [−0.104, +0.201] |

On shortened histories, harmful changes fell from 2.89% to 1.87% of all
requests, while helpful changes fell from 2.77% to 2.00%. The learned policy
acted on 7.13% of requests versus 10.42% for the fixed policy. An additional
diagnostic uniformly thinned the more active policy in each domain to the
other's rate in expectation. At equal rates, the harm difference was −0.096
percentage points [−0.475, +0.281]. The interval conditions on the observed
thinning rates. Fewer interventions plausibly explain the reduction.

## Reproduction

Run `python scripts/adaptive.py --check` at the repository root. The
[summary](summary.json) includes fitted coefficients, recurrence sensitivity
and per-task effects. The primary comparison is adaptive versus fixed on
shortened histories. Secondary intervals are unadjusted. The original
fixed-rule results were known during study design, and these histories
reuse the same underlying questions. This experiment cannot establish a
leaderboard result or generalization to independent users.
