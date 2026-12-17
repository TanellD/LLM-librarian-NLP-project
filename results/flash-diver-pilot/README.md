# DeepSeek V4.1 Flash on historical DIVER passages

The pilot reviewed 120 historical questions, ten per BRIGHT task. Each request contained the abbreviated question and DIVER-Retriever-4B's first 20 passages in order. DeepSeek V4.1 Flash chose one passage or abstained. The prompt required a direct answer or essential reasoning step under matching conditions. Sampling used the ten smallest SHA-256 digests of `flash-diver-v1|task:question_id` within each task, without judgments. The reviewer did not see full questions, benchmark judgments or current rankings.

## Observed results

64 of 120 historical lists contained a listed positive. A passage can be promoted on a correct match only if it is at positions 2–100 in the current ranking. Listed share is measured against BRIGHT judgments, which may omit relevant passages.

| Selection | Listed / accepted | Listed share | Listed / promotable | Pilot nDCG@10 |
|---|---:|---:|---:|---:|
| No feedback | — | — | — | 34.28 |
| First DIVER passage | 19 / 120 | 15.8% | 9 / 64 | 32.90 |
| MiniLM-L6-v2 | 13 / 57 | 22.8% | 5 / 32 | 33.59 |
| DeepSeek V4.1 Flash | 32 / 79 | 40.5% | 16 / 45 | 34.67 |

This direct replay restricts both probes and histories to ten sampled issues per task. Each of 100 histories stores five issues. The score is task-macro nDCG@10 × 100 at 50% recurrence. Flash gained 0.39 [−0.38, 1.20] against published reasoning-query DIVER without memory. Restricting history reduces the number of competing requests.

## Projection to the full workload

The [full MiniLM experiment](../diver-review-v1/README.md) uses larger histories. To retain the same competitors, I used its frozen E5-small-v2 matches with margin 0.03 across all 1,384 probes. Each probe in each history matches at most one earlier source before any review decision is consulted. I attributed changes to that source, including false matches. For each task with n issues, the estimated total is the sum of the ten sampled source effects times n/10, the inverse inclusion probability. Task averages weight recurring and unfamiliar traffic equally. The code verifies that using every source reproduces the full MiniLM results.

Flash's projected change is **+0.305 [−0.488, 1.125]** against 32.578, giving an estimated 32.883. Recurring requests gained 0.726 and unfamiliar requests lost 0.117. On the same sampled sources the Flash advantage over MiniLM is +1.051 [0.290, 1.855]. The full MiniLM score is known separately and should not replace the sampled control in the paired difference. Intervals use 10,000 paired source resamples within tasks, conditional on histories and decisions. The sample is small and these exploratory intervals do not include repeated reviewer calls. No gain over DIVER is established.

## Costs and replay

All 120 responses passed model, finish and integer checks. The run used six concurrent requests, no retries, temperature zero, thinking disabled and a maximum of 64 output tokens. API usage totaled 813,738 input and 240 output tokens. The estimated cost was $0.24–$0.49. I used $0.30 per million input tokens and $1.20 per million output tokens for the lower estimate, then doubled both rates for the [upper bound](../../scripts/flash_review.py). The preflight reserved $1.881 against a $2 pilot ceiling. No other questions were sent.

Run `python scripts/score_flash_diver.py --check` to reproduce [the estimates](summary.json) using [frozen choices and request hashes](votes.json). The offline builder `python scripts/flash_diver_pilot.py` requires cached public BRIGHT Parquet files. The paid option is separate and requires spending authorization. No credential or passage text is included here.
