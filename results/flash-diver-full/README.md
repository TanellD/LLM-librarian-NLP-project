# Offline DeepSeek V4.1 Flash review on recurring BRIGHT

At 50% recurrence, Librarian improved reasoning-query DIVER-Retriever-4B by **0.412 points [0.098, 0.739]** on the fixed twelve-task workload. This is a completed replay with 1,384 historical decisions. The pilot's 120 decisions were reused. The other 1,264 requests received the same prompt, with twenty abbreviated-query DIVER passages each. The reviewer saw neither current questions nor relevance labels.

| Workload and current ranking | No memory | With Flash | Paired change [95% interval] |
|---|---:|---:|---:|
| All questions, reasoning query | 32.58 | 32.99 | +0.412 [+0.098, +0.739] |
| Pilot excluded, reasoning query | 32.35 | 32.80 | +0.450 [+0.129, +0.816] |
| All questions, two rankings fused | 33.39 | 33.64 | +0.248 [−0.035, +0.549] |
| Pilot excluded, two rankings fused | 33.13 | 33.43 | +0.304 [+0.011, +0.623] |

The [protocol](protocol.md) defines the primary comparison. Each history stores half of the task's questions rounded down. Matching uses E5-small-v2 with a 0.03 margin. An accepted document moves to first place only within the current top hundred. The stronger control combines the [published reasoning-query ranking](../diver12-v1/README.md) with the original-query top twenty. Reasoning-query DIVER with memory scored 0.40 points below fusion without memory [−0.88, +0.09]. The secondary pilot-excluded runs rebuild histories without those 120 issues. Earlier experiments used these data. This evidence does not establish a BRIGHT leaderboard improvement or superiority over DIVER-v3-GroupRank.

![Task-level changes in nDCG and feedback quality](../figures/flash_full.svg)

## Feedback and recurrence

Flash selected 833 passages and 271 were listed positives (32.5%). Of these, 126 were already first on the full question and eight were outside the top hundred. The remaining 137 could be promoted on a correct match. Missing judgments do not prove irrelevance. Replacing [MiniLM](../diver-review-v1/README.md) on the same candidates improved mean nDCG@10 by 0.90 [0.58, 1.23].

* Recurring questions gained 0.91 [0.28, 1.56]. Unfamiliar questions lost 0.083 [−0.149, −0.020].
* Correct matches to listed passages contributed +1.172 points, matches to unlisted passages −0.717 and incorrect matches −0.044.
* Rankings changed on 18.3% of requests. Averaged across histories, 108 questions improved and 168 declined. Larger wins outweighed more frequent losses.

## Uncertainty

An [exploratory rank filter](rank_gate.json) kept Flash choices only when the earlier DIVER ranking placed them in the top three. The listed share rose to 182/461 (39.5%) versus 89/372 (23.9%) for discarded choices. The mean score fell to 32.79, a difference of −0.204 [−0.449, +0.024] versus keeping all Flash choices. Excluding the pilot produced a similar difference of −0.223 [−0.494, +0.022]. The reviewer still saw twenty candidates, so the filter saves no review tokens. Run `python scripts/flash_rank_gate.py --check` for this comparison.

Task-macro scores weight the twelve tasks equally and multiply nDCG@10 by 100. Intervals use 10,000 paired question resamples within tasks, holding the 100 histories and model responses fixed. Task intervals are pointwise. Seven tasks improved. Omitting Sustainable Living reduced the mean gain to +0.15 [−0.15, +0.46]. Resampling whole tasks instead gave [−0.29, +1.16]. Generalization to other tasks is uncertain.

## Verification and cost

An [offline confirmation check](confirmation.json) compared the same Flash choices with the cached MiniLM selections on identical candidates. Discarding explicit disagreements but allowing MiniLM abstentions left 178 listed among 505 accepted and scored 32.67. Requiring exact agreement left 52 listed among 131 accepted (39.7%) and scored 32.56. Compared with Flash alone the two changes were −0.319 [−0.565, −0.087] and −0.425 [−0.729, −0.139]. Neither check saved Flash calls. This exploratory comparison does not evaluate Pro. Replay with `python scripts/flash_confirmation.py --check`.

Run `python scripts/score_flash_full.py --check` to replay [the full results](summary.json) from the [pilot](../flash-diver-pilot/votes.json) and [remaining decisions](votes.json). The scorer independently reconciles changes by current probe and historical source. Run `python scripts/plot_flash_full.py --paper` with Matplotlib to render the figure.

All 1,264 additional responses were verified against the request hashes and model. Two explanations ending with a separate zero were counted as explicit abstentions after inspection. No request was repeated. Usage was 8,531,626 input and 2,606 output tokens for the additional run. At the checked [Router.cheap rates](https://router.cheap/api/pricing), the estimated cost was $2.56–$5.13 for this run and $2.81–$5.61 including the pilot. These tariff estimates are not billing receipts.
