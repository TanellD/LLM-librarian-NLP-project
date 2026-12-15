# Does Pro improve on Flash?

**Retain Flash for this workload.** The paired Pro pilot found no reliable improvement in the share of accepted passages listed as relevant or in retrieval. A full Pro experiment was not run.

The [protocol](protocol.md) fixes ten requests in each of twelve BRIGHT tasks. I verified the [original Flash request](../flash-diver-pilot/README.md) hashes and changed only the model field. All 120 responses returned the requested model ID `deepseek-v4-pro-0813`. The [Router.cheap source catalogue](https://router.cheap/api/pricing) maps it to `deepseek-v4-pro` on DeepSeek Last Resort. The specific 0813 backend revision cannot be confirmed.

| Review policy | Pro calls | Listed / accepted | Listed share | Pilot nDCG@10 | Paired difference vs Flash [95% interval] |
|---|---:|---:|---:|---:|---:|
| Flash | 0 | 32/79 | 40.5% | 34.671 | — |
| Pro | 120 | 28/78 | 35.9% | 34.255 | −0.416 [−1.207, +0.311] |
| Use Pro for Flash abstentions | 41 | 33/87 | 37.9% | 34.669 | −0.001 [−0.112, +0.131] |
| Use Pro for Flash choices at ranks 4–20 | 28 | 32/75 | 42.7% | 34.695 | +0.025 [−0.655, +0.616] |
| Require identical Pro confirmation | 79 | 20/45 | 44.4% | 34.475 | −0.196 [−0.858, +0.369] |

The last three rows reuse the same paid decisions. Pro replaces Flash on escalation, including zero choices. Agreement retained only 9 listed passages eligible for promotion, compared with 16 for Flash. Of the 41 Flash abstentions, Pro accepted eight and only one was listed. The listed-share difference for Pro alone was −4.61 percentage points [−13.57, +3.86]. Relevance judgments can omit useful passages.

The table uses the restricted 120-question replay. Reasoning-query DIVER-Retriever-4B scored 34.277 before promotion. The earlier pilot's source-based projection to the larger histories gave 32.883 for Flash and 32.565 for Pro, a paired change of −0.318 [−1.113, +0.435]. Those projections are separate from the [completed 1,384-question Flash replay](../flash-diver-full/README.md). Uncertainty uses 10,000 paired resamples of historical sources within each task with the 100 histories fixed at 50% recurrence. The comparisons are exploratory.

## Cost accounting

The 120 validated Pro calls reported 823,095 prompt and 247,338 completion tokens, compared with 813,738 and 240 for Flash. The requested output limit was 64 and thinking was requested off. The server reported much higher completion usage despite single-number answers. All reported tokens were counted.

Successful Pro calls occurred in the verified off-peak UTC afternoon of 15 December 2026. At 0.66 and 1.98 per million tokens, multiplied by nine for the route's balance accounting, they total 9.297 balance units. The same usage at peak would total 18.593. The conservative ledger ended at 10.855 including two unresolved attempt reservations and a 0.10 connectivity buffer, excluding explicit service denials. This is budget accounting, not a billing receipt. Source discounts and the purchase price of balance units affect actual cash cost. No Flash review was repeated. Only this Pro pilot had the $20 limit.

Run `python scripts/score_pro_pilot.py --check` to verify [the paired estimates](summary.json) from [the frozen choices](votes.json). The cost columns for simulated combinations use each reviewer's original source multiplier under common off-peak and peak scenarios.
