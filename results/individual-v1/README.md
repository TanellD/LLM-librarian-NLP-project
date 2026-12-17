# One question per reviewer call

Ten cases per task were sampled by SHA-256 of the issue key with a fixed prefix. The same shortened question and three passages were presented in the same order. The output instruction changed from eight digits to one and the Flash token limit changed from 256 to 32. Cases with any disagreement among MiniLM, batched Flash and individual Flash were sampled by a second hash for GPT-6.1 Sol. Selection used no relevance judgments.

| Reviewer | Accepted / 120 | Listed selections | Accepted / 24 disagreements | Listed selections |
|---|---:|---:|---:|---:|
| MiniLM | 56 | 2 | 20 | 1 |
| DeepSeek V4.1 Flash in batches | 4 | 0 | 2 | 0 |
| DeepSeek V4.1 Flash individually | 30 | 2 | 11 | 1 |
| GPT-6.1 Sol individually | — | — | 3 | 0 |

Six pilot cases and two disagreements had a listed positive available. Individual Flash changed 33 decisions. These small denominators limit conclusions about accuracy. Unlisted passages may also be relevant.

Replacing only the 120 sampled judgments in the previous all-task replay moved nDCG@10 from 32.405 to 32.369. Overriding 24 of those with Sol yielded 32.388. Both paired intervals against the old run included zero. The other 1,264 decisions stayed fixed. These are partial substitutions, not estimates of a fully unbatched deployment.

The [usage counts](usage.json) include 120 Flash and 24 Sol calls, all validated against the request digests. Estimated spend at the [rates recorded for this run](../../scripts/individual_review.py) is $0.20–$0.24, excluding possible billing adjustments. No additional inference is needed to run `python scripts/score_individual.py --check`. The optional paid driver requires the original local batch inputs.
