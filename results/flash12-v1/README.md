# Single-model offline review on all twelve BRIGHT tasks

The [earlier protocol](../bright12-v1/README.md) supplies the same 1,384 abbreviated requests, 4,152 BM25 candidates, DIVER-Retriever-4B rankings with GPT-4 reasoning queries, E5 matches, 100 histories and 50% recurrence. Only historical acceptance changes. Each Flash decision is cached once. No reviewer is called at retrieval time.

| Reviewer | Overall nDCG@10 | Recurring only | Historical choices | Listed positives | Rankings changed |
|---|---:|---:|---:|---:|---:|
| DIVER alone | 32.58 | 32.53 | — | — | 0% |
| MiniLM | 32.12 | 31.63 | 579 | 74 | 9.89% |
| DeepSeek V4.1 Flash | 32.40 | 32.18 | 117 | 14 | 1.91% |

The paired difference for Flash was −0.17 [−0.27, −0.08] against DIVER alone and +0.29 [+0.09, +0.48] against MiniLM. Randomly retaining MiniLM interventions at the Flash rate within each task gave an expected 32.45. Flash's difference against this matched-rate control was −0.04 [−0.14, +0.05]. All intervals condition on one fixed set of decisions.

## Failure analysis

Four questions gained and 36 lost nDCG after averaging histories. Only 131 requests had any official positive available to select. Flash abstained on 113 of those and selected an unlisted passage on four. The other 1,253 requests could not yield a listed positive for that issue with any reviewer. Across all cases, 14 of 117 Flash selections were listed (12.0%) versus 74 of 579 for MiniLM (12.8%). Incomplete judgments limit interpretation.

Of 173 eight-case batches, 138 returned eight abstentions. Cases within a batch could affect each other. A single-case review on a randomly selected sample should precede attributing this pattern to model capability. Storing the choices offline does not eliminate errors caused by insufficient evidence or a vague historical question.

## Execution and reproduction

Only `deepseek-v4.1-flash` via Router.cheap was called. The first format pilot requested detailed passage labels for 24 issues, and two of three batches failed validation. All three were discarded. A single eight-digit output per batch replaced the detailed format throughout the full run, including the pilot. Each digit indicates abstention or a passage position (1–3). One invalid batch was retried once. All 1,384 final choices passed format and coverage checks. No raw prompts, API keys or documents are included in this directory.

Across 177 requests including the initial format pilot and retry, reported usage was 1,310,278 input and 826 output tokens. The [Router.cheap pricing catalogue](https://router.cheap/api/pricing) implies an estimate of $0.39 at the off-peak rate or $0.79 at the conservative peak rate including the 2× multiplier. These estimates are based on reported tokens, not a billing receipt. The approved cap was $4.

Run `python scripts/score_flash12.py --check` to replay [accepted decisions](votes.json) and compare with the [reported statistics](summary.json). The summary's automatic field denotes the original MiniLM control. The Flash field contains the new results. The optional `scripts/flash_review.py` prepares inputs locally from the original caches. Its explicit paid mode uses concurrent requests and price checks. No further spending is needed for replay.
