# BRIGHT comparison and paid-run estimate

This estimate covers a proposed full-agent replication as of 13 December 2026. The project did not run that pipeline. The separate reviewer experiments used smaller, recorded workloads.

## What can be compared

The [official short-document leaderboard](https://brightbenchmark.github.io/) averages nDCG@10 across 12 datasets. On that date the top three were GRAIL (69.4), Mira-Reasoning-Retrieval (66.9) and INF-X-Retriever (63.4). NVIDIA NeMo Retriever's Agentic Retrieval was fifth at 50.9. [NVIDIA's report](https://github.com/NVIDIA/NeMo-Retriever/blob/main/retrieval-bench/submissions/bright_agentic.md) lists 38.3 for the original-query Reasoning-3B encoder alone. Its agent uses Claude Opus 4.5 to search iteratively and select documents, falling back to rank fusion. BRIGHT evaluates ranked retrieval. Generated-answer quality needs its own test.

| Standard retrieval without history | Biology | Economics | Psychology | Three-domain mean |
|---|---:|---:|---:|---:|
| Local E5-small-v2, all 307 questions | 3.54 | 8.26 | 7.54 | 6.45 |
| Published Reasoning-3B | 63.4 | 39.5 | 45.5 | 49.47 |
| Published NVIDIA NeMo agent | 72.8 | 48.7 | 59.6 | 60.37 |

Only the first row was run locally on all 307. The NVIDIA means are calculated from the rounded per-domain values. The recurring development score of 62.13 uses 77 questions, extra relevance information and outside-pool insertion. It cannot be compared to 60.37 or assigned a rank on the dashboard.

## Evidence required for a state-of-the-art claim

1. **Standard BRIGHT.** Freeze a history construction rule that never accesses evaluation labels, future test questions or test-derived paraphrases. For example, build memory from disjoint, timestamped support interactions before evaluation. Check eligibility with the organizers before using external history. With no eligible history, the current promotion mechanism abstains and cannot improve the base ranking.
2. **Full coverage.** Use the [official benchmark](https://github.com/xlang-ai/BRIGHT) version, all 12 short-document datasets, exclusions, relevance corrections and evaluation code. Preserve query-level rankings, model versions, prompts, costs and failure rates. A new best score would have to exceed the then-current leader under comparable rules. Obtain paired runs for the leading competitor before claiming statistical superiority over it.
3. **Recurring workload.** Compare each strong base retriever with and without Librarian, plus a calibrated semantic cache and the full agent with identical external history, passage access and budgets. Test only one prespecified policy on fresh requests collected independently of historical interactions. Report the effect on recurring issues, harm on new ones, and latency and annotation cost. Bootstrap by issue or user and repeat stochastic inference.
4. **Scope.** A win on a new recurring workload supports a claim on that workload. A general claim also needs replication across independent real-world collections. Opening these 230 questions ends their use as a fresh test for later tuning.

## Estimated cost of the proposed agent run

The [Hugging Face split inventory](https://datasets-server.huggingface.co/size?dataset=xlangai/BRIGHT) totals 1,384 questions. [Anthropic's Opus 4.5 pricing](https://platform.claude.com/docs/en/models/opus-4-5/overview) is $5 per million input tokens and $25 per million output tokens. The model is scheduled for retirement on 22 January 2027. The service checked for this estimate did not list Opus 4.5. Access and tariffs may change.

Runpod's live secure Pod catalog returned NVIDIA A40, 48 GB, MEDIUM availability, $0.59 per GPU hour. One card is a sizing assumption for the 3.2B retriever (roughly 6.4 GB at two bytes per weight before activations, index and runtime). Claude inference is billed separately. Stock and prices can change.

These are planning scenarios per full agent run. Input and output counts sum **all calls per question**, including repeated context. GPU durations are assumed, not measured. No cache discounts, provider markups, retry overhead, storage or transfer fees are included.

| Input / output per question | Claude per question | Claude for 230 | Claude for 1,384 | GPU hours for 1,384 | Combined for 1,384 |
|---|---:|---:|---:|---:|---:|
| 20k / 2k | $0.15 | $34.50 | $207.60 | 24 | $221.76 |
| 100k / 4k | $0.60 | $138.00 | $830.40 | 72 | $872.88 |
| 500k / 8k | $2.70 | $621.00 | $3,736.80 | 240 | $3,878.40 |

These are scenarios, not bounds. A second complete agent run would roughly double the total. If Librarian acts only after the agent returns a ranking, reuse that ranking to avoid a second agent call and label this as post-processing. Do not assume the agent returns a full top 100. Freeze how short lists and fallbacks are handled before scoring.

**Proposed pilot, maximum $15 total.** Use six development questions, two per available domain, and one secure A40 for at most two hours ($1.18 at the quoted rate). Limit Claude charges to $12 across all calls, reserving $1.82 for storage and other costs. Require a working model route and enforceable budget controls before launch. Stop early if a call's maximum cost would exceed the remaining allowance. Record actual tokens, list lengths, GPU time, storage, failure and truncation rates before revising the full-run estimate. Pilot questions measure cost and feasibility only. No further expenditure is authorized by the pilot.
