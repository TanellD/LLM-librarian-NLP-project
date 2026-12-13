# Can Librarian avoid a full agent session?

**The primary rule would skip 14.52% of sessions on the development replay. Whether it beats NeMo remains unknown.** The most conservative majority rule would skip 5.07% and could lose at most 0.41 nDCG@10 points on this fixed sample. Neither result establishes a dollar saving.

[Protocol](../../docs/agent-routing-protocol.md) · [All development results](summary.json) · [E5 transfer check](transfer.json) · [Cost assumptions](../../docs/leaderboard-and-cost.md)

## Scope

The unchanged baseline runs the NVIDIA NeMo Retriever agent with Claude Opus 4.5 on every request. Its query-level scores and usage are missing. This study evaluates the **other branch** of that system from frozen local rankings. First run the original-query NVIDIA Llama NV-Embed-Reasoning-3B encoder and match against the earlier requests with E5-small-v2, requiring a 0.03 margin. Either return a local list or delegate unchanged. An accepted passage already at rank one can avoid a session even when the ranking does not change.

Use 77 development questions, 100 half-domain histories, 50% recurrence and equal domain weights. The primary criterion is an AI majority Direct passage in the current top ten. The predeclared engineering targets are at least 20% fewer agent sessions and at most one point of overall quality loss. Other overlap rules are exploratory.

## Results

| Policy | Sessions skipped | Distinct skipped probes | Local score on skips | Worst possible change |
|---|---:|---:|---:|---:|
| AI majority confirms rank one | 5.07% | 10 | 91.88 | −0.41 |
| AI majority in top ten, promote | 14.52% | 26 | 71.50 | −4.14 |
| Same gate, preserve order | 14.52% | 26 | 73.65 | −3.83 |
| Original earlier hybrid first result in current top three, preserve order | 4.65% | 7 | 83.63 | −0.76 |
| Generated earlier hybrid first result in current top three, preserve order | 9.76% | 20 | 86.05 | −1.36 |
| Any generated earlier top-three result in current top ten, preserve order | 26.39% | 48 | 59.68 | −10.64 |

The original hybrid rule uses BM25 and E5-small-v2 without generative inference. The generated overlap rule uses an offline DeepSeek explanation but no panel. Neither requires an online generative call to decide. The majority rule assumes prior passage review.

- At 50% recurrence the primary policy skips 14.52% (95% interval 9.77–19.69%). At 10% recurrence it skips 3.15%. At 75% it skips 21.62%.
- At identical routing frequency, promotion changes overall quality by −0.31 points versus keeping the local order (−1.58 to +1.04). There is no demonstrated benefit from promotion here.
- For the rank-one rule the fixed replay bound is −0.41. Resampling the questions gives an interval of −1.10 to −0.03 for that bound. This is not a population guarantee.
- E5 transfer is a warning against treating agreement as proof. On the 230 exposed questions, title top-three overlap with the full-question E5 top ten would bypass 31.30% at only 7.24 points on bypassed requests. Removing the title gives 19.21% and 9.64 points. This uses the same E5 retriever for both lists, unlike the development test.

## Which measurements are missing?

Let s be skip probability, L the conditional local score, and A the unknown score of the agent on those exact requests. The paired overall gain equals s × (L − A) if both policies use identical agent outputs on fallback. The worst change uses A = 100. The minimum acceptable quality for a one-point loss corresponds to A ≤ L + 1/s. The broad 26.39% rule therefore needs A ≤ 63.46. The published 50.9 average has a different query mix and cannot fill in A.

The six deterministic pilot keys are biology 30 and 48, economics 78 and 89, psychology 31 and 51. The sample is enriched for potential skips. It tests feasibility and per-session usage only. The primary comparison needs 26 distinct traces with a single fixed agent ranking per question. The broader rule needs 48. The traces are reused across histories. Resampling questions cannot capture model stochasticity. All 77 probes are needed to measure the denominator for percentage token and spend savings.

The exact Claude Opus 4.5 route was unavailable. No agent calls or substitute-model runs were performed.

## Reproduce or add traces

Run `python scripts/agent_routing.py --check`. This is offline. The original summary keys are policy, confirmation depth, and recurrence weight. The overlap keys are search source, earlier depth and later depth. The transfer check uses `python scripts/routing_transfer.py` with [additional local inputs](../reserved-e5-v1/README.md).

To add a private measurement file, use a JSON object keyed by the domain and query ID. Each value must contain ndcg10 (0–100 points under the same exclusions and labels), calls (positive integer counting all model invocations), and usd (nonnegative total cost of those invocations). Use `python scripts/agent_routing.py --check --traces runs/agent.json --partial` for the pilot. Missing scores receive bounds from 0 through 100. Remove --partial for a complete paired comparison. The script reports both promotion and the same gate with the original order. It does not launch jobs or validate provider identity. Retain raw model receipts and rankings separately for verification.

Compute net savings per incoming request by subtracting incremental local costs and amortized history costs from gross avoided agent cost. Account for shared retrieval work only once. For example, with the primary gate and hypothetical avoided sessions costing $0.60 each, the gross ceiling for additional spending is about $0.087 per incoming request. The actual price must be measured on the skipped subset. No session cost was measured here.
