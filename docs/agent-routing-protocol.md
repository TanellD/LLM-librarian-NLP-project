# Selective agent invocation on repeated questions

Exploratory protocol, 13 December 2026, before computing the routing results. Existing development outcomes were already known. This is a new analysis of the frozen 77-question workload. The 230 exposed transfer questions do not enter this screen.

## Decision before the expensive call

Use the existing E5-small-v2 margin of 0.03, 100 histories and 50% recurring traffic. Run original-query NVIDIA Reasoning-3B for every probe. The primary automatic route accepts an issue with an earlier AI majority Direct passage that is independently present in the current top ten. On acceptance promote that passage and return the local list. Otherwise delegate to the full agent unchanged. A rank-one confirmation still saves an agent invocation. A fallback must have the same inputs and ranking in both arms. Reuse one frozen agent trace per later question.

Controls use the same gate and either keep the original order on a hit or change the acceptance rule. Include the original historical hybrid top result without any LLM, the generated-search top result, the supplied-positive and three-check oracle references, and a query-match-only control returning the current dense ranking. Check eligibility at depths 1, 3, 10 and 100. Include a simple agreement rule that skips the agent only when the original history top result equals the current first result. All history-based checks use only the matched key. No online routing rule may inspect gold labels or the future agent response.

## Evaluation

An engineering target for this screen is at least 20% fewer full-agent invocations and a paired nDCG@10 loss no worse than one point. These are proposed targets, not evidence of success. Measure the share routed locally, exposure on unfamiliar questions, and the mean score of the local list conditional on skipping. This last score is the maximum conditional agent mean for a point-estimate tie. For the one-point margin the threshold increases by one divided by the skip fraction. Also compute a conservative lower bound assuming the agent achieves 100 on every skipped case. Never assign the agent an unconditional published mean on this subset. Compare the local ranking against leaving it unchanged at the same invocation count.

The comparator always calls the full agent. Savings are counted in sessions, separately from model calls, tokens and dollars. A request may take several model calls. Account for the cost of the dense prepass on every question and earlier review separately. The same sessions served on fallback cancel in the paired difference. Bootstrap queries within domain with histories fixed. A difference from six pilot queries is not a confirmatory estimate.

## Pilot eligibility and scope

Select two eligible primary-policy questions per domain by sorting SHA-256 of the string agent-pilot-v1| followed by the question key. Do not select by relevance, scores or agent outputs. If a domain has fewer than two, report the shortage. This pilot estimates feasibility and tokens on potential skips only. Do not infer whole-workload spend from this enriched sample. The agent comparator requires the original Claude Opus 4.5 route.
