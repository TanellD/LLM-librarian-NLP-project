# Can a cached DIVER ranking avoid reasoning-query expansion?

This offline analysis uses 230 previously reserved questions, 100 simulated histories within each of three tasks and 50% exact recurrence. These questions have appeared in other analyses. The original-query DIVER-Retriever-4B top 20 is presumed available from a prior interaction. The fallback is the published reasoning-query DIVER ranking. Historical and current lists are combined using the [fixed weighted reciprocal rank rule](../history20-v1/README.md).

The decision feature is the difference in original-query DIVER similarity between the first and second document. The threshold is the median gap on the 77 development questions, calculated separately by task without relevance judgments. On an exact repeat at or above threshold, return the cached list. On another repeat, fuse both lists. For a new question, use the reasoning-query ranking. The random control skips the same expected number of repeats in each task and history, with its score integrated analytically.

| Policy | Overall nDCG@10 | Current expansions avoided |
|---|---:|---:|
| Reasoning queries throughout | 40.50 | 0% |
| Combine original and reasoning queries throughout | 42.60 | 0% |
| Combine on repeats | 41.51 | 0% |
| Skip by score gap | 40.40 | 24.89% |
| Random skip at matched rate | 40.73 | 24.89% |
| Skip on every exact repeat | 39.91 | 50% |
| Always use original queries | 39.54 | 100% |

The selective gain versus reasoning queries was −0.11 [−1.37, +1.14]. Against random skipping it was −0.33 [−1.03, +0.35]. The intervals are paired 95% bootstraps across questions within tasks. There is no demonstrated advantage for this confidence signal and no established equivalence. The highest score came from combining both rankings on every query, even before considering history.

These percentages count simulated current requests avoiding an expansion. They do not measure API calls, cost or latency and exclude the first encounter. If the reasoning ranking itself was already cached, literal reuse on exact repeats could retain the baseline at 50% fewer current expansions by construction. The selective policy addresses a narrower setting where only original-query results were stored.

Run `python scripts/diver_skip.py --check`. The tracked score differences come from the three original-query archives via `--export`.
