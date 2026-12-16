# Comparing retrieval memory on CQADupStack

This is an exploratory extension of [the archived test](../cqa/protocol.md). The v1 scores are known. This plan fixes the new comparisons before scoring the adaptations. The eight forums cannot serve as a fresh confirmatory test.

## Common inputs

Keep all 914 probes, the same earlier titles, document exclusions, lower-ID rule, existing relevance links, 100 half-sample histories per forum and 50% recurrence. Each test request reads a snapshot. No test request writes to memory. Use the existing BM25 top 100, E5 title reranking and weighted rank fusion for the current list. Check the original fusion and Librarian scores by forum. Use the v1 fixed Librarian (E5 gap at least 0.06, top-ten eligibility, MiniLM review) in both primary contrasts.

## Policies

- Proximity lookup, following [Bergman et al., Algorithm 1](https://arxiv.org/html/2503.05530v1#S3). Look up the nearest available historical query by E5 cosine. If it clears an absolute threshold, return its earlier ranked list. Otherwise run the current fusion. Rebuild earlier lists with the same BM25 and E5 fusion as for new queries. Return cached results even outside the current pool. No insertions or evictions during evaluation. Select the threshold separately for each held-out forum by maximizing mean nDCG@10 over the other seven. Try 0.70 through 1.00 in increments of 0.01 and the option of always missing. Break ties toward the stricter rule. Also check a reviewed cache (move the same MiniLM choice first within the historical ranking) and a control that reuses a list only on Librarian's matches.
- ERM key update, following [Hu et al., equations 5–8](https://proceedings.mlr.press/v306/hu26ac.html). Generate two expansion units per accepted historical title using local FLAN-T5-base, a rephrasing and a possible answer. Use the existing MiniLM choice as an automatic proxy for accepted feedback. On the eligible history, keep positive cosine gains against the earlier title, weight by softmax within that title and accumulate per document and unit. Add up to two highest-scoring units to each affected E5 title vector and normalize. Apply one update batch before reranking the same raw top 100. Keep the raw rank bonus fixed. No iterative generation, ground-truth verifier or saturation loop. As a control, add the mean of the accepted historical query vectors instead.
- Retain the previously reported no-margin Librarian as a secondary comparison. The no-memory reference always uses the current fused ranking.

## Analysis

Average binary nDCG@10 in points over questions and histories as in the primary paper, then average forums equally. Report per-forum values, the two direct differences (fixed Librarian minus each published-rule adaptation), the fraction of requests served from cache and changes relative to fusion. Bootstrap paired questions within forums with all their history contributions intact, seed 20261213, 10,000 draws. Refit the cache threshold in every draw. Use two-sided 97.5% intervals for the two primary differences (Bonferroni family level 95%). Other intervals are pointwise 95%. Hold forum identities, historical records, generations and rankings fixed. Do not infer latency, answer accuracy or leaderboard position from these comparisons.
