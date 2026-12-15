# Validation on 230 additional GroupRank queries

Additions to the original protocol. After one invalid group response in the first batch, include a check excluding queries with any parse failure, retaining the original histories. After seeing the primary results, also test promotion after fusion without bypass using either the top-ten trigger or any matched passage within the pool. Both are exploratory.

Freeze before generating GroupRank-7B outputs. The other 77 development questions determined the depth. Biology, economics and psychology have 77, 77 and 76 remaining questions respectively. These 230 probes are new to the GroupRank depth comparison, but prior retrieval results and review decisions are known. No DIVER-v3 run is involved.

Use all 100 histories from a deterministic half-sample of the remaining questions of each task, NumPy seed 20261213 plus task index as for the twelve-task replay. Match to shortened earlier queries with the frozen E5 margin 0.06. Use the archived single Flash decision. Apply equal task weights and 50% recurrence. Keep all queries and use the pinned original-query DIVER top 100 and DIVER-GroupRank-7B worker with two shuffles, 10 passages per group. Report parser failures. Do not silently omit queries.

Primary contrast against always reranking. If the Flash selection ranks 1–10 in the original-query top 100, bypass reranking and put that document first. Otherwise use GroupRank. Use a paired within-task question bootstrap (10,000 draws) and the prior research targets of at least 20% fewer reranker calls and a lower 95% bound above −1 nDCG@10. Separately test for a gain with the lower bound above zero. Report absolute scores, skipping, tokens, frequency of improvements and harms.

Controls are raw retrieval alone, random skips at the same per-task rate, identical skip mask without promotion, and the existing fusion of GroupRank with the current raw top 20. Also test the same top-ten rule using that fusion on delegated requests. The latter comparisons, recurrence sensitivities, and pooled results are exploratory.
