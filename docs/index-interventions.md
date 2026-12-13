# Changing retrieval before the final ranking

14 December 2026. Exploratory reuse of previously examined questions. Freeze the following choices before scoring. All tests use official labels for evaluation, 100 histories, 50% recurrence, equal domain weights, paired question intervals and incoming exclusions.

1. Rerank the current first seven passages with MS MARCO MiniLM-L6-v2. Add unseen alternatives from the six mixed historical results when matched. Sort the combined set by MiniLM logit without forcing first place, preserve the old tail and truncate to 100. Compare with the seven alone and with the same count of fresh full-question BM25 alternatives on the same requests. Use all five rankings.
2. For 230 E5 title histories, expand matched queries in embedding space using the stored passage with the highest positive title MiniLM logit among the original three E5 results. Combine three parts original query vector with one part passage vector. Compare against the unmodified ranking and the same weighting with the current leader on identical requests. Search the entire domain. Repeat without the title.
3. Prepend the historical title to each accepted document and re-embed it once. In each history replace only available accepted entries, without requiring an online match. As an equal-count control prepend a same-word-count extract from the passage itself. Use 512 tokens including the E5 passage prefix. Repeat without the title. No verified human explanation is available for the 230 histories, so test only the historical title. The title-free variant uses the original relevance labels as a proxy.

Primary outcome is nDCG@10. Also measure recall@100. These are exploratory paired intervals without multiple-testing adjustment.
