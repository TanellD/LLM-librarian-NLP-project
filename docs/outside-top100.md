# Historical recovery beyond the current top 100

14 December 2026. Exploratory follow-up on previously examined BRIGHT questions. The initial overlap audit showed few opportunities outside the stronger retrievers' pools. The main test uses the six mixed candidates and MiniLM rule from the previous study. Retain the existing 100 histories, E5 margin, 50% recurrence and paired question bootstrap.

1. Distinguish a missing positive from a complete miss (no listed positive among the current 100). Count eligible historical positives for the same issue independently of matching. Also measure coverage as storage expands using the earlier wording with E5 and BM25 up to depth 100 per engine. This deeper search is a diagnostic only.
2. Use the matched history to consider only passages missing from the top 100. Exclude prohibited documents for the incoming question. Insert the best MiniLM passage at rank one only if its full-question logit exceeds both zero and the current leader. Truncate to 100. Measure nDCG@10, recall@100, newly recovered questions and losses.
3. Compare with an equal number of unseen BM25 documents retrieved using the incoming question on the same matched requests. Compare joint selection over all six against the previous in-pool policy. Compute an optimistic bound allowing a label-aware evaluator to choose one unseen result or abstain.
4. Only the diagnostic ceiling and evaluation may consult labels. No new external models or paid calls.
