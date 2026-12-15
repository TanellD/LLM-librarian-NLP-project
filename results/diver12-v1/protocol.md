# Paired DIVER experiment, 12 tasks

Analysis specified before scoring the new rankings. This follows earlier exploratory work on these questions.

* Primary outcome is the task-macro change in nDCG@10 (0–100) versus the published reasoning-query DIVER-Retriever-4B ranking. The earlier request is the first half of the original words rounded up, capped at 24. Use the existing 100 fixed within-task histories and 50% recurrence. Also report the nine tasks outside the three used to design the mechanism.
* The secondary full-repeat arm uses the original question verbatim. The 77 reworded earlier requests are a separate exploratory comparison with the original development histories. All three use independent full-corpus AQ-MedAI/Diver-Retriever-4B-1020 retrieval after exclusions. The worker receives no relevance judgments as inputs to retrieval.
* Keep E5-small-v2 margin 0.03 and weighted reciprocal rank fusion fixed. For current rank r and historical rank h, score 1/(60+r) + 0.1/(60+h), with zero bonus when absent from the historical top 20. No insertions outside the current 100.
* Controls are literal lookup, prefix-aware lookup on shortened inputs, original-query-only retrieval, and always combining the current original and reasoning rankings. Recomputing a synthetic prefix on demand is also possible. No historical match may access an entry outside its sampled history. Do not interpret exact lookup on full repeats as independent evidence for semantic matching.
* Use 10,000 paired question bootstrap draws within tasks, conditioning on stored rankings and histories. Only the twelve-task shortened E5 comparison is primary. All other comparisons are exploratory. Record gains separately on familiar and unfamiliar issues. No GPU transfer of evaluation labels or model tuning on outputs.
* Test quality against these retrieval baselines. This is not a run of DIVER-v3-GroupRank. Do not equate the measured cost of offline corpus encoding to production query cost.
