# Paraphrase robustness plan

Freeze before requests. No new underlying issues or relevance labels. This
is a transfer test across wording and historical search, not an independent
holdout of unseen issues. All later rankings and all earlier ablation outcomes
on shortened queries are known.

1. Faithful historical DIVER test on the existing 77 synthetic paraphrases.
   Use their own cached DIVER top 20, offline Flash review and existing histories.
   These are development issues. No selection on the outcome.
2. Larger wording robustness test on all 1,384 issues. Generate one paraphrase
   per public question with Flash using no passages or reference answers. Match
   each original to historical paraphrases using the same E5 model. Search the
   full task corpus locally by BM25 for the historical top 20, excluding blocked
   documents. Flash judges that list. This changes historical retrieval.
   Also hold earlier abbreviated-query DIVER reviews fixed, replacing only
   matching keys with the new wording. This second arm isolates matching.

For each arm promote a matched approved passage after both GroupRank-7B passes
and fusion only if its raw DIVER rank is at most ten. E5 margin 0.06. Compare
with identical fused rankings without history at 50% recurrence. Use the
existing 100 seeded histories, task-macro nDCG@10 and 10,000 paired question
bootstrap replicates within tasks. Report nominal intervals separately, plus
Bonferroni intervals for the three contrasts. No rule tuning. Report ungated
top-100 promotion, first-result selection, match coverage and error analyses
as diagnostics. Do not infer human paraphrase quality from word overlap.

Only public queries and public passages may be sent. No per-query positives,
evaluation feedback, or private annotations. Abstain on malformed or missing
reviews. Mark unavailable paraphrases and exclude them as memory sources.
All probes remain in the denominator. Cap the new API spend at $10.50 using
verified peak rates and conservative outstanding reservations.
