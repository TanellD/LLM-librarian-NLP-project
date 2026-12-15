# Follow-up on the five archived experiments

Exploratory analysis after observing the original review-depth curves. No new paid requests. Fix all seven depths and use the same paired questions, frozen E5 matches and 50% recurrence as the first study. The primary follow-up contrast is five versus one review for in-pool promotion.

1. Average exactly over all subsets of the nine shuffled assessments, holding the original DIVER order first. Also average over shuffled assessments alone to separate repeated voting from the advantage of seeing the retriever order. Ten distinct assessments require the original vote. Never resample repeated votes as separate evaluation questions. Use paired within-task question bootstrap intervals.
2. Compare plurality promotion, plurality with injection, and an anchored rule that retains the first selected passage only when it has a strict majority among non-abstentions. An initial abstention stays an abstention. Use earliest historical rank to break plurality ties. No evidence labels enter these policies.
3. Repeat the comparison with the archived synthetic reviewer generator restricted to the same 120 sources. Include a 33% target, an 80% target and the correlated 80% condition. Report separately from observed choices.
4. Reuse existing generated answers for every policy whose ordered contexts are all available. Compare on the 70 reference questions. Measure token F1 and context turnover. Give incomplete configurations no imputed answer scores.
5. On the 77 GroupRank-7B probes compare bypass when the Flash passage occurs in the raw top 1, 3, 10, 100 or anywhere. Restrict real multi-review bypass to the nine overlapping issues. Separate simulations and the small overlap. No full-pipeline claim.

Measurement clarification after inspecting the archive. The per-question token counts sum to prompt plus generated tokens. Report this combined share in place of the originally planned generated-token share.
