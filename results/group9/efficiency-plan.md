# Secondary efficiency test

Selected during inference from the 307 biology, economics and psychology queries.
No ranking quality on the nine new tasks had been computed at selection.
Development used all 307 queries together within their respective task histories.

Use the most permissive raw rank cutoff in 1, 3, 5, 10 with at least 20% of calls
skipped and a lower paired 95% endpoint above −1 nDCG@10 on development. This
selects **3** (24.305% skipped, +0.030 points, interval −0.880 to +0.964).

If the matched Flash selection ranks in the original top three, promote it in the
raw ranking and skip GroupRank. Otherwise run both passes, fuse, and promote the
matched Flash selection in the fused pool. Compare with always running both passes
and fusion without feedback. Evaluate the same two criteria on the nine new tasks
at 50% recurrence. Report call savings separately from total pipeline costs. This
is a secondary test with nominal intervals. The primary protocol remains unchanged.
