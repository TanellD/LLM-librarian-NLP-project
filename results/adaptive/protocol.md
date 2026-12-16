# Adaptive promotion plan

Freeze before fitting. The prior fixed-rule results on all tasks are already
known. This is an exploratory cross-domain experiment on archived rankings.
No calls to an external model are required to fit or evaluate the policies.

Train on all 307 biology, economics and psychology issues, using the shortened
history and Flash feedback. Evaluate on the 1,077 issues in the other nine
tasks at 50% simulated recurrence, with the same 100 histories, task weights,
fusion and E5 margin 0.06 as in the nine-task study.

The primary contrast is adaptive promotion minus selective promotion (raw
rank at most ten) in task-macro nDCG@10. Only matched Flash choices in the
raw top 100 that would change first place are actionable. Estimate the gain
from moving the historical passage to first using ridge regression on the
observed change in training nDCG@10. Promote if the prediction exceeds zero.
Use task-balanced history weights, standardized features and a fixed 0.1
penalty on the weighted mean squared error objective (unpenalized intercept).
Features are match similarity and margin, log historical, raw and fused
ranks, mean and absolute disagreement of the two GroupRank scores, score
gap to the fused leader, and the raw top-ten indicator. No gold labels or
issue IDs enter the features. Separately predict listed relevance with
regularized logistic regression on the same features and compare Brier loss
to the training prevalence. Unlisted passages can still be relevant.

Compare paired differences by resampling questions within each task 10,000
times with seed 20261213, holding histories fixed. Only a positive lower
95% endpoint against the fixed policy warrants paid follow-up. Also report
harmful interventions, same-restriction controls, task families (Stack Exchange,
coding, math), rank bands, recurrence sensitivity, and transfer of the frozen
model to paraphrase keys and new BM25 reviews. Secondary intervals are nominal.
Prefix reconstruction is specific to the shortened workload. No policy tuning
on the nine evaluation tasks.
