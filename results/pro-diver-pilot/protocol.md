# Paired DeepSeek V4 Pro 0813 pilot

Use the [Flash pilot](../flash-diver-pilot/README.md) sample of ten earlier requests per task. Verify the original packet hashes. Change only the model to deepseek-v4-pro-0813 on Router.cheap. Keep temperature zero, thinking disabled and one integer choice from 0 to 20. Each candidate list is fixed before review.

The primary comparison is the listed share among accepted passages, with acceptance counts alongside. Estimate paired uncertainty by resampling the same ten issues with replacement within each task for both models. Compare nDCG@10 in the 120-question replay with five issues stored per task and project to the original histories using the same source contributions as the Flash pilot. Report the paired difference against Flash. Do not count the 100 simulated histories as independent samples.

Secondary cost comparisons use Flash first and call Pro only if Flash abstains, only if Flash selects a passage below DIVER's top three, or on every accepted choice to require exact agreement. Charge the added Pro call even when it returns zero. Compare the two single reviewers and these fixed alternatives at the observed token counts. The full Flash benchmark has already been inspected. The pilot is exploratory and no full Pro run is authorized.
