# Completing the Flash review experiment

The pilot covered 120 historical requests, ten per task. Freeze its prompt, model, candidate order and gate before reviewing the remaining 1,264 requests. Review only abbreviated public queries with their twenty historical DIVER passages. Never include the current full question or labels. Reuse all pilot decisions. Do not silently impute missing responses.

The primary comparison measures the change against the published DIVER-Retriever-4B reasoning-query rankings on all 1,384 questions. Replay 100 fixed histories at 50% recurrence using E5-small-v2 margin 0.03. Move the selected passage to first only when it is already in the current top hundred. Report equal-task mean nDCG@10 multiplied by 100 and a 95% paired interval from 10,000 within-task question resamples.

Compare with MiniLM on the same candidate lists and repeat the intervention on top of current original-query and reasoning-query fusion. Separately report only the 1,264 nonpilot issues as both histories and probes, regenerating histories after removing the pilot. This check changes history sizes. These data have already been used to develop the methods, so it is an exploratory comparison. No result here is a standard BRIGHT leaderboard submission.

Use `python scripts/flash_diver_full.py` to check the local input files and pilot hashes without API calls. Paid execution requires explicit authorization. Only the 1,264 missing reviews are eligible, with at most twelve concurrent requests. The local ledger charges completed requests at the verified peak tariff and reserves UTF-8 payload bytes plus 1,024 input tokens and 64 output tokens for each outstanding request. Unresolved attempts block replay. Existing completed results are read from disk on resume.
