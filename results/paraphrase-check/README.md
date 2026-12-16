# Does selective promotion transfer to paraphrases?

**Changing the wording used for matching preserved a gain with cached feedback.**
Fresh searches did not establish a reliable gain after accounting for three
comparisons. The [protocol](protocol.md) uses existing BRIGHT issues, so this
study does not establish transfer to new issues or to real user traffic.

| Earlier request and feedback | Issues | Fused baseline | Selective Librarian | Gain | Family-adjusted interval |
|---|---:|---:|---:|---:|---:|
| [Existing paraphrases and fresh DIVER-based review](existing-scores.json) | 77 | 50.56 | 50.80 | +0.241 | [−0.388, +0.902] |
| [New matching keys and cached DIVER reviews](key_only-scores.json) | 1,384 | 34.89 | 35.35 | +0.464 | [+0.134, +0.814] |
| [New paraphrases and fresh BM25-based review](lexical-scores.json) | 1,384 | 34.89 | 35.10 | +0.214 | [−0.049, +0.494] |

Scores are task-macro nDCG@10 on a 0–100 scale, reweighted to 50% recurrence.
The baseline fuses original DIVER-Retriever-4B-1020 with DIVER-GroupRank-7B
as in the [nine-task study](../group9/README.md). Each method uses all reranking
calls. After fusion, a historical Flash choice moves to first only if it ranks
in the original raw top ten and the E5-small-v2 match margin is at least 0.06.
The intervals use a Bonferroni adjustment for three contrasts, with 30,000
paired within-task question bootstrap samples and fixed histories. Nominal
95% intervals in the linked JSON use 10,000 samples. This adjustment does
not cover earlier policy selection.

## Wording and feedback

The existing 77 development questions have independent historical DIVER
rankings and 77 completed Flash reviews. The matcher recognized 28.69% of
recurring requests. The new synthetic wording recognized 75.80% on the
larger set. The samples and histories differ, so this is descriptive.

For the new set, DeepSeek V4.1 Flash rewrote each public query without
answers, relevance labels or passages. No rewrite was a token-for-token copy
or literal prefix. Median word-token length fell from 89.5 to 43. A numeric
string disappeared in 407 cases, including all LeetCode examples. Examples,
formatting and constraints may all contain numbers. These diagnostics do
not establish semantic equivalence.

The key-only arm retained the selected passage from each *shortened* query.
It measures robustness to a changed memory key. The nominal gain was +0.549
[+0.161, +0.977] after excluding the 407 flagged questions from matching
and scoring (11 tasks), and +0.460 [+0.154, +0.772] when retaining only
pairs with token-set Jaccard similarity below 0.4. Both checks are exploratory.

The BM25 arm searched each task's corpus with the rewrite, observing query
exclusions. Flash selected a passage for 594 requests and abstained on 790.
After a credit interruption, all 173 unsent and 12 unresolved reviews completed.
The original 1,199 choices were verified unchanged. The complete analysis
supersedes the provisional estimate of +0.231 with missing reviews treated
as abstentions. The nominal interval for the completed gain of +0.214 was
[+0.002, +0.439]. The adjusted interval includes zero. Eight tasks improved,
three declined and one tied. The gain over unrestricted promotion was only
0.008 points (nominal interval [−0.152, +0.147]).

Excluding pairs with missing numbers gave +0.279 [−0.037, +0.628].
Restricting to low-overlap pairs gave +0.190 [−0.063, +0.462].
These exploratory checks use the same filters as the key-only arm.

## Replay and accounting

Run `python scripts/para_score.py --check` from the repository root using
the pinned NumPy version. This reads the archived choices, similarities,
rankings and relevance labels without API access. The local input builder
is `scripts/para_inputs.py`. The request prompts, model and reservation logic
are in `scripts/para_requests.py`. Its send mode incurs charges and depends
on a local request ledger. Do not use it to reproduce the saved scores.

[Usage](usage.json) totals $7.37 at verified peak rates including conservative
reservations for the 12 original unresolved attempts. The 185 successful
completion calls added $0.28. These are estimates, not invoices.
