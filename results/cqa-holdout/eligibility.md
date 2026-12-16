# Short candidate lists, 17 December 2026

After freezing [the protocol](protocol.md) and before inspecting any held-out evaluation scores, I counted eligible document IDs in the pinned corpora. The initial base inference had started on English. Keeping all 584 questions and excluding future IDs takes precedence over filling a list. All retrieval depths are upper bounds. Every policy uses the same available documents at each step.

| Forum | Earlier post ID and eligible count when below 100 | Current probe ID and eligible count when below 100 |
|---|---|---|
| English | 166 (33), 192 (40), 331 (65) | None |
| Gaming | 45 (11) | 176 (43) |
| Physics | None | None |
| Stats | 138 (42), 375 (99) | None |

The Gaming reviewer therefore scores 11 pairs for post 45. All other historical reviews use 20 pairs. The current reranker always has ten candidates when it runs. Filter any masked indices returned by fixed-depth sorting before encoding, reviewing or counting tokens. Do not pad with other posts, duplicate candidates, remove questions or change the hypotheses, cutoffs, weighting or resampling plan.
