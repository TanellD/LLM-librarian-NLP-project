# DIVER versus DIVER with Librarian

**No reliable automatic win on these comparisons.** The [BRIGHT leaderboard](https://brightbenchmark.github.io/) reports 46.8 for the [DIVER-v3-GroupRank pipeline](https://github.com/AQ-MedAI/Diver) averaged across twelve datasets. The results below use frozen local components on biology, economics and psychology. They cannot establish a leaderboard position.

| Matched workload | DIVER alone | With Librarian | Change in nDCG@10 [95% interval] |
|---|---:|---:|---:|
| 307 original questions, Diver-Retriever-4B-1020 | 41.29 | 41.23 | −0.06 [−0.17, 0.00] |
| 77 original questions, same encoder + Diver-GroupRank-7B | 46.67 | 46.67 | 0.00 [0.00, 0.00] |
| 77 recurring issues, encoder | 46.50 | 46.97 | +0.47 [−1.08, +2.39] |
| 77 recurring issues, encoder + GroupRank-7B | 46.70 | 46.62 | −0.07 [−1.01, +0.91] |

The first two rows use a new corpus-only adaptation of Librarian. The last two use the original automated history method. The GroupRank original-question subset is an additional diagnostic on the available rankings. The same 77 questions have slightly different weights under 50% recurrence. Each row compares the exact same candidate pool, queries and weights. Confidence intervals are paired within-domain question bootstraps conditional on the frozen inputs. No label-guided feedback enters any ranking.

## Original questions

I used the [fixed card rule](../../docs/diver-head-to-head.md) to turn passage keywords into synthetic questions with no access to evaluation queries or judgments during card construction. I embedded these cards with E5-small-v2 and applied the existing 0.03 similarity margin inside each DIVER top 100. On the 307 questions only two top-ten lists changed, with one loss and one unchanged score. Applying the same gate to plain E5 passage embeddings changed no top-ten lists. Weighted reciprocal rank fusion (DIVER weight 1, card weight 0.25, constant 60) changed all 307 and scored 38.53, a loss of 2.76 points [−4.38, −1.18]. The fixed margin rarely intervenes, and the fusion variant degrades the average. Both conclusions are specific to this implementation.

## Recurring questions

The [original replay](../diver-v1/README.md) uses a majority Direct judgment from three reviewers on earlier abbreviated questions, 100 histories and 50% recurrence. Nine issues improved and nine deteriorated on the encoder. After GroupRank seven improved and nine deteriorated.

## Reproduce

Run `python scripts/diver_paired.py --check` after installing the standard requirements. Each domain file stores card and passage similarity scores by DIVER rank, zero-based relevant positions and total positive counts. The script checks the original ranks against the frozen DIVER hit records and verifies the recurring figures against the previous study. Optional `python scripts/diver_cards.py` regenerates similarities using the excluded local corpus, DIVER top-100 files, E5 vectors and local E5 checkpoint. No new paid inference was used.
