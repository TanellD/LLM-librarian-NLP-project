# Does Librarian learn from repeated encounters?

No automatic depth beat the unchanged DIVER baseline. Results cover all 1,384 questions across twelve BRIGHT tasks with the [same DIVER-Retriever-4B rankings and historical policy](../bright12-v1/README.md). This is a recurring workload using GPT-4 reasoning query pools. The full DIVER-v3 leaderboard pipeline was not run.

| Prior encounters | Overall nDCG@10 | Paired change vs DIVER [95% interval] | Recurring only | Rankings changed | Listed / accepted |
|---:|---:|---:|---:|---:|---:|
| DIVER alone | 32.58 | — | 32.53 | — | — |
| 1 | 32.12 | −0.46 [−0.65, −0.27] | 31.63 | 9.89% | 74 / 579 |
| 2 | 32.44 | −0.14 [−0.27, +0.01] | 32.26 | 4.45% | 51 / 263 |
| 3 | 32.33 | −0.25 [−0.40, −0.08] | 32.05 | 6.89% | 61 / 409 |
| 5 | 32.32 | −0.26 [−0.39, −0.13] | 32.02 | 6.19% | 56 / 349 |
| 10 | 32.42 | −0.16 [−0.26, −0.06] | 32.21 | 4.01% | 51 / 251 |

![Paired change from DIVER under automatic and simulated label-guided voting](../figures/encounters.svg)

## Interpretation

Ten encounters improved overall nDCG@10 by 0.30 [0.14, 0.46] over one encounter. On recurring probes alone the change against DIVER remained −0.31 [−0.52, −0.11]. At ten encounters, using the last vote alone gave 32.15. Repeating the original decision identically always gives 32.12. Randomly retaining just enough first-encounter interventions to match the ten-encounter rate in each task gave an expected 32.41. The advantage over this control was +0.006 [−0.083, +0.092]. Abstaining more often accounts for most of the measured improvement. These are exploratory comparisons with no multiplicity adjustment.

Ten encounters surfaced at least one listed passage for 235 issues versus 131 initially. MiniLM selected a listed passage at least once for 142 issues. Only 51 retained a listed passage by majority. Of the 251 final selections, 236 matched the first selection. The share of selections listed by BRIGHT rose from 12.8% to 20.3%, while the absolute number of listed selections fell. Unlisted evidence can still be useful to readers.

## Design

The [protocol](../../docs/repeated-encounters.md) fixes the initial abbreviated request as the matching key. The first vote exactly reproduces the prior experiment. Each subsequent request omits one quarter of the earlier words, rounded down with a minimum of one when possible. Run BM25 and MiniLM independently for each distinct wording. The 13,840 issue encounters contained 13,797 distinct within-issue wordings. Collapsing duplicate wordings gave the same ten-encounter score. The variants are correlated synthetic observations, not independent user feedback. The experiment assumes the variants are already grouped by issue. Matching the later probe still uses the original E5 margin.

Every vote selects at most one document. The same document must win strictly more than half the votes, counting abstentions in the denominator. Two votes require unanimity while three require two, so the curve need not be monotone. The 100 histories, 68,900 recurring and 69,500 unfamiliar observations, equal task weights, 50% recurrence weighting and top-100 promotion constraint remain fixed. Intervals use 10,000 paired question resamples within tasks conditional on these variants and judgments.

## Simulations with privileged labels

| Encounters | First positive per variant, majority | Independent errors, 5% false acceptance | Independent errors, 20% false acceptance |
|---:|---:|---:|---:|
| 1 | 33.06 | 32.84 | 32.49 |
| 2 | 32.95 | 32.87 | 32.76 |
| 3 | 33.05 | 32.99 | 32.77 |
| 5 | 33.01 | 33.02 | 32.88 |
| 10 | 32.97 | 33.03 | 32.97 |

The first column uses the first listed passage from each variant's three results. The other columns hold the first three candidates fixed, assume 20% false rejection and independent errors across candidates and encounters, and use exact binomial majority probabilities. These policies use BRIGHT labels. They cannot establish an automatic improvement or isolate the effect of correlation because the candidate sets also differ.

## Reproduction

Run `python scripts/score_encounters.py --check` with NumPy. The [summary](summary.json) includes per-task changes and contrasts. Frozen files contain row numbers for additional candidate lists, MiniLM logits and nine indices per issue, with −1 denoting the original encounter. To regenerate missing files, use the same local caches and dependencies as the [original replay](../bright12-v1/README.md) and run `python scripts/encounter_inputs.py`. The generator skips existing tasks. No paid inference was used.
