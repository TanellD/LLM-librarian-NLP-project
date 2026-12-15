# When should Librarian promote a Flash selection?

**Use an E5-small-v2 cosine margin of 0.06 as the next rule to validate.** It improved both current DIVER rankings using the existing reviews. Predicting gain directly did not establish a further advantage. The [protocol](protocol.md) names the positive-gain predictor as primary and the larger margin as secondary.

| Policy | Reasoning query | Two rankings fused | Reasoning query, pilot excluded | Fusion, pilot excluded |
|---|---:|---:|---:|---:|
| No memory | 32.58 | 33.39 | 32.35 | 33.13 |
| Flash with 0.03 margin | 32.99 | 33.64 | 32.80 | 33.43 |
| Positive predicted gain | 33.07 | 33.80 | 32.85 | 33.52 |
| Rate-matched random moves | 33.03 | 33.70 | 32.80 | 33.45 |
| Rate-matched predicted relevance | 33.11 | 33.76 | 32.87 | 33.53 |
| Flash with 0.06 margin | 33.14 | 33.80 | 32.95 | 33.57 |
| Only promote from ranks 11–100 | 32.64 | 33.34 | 32.47 | 33.10 |
| Preserve first place | 32.86 | 33.60 | 32.67 | 33.36 |
| Choose first, second or abstain | 33.15 | 33.84 | 32.97 | 33.57 |

![Paired gains over corresponding rankings](../figures/promotion.svg)

## Interpretation

On the original reasoning-query ranking, the primary rule gained 0.085 points over the original Flash rule [−0.073, 0.232]. It also did not separate clearly from rate-matched random (+0.044 [−0.078, 0.157]) or relevance-based decisions (−0.031 [−0.129, 0.066]). Training on other tasks avoided using the target judgments to compute predictions. The two TheoremQA tasks were withheld together.

The margin is the difference between the best and second-best E5 history similarities. Doubling it reduced unfamiliar ranking changes from 1.244% to 0.132%. On the reasoning-query ranking, unfamiliar mean nDCG@10 still fell by 0.013, while recurring questions gained 1.144. Against the 0.03 rule the net improvement was +0.154 [0.062, 0.242] for the reasoning query and +0.167 [0.080, 0.251] with fusion.

With fusion, the strict rule gained 0.415 [0.147, 0.694] against no memory. After excluding pilot issues it gained 0.443 [0.163, 0.751]. The learned position rule had a 0.036 advantage over the strict rule [−0.068, 0.142] on the full set. The strict rule improved eight tasks and reduced four. The largest changes were +2.94 for Sustainable Living and −1.02 for Earth Science. The 95% interval from resampling tasks instead of questions was [−0.095, 1.027]. The result is conditional on the tested workload.

## Replay

Run `python scripts/promotion_value.py --check` for [complete results](summary.json) and `python scripts/plot_promotion.py --paper` for the figure. The scorer checks the original policy against the [full Flash replay](../flash-diver-full/README.md). Current rankings use DIVER-Retriever-4B with reasoning queries or fusion with current original-query results. All policies use identical Flash choices on the historical top twenty. The replay includes 100 histories at 50% recurrence, with task-macro nDCG@10 on a 0–100 scale. Both pilot probes and historical pilot requests are removed for the 1,264-question repeat.

Ridge regression uses the ten features in the script, standardized on the other tasks. The training targets are nDCG changes after placing the passage first or second, plus a binary relevance target for the comparison. A zero prediction defaults to no move. Batch controls use the positive-gain rule's count in each history and either select that many top predicted relevance scores or average random choices analytically. All judgments are used only for training on other tasks and for evaluation. Intervals resample paired questions 10,000 times within tasks conditional on the fitted predictions. Adjusted intervals use Bonferroni for seven alternatives per split and ranking, separately against each reference. No adjustment covers all prior experiments.
