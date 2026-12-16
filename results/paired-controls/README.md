# Two exploratory comparisons on archived rankings

These checks follow the results on pages 12 and 14 of the [primary paper](../../submission/main.pdf). Both were specified after inspecting the data. The [proposed extensions](../../experiments/README.md#possible-extensions) describe independent follow-up tests.

All changes are **nDCG@10 points** at 50% simulated recurrence. Each task or forum has equal weight. Intervals use 10,000 paired question bootstrap samples within tasks, seed 20261213, with histories and model outputs fixed. The 95% intervals are nominal, without adjustment for multiple comparisons.

## Reranking on BRIGHT

The earlier comparison changed both reranking and the rule for moving a remembered passage to first place. Three policies separate the two changes. Eligibility always refers to the passage's rank in the current raw retrieval.

- **A** always runs GroupRank and fusion. Only a remembered passage in the raw top ten may move to first place.
- **B** skips both GroupRank passes when the remembered passage is in the raw top ten and moves it to first in the raw list. On every other request it returns the same fused list as A.
- **C** skips on exactly the same requests as B. When reranking runs, it also permits promotion from raw ranks 11–100. This is the top-ten bypass policy in Table 8.

| Paired change | Nine evaluation tasks, 1,077 issues | All twelve tasks, 1,384 issues |
|---|---:|---:|
| B − A, skip reranking with top-ten promotion fixed | −0.481 [−0.771, −0.198] | −0.693 [−0.972, −0.422] |
| C − B, allow promotion from ranks 11–100 after reranking | −0.147 [−0.251, −0.052] | −0.137 [−0.223, −0.056] |
| C − A, both changes | −0.628 [−0.932, −0.323] | −0.830 [−1.118, −0.541] |

The nine-task replay attributes most of the loss to bypass itself. Table 8 compares C with memory-free fusion, so its baseline differs from A. The twelve-task column includes development issues. Each interval comes from the paired difference for that row. All model calls ran in the original study.

## Review and matching on CQADupStack

The additional condition stores the first historical BM25 result without applying a match margin. All four policies use the same 914 questions across eight forums, require two available keys and allow promotion only from the current raw top ten. The first two rows give changes from BM25–E5 fusion without memory. The last row compares the two selection policies directly.

| Paired change | Margin of 0.06 | No margin |
|---|---:|---:|
| First BM25 result − fusion | +0.129 [−0.085, +0.364] | +0.405 [+0.024, +0.821] |
| MiniLM − fusion | +0.252 [+0.074, +0.461] | +0.656 [+0.332, +1.031] |
| MiniLM − first BM25 result | +0.122 [+0.020, +0.250] | +0.250 [+0.043, +0.477] |

MiniLM had a higher mean under both matching rules. Its additional advantage without the margin was +0.128 [−0.034, +0.285]. That interval includes zero, so the evidence does not establish that dropping the margin changes the benefit of review. Differences use unrounded scores.

## Offline verification

From the repository root with Python 3.11 and NumPy 1.26.4, run

```sh
python scripts/paired_controls.py --check
```

The [script](../../scripts/paired_controls.py) checks the shared conditions against [BRIGHT](../group9/practical-effects.json) and [CQADupStack](../cqa/summary.json), then compares all 15 rows with the [archived CSV](paired_controls.csv). Each row subtracts the right policy from the left. Running without `--check` regenerates the CSV.
