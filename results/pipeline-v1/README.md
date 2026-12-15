# How far does the retrieval gain carry?

At 50% recurrence, Librarian improved the ranking and put a listed positive in the two-passage context more often. The extractive reader showed no clear gain. The smaller reranking experiment is inconclusive.

## Retrieval

| DIVER component | Questions | nDCG@10 before → after | Paired gain [95% interval] | Hit@2 before → after | Recall@2 before → after |
|---|---:|---:|---:|---:|---:|
| Reasoning query | 1,384 | 32.58 → 33.14 | +0.57 [0.27, 0.87] | 38.61 → 39.83 | 19.70 → 20.26 |
| Two rankings fused | 1,384 | 33.39 → 33.80 | +0.41 [0.15, 0.69] | 39.35 → 40.35 | 19.63 → 20.09 |
| Original query | 77 | 46.50 → 46.80 | +0.29 [−0.89, 1.63] | 51.82 → 54.35 | 27.68 → 28.62 |
| Original query + GroupRank-7B | 77 | 46.70 → 47.79 | +1.09 [−0.42, 2.76] | 52.03 → 53.33 | 25.56 → 25.94 |

The reasoning-query gain was +1.14 on recurring questions and −0.01 on unfamiliar ones. Hit@2 measures whether either passage is a listed positive. Recall@2 measures the fraction of all listed positives retrieved in those slots. All metrics use a 0–100 scale. Differences use unrounded values.

The [twelve-task replay](../diver12-v1/README.md) uses the reasoning-query DIVER-Retriever-4B ranking. Fusion adds 0.1 times the reciprocal rank from the current original-query top 20, with rank offset 60 on both lists. The [77-question development replay](../diver-v1/README.md) uses biology, economics and psychology, ordering the same original-query top 100 with and without DIVER-GroupRank-7B. These samples overlap. Compare within rows. Neither experiment reproduces the [full DIVER leaderboard system](https://github.com/AQ-MedAI/Diver).

In each of 100 histories, E5-small-v2 matches a full question to a shortened earlier request. At a cosine margin of at least 0.06, promote the archived DeepSeek V4.1 Flash choice from the earlier top 20 if present in the current top 100. Apply this after any reranking. Equal task weights and 10,000 paired within-task question bootstrap draws keep each question's histories together. The margin was explored [previously](../promotion-v1/README.md) on these data. Intervals are exploratory and do not account for policy selection.

## Reader on questions with reference answers

| Ranking | Questions | Hit@2 | Token F1 | Token F1 gain [95% interval] | LCS F1 |
|---|---:|---:|---:|---:|---:|
| Reasoning query | 749 | 42.59 → 44.65 | 7.731 → 7.729 | −0.002 [−0.113, 0.108] | 5.949 → 5.958 |
| Two rankings fused | 749 | 44.41 → 46.11 | 7.631 → 7.646 | +0.014 [−0.084, 0.112] | 5.882 → 5.890 |
| Original query | 77 | 51.82 → 54.35 | 8.441 → 8.492 | +0.051 [−0.200, 0.330] | 6.284 → 6.408 |
| Original query + GroupRank-7B | 77 | 52.03 → 53.33 | 7.946 → 7.982 | +0.036 [−0.321, 0.321] | 6.234 → 6.228 |

Only the first seven tasks have reference answers. On those same questions the reasoning-query Hit@2 gain was +2.06 [1.16, 2.99]. The extractive control selects one sentence by raw term-frequency cosine to the query across the first two passages. Candidates use the first 64 case-folded word tokens per sentence. Earlier candidates win ties. Scores measure multiset overlap and longest common subsequence F1 against the reference. Neither establishes factual correctness.

**Protocol deviation.** The [planned](protocol.md) local FLAN-T5-base run was stopped after five batches due to CPU runtime. The extractive control was added afterwards. No partial model answers enter the results. A matched generative reader study with independent correctness judgments remains open.

## Replay

Run `python scripts/pipeline.py --check` from the repository root using the committed [context scores](extractive.json). The [summary](summary.json) includes per-task effects. With the original hash-checked BRIGHT parquet files under runs/bright12 and PyArrow installed, regenerate scores with `python scripts/pipeline_extract.py` before replay. To complete the separate generative study, use `python scripts/pipeline_reader.py` with the local checkpoint, PyTorch, Transformers and PyArrow, then `python scripts/pipeline.py --generated`. The two readers have separate output files.
