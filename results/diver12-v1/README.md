# Independent historical DIVER retrieval across twelve BRIGHT tasks

The [feedback precision study](precision.md) estimates the break-even point for simulated review and compares it with observed selections.

The primary comparison in the [analysis plan](protocol.md) was shortened requests with E5-small-v2 matching. With 50% recurrence it reduced task-macro nDCG@10 by 0.27 points. A secondary full-repeat comparison improved the baseline by 0.30 points, but exact matching performed better. The data do not establish state of the art.

![Paired gains by task](../figures/paired12.svg)

## Fixed controls

All arms use the same 100 histories and [published DIVER-Retriever-4B reasoning-query lists](https://huggingface.co/datasets/SituatedEmbedding/BRIGHT-DIVER-4B-Top100-QRRanker). Reranking by QRRanker is excluded. Only the historical queries are varied. The independent [AQ-MedAI/Diver-Retriever-4B-1020](https://huggingface.co/AQ-MedAI/Diver-Retriever-4B-1020) encoder searches each full domain with the original, shortened or available reworded question. After exclusions, the first 20 results contribute weighted reciprocal ranks to documents already in the later top 100. Matching requires an E5 cosine margin of 0.03. Historical rankings use no relevance judgments.

| Input and sample | Baseline | Librarian | Difference, paired 95% interval |
|---|---:|---:|---:|
| Shortened, 12 tasks, 1,384 questions | 32.58 | 32.31 | −0.27 [−0.52, −0.02] |
| Full, 12 tasks | 32.58 | 32.88 | +0.30 [+0.07, +0.53] |
| Shortened, original three tasks, 307 | 41.34 | 41.40 | +0.06 [−0.52, +0.61] |
| Full, original three tasks | 41.34 | 42.36 | +1.02 [+0.57, +1.48] |
| Shortened, remaining nine tasks, 1,077 | 29.66 | 29.28 | −0.38 [−0.65, −0.11] |
| Full, remaining nine tasks | 29.66 | 29.71 | +0.06 [−0.21, +0.32] |
| Reworded development set, 77 | 43.84 | 44.46 | +0.63 [−0.34, +1.50] |

The historical top 20 contained a listed positive on 922 full questions versus 654 shortened ones. The within-question difference between full and abbreviated histories was +0.57 [0.31, 0.83]. On recurring traffic alone the baseline scored 32.53 versus 33.31 with full history and 32.09 with shortened history. LeetCode was the largest loss on full repeats (−3.24). The chart shows all tasks including negative results. Intervals resample questions within tasks conditional on fixed histories and model outputs. They do not cover new tasks, independent reruns or repeated comparisons.

Literal matching scored 32.97 on full repeats, ahead of E5 by 0.093 [0.054, 0.135]. Reapplying the shortening rule scored 32.25 on shortened history. Combining original and reasoning-query rankings on every request scored 33.39 without any memory. Original-query DIVER alone scored 32.11. These are distinct controls with different computation requirements. No savings in end-to-end cost were measured.

The first three tasks were re-encoded using chunked document batches. Of 6,140 original top-20 positions, 6,124 documents remained in their question's top 20. The earlier 42.37 and current 42.36 are separate replays of the same questions.

## Exploratory GroupRank control

On the 77 reworded questions, [the existing DIVER-GroupRank-7B run](../diver-v1/) reranked original-query candidates. Adding historical DIVER results after reranking moved 46.695 to 47.988 (+1.293, unadjusted 95% interval [0.002, 2.669]). The 200,000-draw sensitivity interval was [0.041, 2.644]. Combining GroupRank with the original pre-reranker order already available on that request scored 50.56. This is a development-set analysis of a smaller reranker, separate from DIVER-v3-GroupRank. It cannot establish a leaderboard result.

## Reproducibility

Run `python scripts/paired12.py --check` to replay from the tracked top-20 lists and per-task metadata. Run `python scripts/plot_paired12.py` to regenerate the SVG with Matplotlib. The optional GPU worker accepts `--paired earlier.json` where the input is only the earlier_requests mapping from [workload.json](../../datasets/recurring-bright/workload.json). It shares document vectors across query formats and the two identical math corpora. Import using `python scripts/paired12.py --source PATH` with the three output folders under PATH. The importer checks raw file hashes, question order, historical text digests, finite descending scores, unique IDs and exclusions. Archive metadata repeats elapsed time and document tokens across formats. Count them once per task.

The run processed 254,204,048 document tokens. The sum of task execution times was 21,390 seconds, excluding initial model loading and idle time. This is offline index construction and scoring time, not serving latency.
