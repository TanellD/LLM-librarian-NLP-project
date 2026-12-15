# Can earlier searches recover evidence DIVER missed?

**One deeper BM25 search found missing positives for more questions than five short searches.** At the same budget of 15 returned slots, it covered 91 questions versus 47. Both strategies could recover a positive for eight of the 239 questions with no listed positive in the current top 100. These are opportunities before matching and selection.

![Questions with missing evidence, including the contribution of Pony](../figures/discovery.svg)

## Evidence available in earlier results

| Historical source | Questions with an additional positive | Of those, questions with no current positive | Label-assisted change in Recall@100 |
|---|---:|---:|---:|
| BM25 top 3 once | 23 | 5 | +0.030 |
| Five BM25 top threes | 47 | 8 | +0.097 |
| BM25 top 15 once | 91 | 8 | +0.060 |
| Ten BM25 top threes | 59 | 10 | +0.113 |
| Earlier DIVER top 20 | 117 | 18 | +0.329 |
| Earlier DIVER plus five BM25 searches | 137 | 23 | +0.400 |
| Earlier DIVER plus one BM25 top 15 | 156 | 23 | +0.358 |
| Earlier DIVER plus ten BM25 searches | 146 | 25 | +0.417 |

Counts cover 1,384 questions. The current ranking is the published reasoning-query DIVER-Retriever-4B top 100. Earlier dense retrieval uses DIVER-Retriever-4B-1020 on the abbreviated request. The first BM25 request is the same abbreviation. Subsequent searches use archived deterministic word deletions. Repeated formulations count once. These are synthetic variations and may lose important constraints. Five searches yielded 10,372 distinct question-document pairs versus 20,760 for the single deeper search. The counts include 31 versus 67 questions from Pony alone. Excluding Pony yields 16 versus 24.

The recall column uses a separate paired workload with 50% recurrence, 100 histories, equal task weights and a 0.06 E5-small-v2 match margin. Given a match, the diagnostic chooses the first positive according to the historical source labels among allowed documents outside the current top 100, then replaces rank 100. It accounts for missed matches, incorrect source matches, target exclusions and displaced positives. These are privileged judgments. With five searches, six of the eight potentially recoverable complete misses had a correct match in at least one history, compared with four using a single deeper search. The difference in label-assisted Recall@100 between the two strategies was +0.036 points [−0.035, +0.151]. No clear recall advantage follows from this comparison.

Supplementing the earlier DIVER list with five BM25 searches yielded +0.071 points [0.005, 0.182] over dense history alone under historical labels. The direct comparison against supplementing it with one BM25 top 15 was inconclusive (+0.042 [−0.027, +0.155]). The intervals are paired within-task question bootstraps, exploratory and unadjusted for multiple comparisons.

## Can the automated reviewer select useful missing passages?

| Selection from outside the current pool | Requests changed | Δ Recall@100 | Δ nDCG@10 if placed first |
|---|---:|---:|---:|
| Highest positive MiniLM score, five searches | 9.11% | −0.019 | −0.598 |
| Positive MiniLM score on at least two requests, five searches | 5.23% | −0.023 | −0.326 |
| Archived DeepSeek V4.1 Flash selection from earlier DIVER | 1.95% | +0.085 | −0.036 |

Only insertions from outside the current top 100 count here. Forcing the maximum positive MiniLM choice into first place reduced nDCG@10 [−0.741, −0.465]. With Flash, the recall interval was [0.002, 0.209] and the front-placement interval was [−0.150, 0.102]. The [earlier overall Flash improvement](../experience-v1/README.md) came from promoting documents already present. Reranking the enlarged candidate pool would require a separate experiment.

## Different formulations with the same retriever

On the 77 development issues, the current original-query DIVER-Retriever-4B-1020 top 100 lacked a listed positive for six questions. An abbreviated earlier query supplied a missing positive for one already-covered question. Adding the reworded DIVER top 20 supplied no further missing positives. This smaller study uses a different current ranking.

## Reproduce

The [question-level case table](cases.csv) includes the 161 questions with missing positives in at least one of four lists. Document values are zero-based BRIGHT row indices within a task. The correct match weight averages both strata at 50% recurrence. An empty field means the list supplied no additional positive.

Run `python scripts/discovery.py --check` with the repository requirements. To regenerate query exclusions from the hash-checked BRIGHT files under runs/bright12, use `python scripts/discovery.py --prepare` with PyArrow. Render the chart with `python scripts/plot_discovery.py` with Matplotlib. The [results](summary.json) include a case list with source-specific missing document row numbers and the weight of correctly matched histories. The [protocol](protocol.md) distinguishes planned and follow-up comparisons.
