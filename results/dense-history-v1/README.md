# What changes when the historical retriever stays fixed?

I kept the published DIVER-Retriever-4B reasoning-query top 100 and [weighted fusion](../history20-v1/README.md) fixed. Only the historical input and retrieval method vary. Each previous request contributes twenty passages. The matcher is E5-small-v2 with margin 0.03, and the replay uses 100 histories per task and 50% recurrence across biology, economics and psychology. Full requests are verbatim repeats. Short requests use the first half of the whitespace-delimited words, capped at 24. The 77 paraphrases come from the [original synthetic workload](../../datasets/recurring-bright/README.md).

The primary descriptive comparison is the 230 previously reserved questions. Prior experiments have used these questions. The 307 and 77 rows are overlapping diagnostics, not independent replications. Each subset has its own histories. The original-query DIVER archive covers full questions only. An empty experimental condition cannot establish transfer to shortened requests.

Scores are task means of nDCG@10 on a 0?100 scale. The intervals use a paired bootstrap within tasks, conditional on the frozen rankings and histories. Hits count requests with at least one listed positive among twenty historical passages. Helped and hurt count questions by the sign of their mean contribution across histories. Identity uses perfect knowledge of issue recurrence for diagnosis.

## Previously reserved (230 questions)

Reasoning-query DIVER scored 40.50 without memory.

| Historical retriever | Request | Hits | Score | Difference [95% interval] | Helped | Hurt | Identity score |
|---|---|---:|---:|---:|---:|---:|---:|
| E5-small-v2 | short | 45 | 39.47 | -1.04 [-1.73, -0.38] | 14 | 52 | 39.48 |
| E5-small-v2 | full | 46 | 39.24 | -1.26 [-1.93, -0.64] | 15 | 58 | 39.25 |
| BGE-large-en-v1.5 | short | 81 | 38.25 | -2.26 [-3.03, -1.54] | 21 | 95 | 38.31 |
| BGE-large-en-v1.5 | full | 100 | 38.51 | -2.00 [-2.77, -1.26] | 33 | 91 | 38.55 |
| BM25 | short | 50 | 39.78 | -0.72 [-1.39, -0.11] | 20 | 48 | 39.81 |
| BM25 | full | 68 | 40.13 | -0.38 [-1.05, +0.27] | 25 | 43 | 40.11 |
| DIVER-Retriever-4B | full | 172 | 41.51 | +1.00 [+0.47, +1.55] | 61 | 29 | 41.51 |

## Development (77 questions)

Reasoning-query DIVER scored 43.84 without memory.

| Historical retriever | Request | Hits | Score | Difference [95% interval] | Helped | Hurt | Identity score |
|---|---|---:|---:|---:|---:|---:|---:|
| E5-small-v2 | short | 13 | 42.78 | -1.06 [-2.14, -0.14] | 7 | 24 | 42.86 |
| E5-small-v2 | full | 14 | 42.62 | -1.22 [-2.47, -0.01] | 8 | 22 | 42.62 |
| E5-small-v2 | reworded | 14 | 43.24 | -0.59 [-1.39, +0.17] | 7 | 20 | 42.61 |
| BGE-large-en-v1.5 | short | 29 | 41.77 | -2.07 [-3.29, -1.04] | 11 | 33 | 41.81 |
| BGE-large-en-v1.5 | full | 33 | 41.61 | -2.22 [-3.48, -1.11] | 11 | 36 | 41.70 |
| BGE-large-en-v1.5 | reworded | 34 | 43.29 | -0.55 [-1.39, +0.27] | 14 | 25 | 43.14 |
| BM25 | short | 17 | 42.77 | -1.06 [-2.02, -0.19] | 6 | 20 | 42.78 |
| BM25 | full | 23 | 43.46 | -0.38 [-1.57, +0.78] | 12 | 15 | 43.46 |
| DIVER-Retriever-4B | full | 63 | 44.72 | +0.88 [+0.04, +1.72] | 24 | 6 | 44.82 |

## Combined (307 questions)

Reasoning-query DIVER scored 41.34 without memory.

| Historical retriever | Request | Hits | Score | Difference [95% interval] | Helped | Hurt | Identity score |
|---|---|---:|---:|---:|---:|---:|---:|
| E5-small-v2 | short | 58 | 40.27 | -1.07 [-1.65, -0.52] | 21 | 76 | 40.29 |
| E5-small-v2 | full | 60 | 40.13 | -1.21 [-1.80, -0.63] | 23 | 81 | 40.16 |
| BGE-large-en-v1.5 | short | 110 | 39.12 | -2.22 [-2.87, -1.58] | 32 | 126 | 39.18 |
| BGE-large-en-v1.5 | full | 133 | 39.29 | -2.05 [-2.72, -1.41] | 43 | 125 | 39.34 |
| BM25 | short | 67 | 40.53 | -0.81 [-1.35, -0.31] | 27 | 70 | 40.55 |
| BM25 | full | 91 | 40.96 | -0.39 [-0.96, +0.18] | 37 | 60 | 40.97 |
| DIVER-Retriever-4B | full | 235 | 42.37 | +1.03 [+0.58, +1.49] | 86 | 35 | 42.38 |

## Replay

Run `python scripts/dense_history.py --check`. The accompanying [expansion replay](../diver-skip-v1/README.md) uses the same 230 issues. To regenerate the E5 and BGE pools locally, use `--build` with the original pinned model snapshots, BRIGHT parquet files, encoding manifest, ID maps and cached document matrices. The per-task JSON records encoder names, revisions, input instructions, vector file hashes and historical document positions. Query encodings use 512 tokens, attention-masked normalized sum pooling for E5 and normalized CLS pooling for BGE. Corpus ID order must match and excluded documents are removed before ranking. The full E5 top-20 sets also matched all 307 cached prior searches.
