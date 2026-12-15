# Updating the index from recurring requests

I tested whether historical feedback can make a passage retrievable even when it falls outside the later top 100. The primary exploratory comparison uses the [77 earlier formulations](../../datasets/recurring-bright/README.md), 100 frozen histories and 50% recurrence. Each task has equal weight. The same stored three-reviewer majority decision supplies at most one historical document to every method. This is a system comparison conditioned on earlier decisions, not independent human validation.

| Policy on 77 development issues | E5-small-v2 | BGE-large-en-v1.5 |
|---|---:|---:|
| Unmodified index | 7.26 | 17.71 |
| E5 history match and unrestricted insertion | 11.52 | 19.94 |
| Multiple keys, maximum cosine | 12.07 | 19.22 |
| ERM adaptation, one batch | 12.45 | 20.76 |
| Document plus mean historical request | 12.68 | 20.32 |

Scores are nDCG@10 multiplied by 100. For enrichment, E5 gained 5.42 [2.80, 8.42] and BGE gained 2.61 [0.81, 4.82] over the unmodified index. Their respective Recall@100 changes were +3.33 and +1.87 percentage points. Against the ERM adaptation the changes were +0.23 [−0.28, +0.87] and −0.44 [−1.22, +0.17]. Against direct insertion E5 gained 1.15 [0.32, 2.26] and BGE gained 0.38 [−0.02, 0.83]. Rotating the accepted documents across accepted issues within each history reduced the enrichment gains by 3.74 and 4.33 points, respectively. Intervals use paired question resampling within tasks conditional on the recorded feedback and histories. Multiple exploratory comparisons were made.

## Methods

* Mean enrichment adds the average unit vector of accepted earlier questions to the unit document vector and normalizes the result. Multi-key retrieval preserves the original document key and also searches every associated question key. Each document gets its best cosine score. These operations keep one result per document.
* For [Evolving Retrieval Memory](https://proceedings.mlr.press/v306/hu26ac.html), I adapted equations 5–8 to a single update batch with the same accepted document as the other methods. I split the recorded DeepSeek V4.1 Flash expansion once at the first sentence boundary or newline, retained positive cosine gains on the earlier request and weighted gains by a softmax over retained units. I added up to two highest-scoring units and normalized the updated key. There is no iterative expansion, task-level generation verifier or saturation loop. This is not an exact reproduction of the published system. The original paper's Table 1 reports nDCG@1.
* Direct insertion uses the frozen E5 margin of 0.03 and can introduce an accepted document outside the baseline pool. All methods respect query exclusions. The full-corpus replay retains scores for the top 120 and every document that could change. A history modifies at most 13 documents per domain, so the unchanged tail cannot enter the revised top 100. Gram matrices allow cosine updates without storing full document embeddings. All baseline top-20 sets agreed with the earlier independent full-question searches.

## Transfer on 230 previously reserved issues

Earlier requests are titles and prior decisions come from the frozen MiniLM reviewer. Body-only probes use full-question judgments as a proxy. Only E5 was tested here. The change in reviewer and request source limits direct attribution.

| Policy | Title plus body | Body only |
|---|---:|---:|
| Unmodified | 6.17 | 5.56 |
| Matched promotion inside top 100 | 6.21 | 5.43 |
| Unrestricted matched insertion | 6.45 | 5.62 |
| Mean enrichment | 6.35 | 5.57 |
| Multiple keys | 6.46 | 5.65 |

Mean enrichment gained +0.18 [−0.24, +0.79] and +0.01 [−0.52, +0.67], respectively. No automatic method demonstrated a reliable nDCG@10 gain on the larger replay. Both index updates gained 0.29 percentage points of Recall@100 on body-only probes, with an exploratory interval [0.006, 0.817].

## Feedback sensitivity

The following entries are gains over the original index with mean enrichment. The simulation supplies one known listed passage with the stated probability. Otherwise it supplies an unlisted candidate from the historical top three or, if all three are listed, another issue's unlisted resolved passage. Unlisted is a proxy for incorrect. Unlike the automatic reviewer, this simulation always writes a document.

| Simulated reliability | E5 | BGE |
|---|---:|---:|
| 100% | +24.24 | +17.12 |
| 90% | +21.63 | +15.13 |
| 75% | +18.31 | +12.50 |
| 50% | +12.36 | +7.78 |

With three independent feedback draws at 75%, requiring agreement on a document from at least two draws retained 92.42% of historical writes, of which 92.85% were listed. It added 2.40 E5 points and 2.02 BGE points over one draw. Perfectly correlated draws give exactly the single-draw result by construction. The simulation favors agreement because correct decisions always choose the same known document. This models repeated feedback on one formulation, not independently worded sessions.

## Reproduction

Run `python scripts/index_memory.py --check`, `python scripts/index_transfer.py --check` and `python scripts/index_repeats.py --check` with NumPy. The two optional input builders require the local model snapshots, earlier vectors, review caches and BRIGHT files. No API calls are needed for the frozen replay.
