# Matched historical requests on the 77 and 230 question sets

The [passage aggregation experiment](support.md) tests rank weighting, agreement, repeated requests and reranking current DIVER results.

**Main finding.** DIVER's historical rankings helped both smaller retrievers. Attaching the first result to a historical question raised E5 by 2.52 [1.23, 3.91] and BGE by 1.69 [0.63, 2.88] on the 230 questions. Recall@100 rose by 1.73 and 0.80 percentage points. DIVER's first result was listed for 44 of 230 questions, compared with five for BM25. MiniLM accepted 88 BM25 candidates, four listed. Batched Flash accepted 30, none listed. Unlisted passages may still be relevant. Since systems vary in selection rate and candidate source, these comparisons do not isolate reviewer accuracy.

I used the same shortening rule and historical policies for both sets. Each earlier request contains the first half of the words rounded up, capped at 24. The probe is the complete original. Each of the three domains contributes equally to nDCG@10 (0 to 100), with 100 histories per split and 50% recurrence. The datasets have been analysed before. These are exploratory comparisons.

The [previous 77-question study](../index-memory-v1/README.md) used reworded histories, generated expansions and a three-reviewer panel. Those inputs do not exist for the other 230 questions. This comparison uses the shared [12-task historical records](../bright12-v1/README.md) instead, so it does not replicate that panel. All historical predictions are frozen. No inference service is required for replay.

| Historical source or control | E5, 77 | BGE, 77 | E5, 230 | BGE, 230 |
|---|---:|---:|---:|---:|
| No memory | 7.26 | 17.71 | 6.17 | 15.02 |
| BM25 first result | 7.11 | 15.86 | 4.87 | 13.63 |
| MiniLM on BM25 | 8.12 | 17.92 | 5.95 | 14.96 |
| Flash on BM25 | 7.67 | 17.51 | 5.96 | 14.76 |
| DIVER first result | 12.55 | 19.66 | 8.69 | 16.71 |
| DIVER multiple keys | 12.56 | 19.57 | 8.89 | 16.76 |
| DIVER weighted by agreement | 12.63 | 19.09 | 8.64 | 16.66 |
| E5 match, insert first DIVER result | 12.80 | 19.80 | 9.20 | 16.74 |
| Prefix lookup, insert first DIVER result | 12.86 | 19.88 | 9.21 | 16.76 |
| E5 match, return DIVER list | 18.84 | 23.98 | 15.57 | 19.85 |
| Prefix lookup, return DIVER list | 19.23 | 24.30 | 15.55 | 19.98 |
| DIVER on current full question | 46.61 | 46.61 | 39.56 | 39.56 |
| DIVER with label-assisted checks | 15.81 | 23.26 | 13.18 | 21.01 |

## How to read this comparison

* No memory uses the unmodified E5-small-v2 or BGE-large-en-v1.5 index. Each selected passage receives the average historical request vector added to its document embedding and is normalized again, unless the row specifies another operation. All changed documents compete in retrieval, including those outside the original top 100.
* MiniLM and DeepSeek V4.1 Flash choose from the same three BM25 passages as the previous 12-task review. The [historical DIVER run](../diver12-v1/README.md) uses the abbreviated text alone. Its first result is a model prediction. Only the final row uses official labels, selecting the first listed DIVER result among three.
* Multiple keys uses the maximum of the original document cosine and the assigned historical request cosines. The weighted rule multiplies each request vector by (1 + number of other retrievers that retrieved the document in their top 20) / 4. The three sources are BM25, E5 and BGE on the same historical request. These extra lookups are not free.
* E5 matching requires a 0.03 margin. Prefix lookup uses the known shortening function and a unique historical match. Insertion places the historical first document at rank one. Returning a list uses the cached DIVER ranking directly. Both retain the current base ranking on a miss. The full-query DIVER control uses its own current ranking for every question. It is not a historical input.
* Intervals in [summary.json](summary.json) use paired question bootstraps within tasks, conditional on the stored decisions. Comparisons are unadjusted. Recall@100 applies only to methods with a full retrieval ranking. Dollar savings were not evaluated.

## Equal access to ten passages

Each stored query key points to the same ten historical DIVER results available to the cache. A document receives the maximum of its original cosine and all associated query cosines. Ties between historical documents favor earlier ranks. A score can only increase, so exact top-ten replay requires just the current top ten and all active links. This is a separate experiment from assigning one accepted passage per request.

| Policy | E5, 77 | BGE, 77 | E5, 230 | BGE, 230 |
|---|---:|---:|---:|---:|
| Nearest historical list without abstention | 16.07 | 16.07 | 12.78 | 12.90 |
| E5 match with margin, otherwise current retrieval | 18.84 | 23.98 | 15.57 | 19.85 |
| Prefix match, otherwise current retrieval | 19.23 | 24.30 | 15.55 | 19.98 |
| Ten historical links per key | 19.01 | 23.99 | 15.05 | 19.99 |

The ten-link E5 index lost 0.53 points against the E5 margin control on 230 questions [−0.99, −0.12]. Both had the same gain on recurring questions (+18.76), while the index lost 1.01 points on unfamiliar questions. For BGE the change against the margin control was +0.14 [−0.06, +0.34] and against prefix lookup +0.01 [−0.08, +0.10]. These gains over weak retrieval cannot be attributed to the index mechanism alone. The strong historical retriever and synthetic prefix overlap matter. No ranking improvements over DIVER are claimed.

## Reworded histories on the same 77 development questions

The earlier requests were written with access to the originals. I used the raw reworded DIVER-Retriever-4B rankings without expansion or review. Each method had the same ten historical passages per stored request. The 100 histories, 50% recurrence and equal domain weighting stayed fixed.

| nDCG@10 × 100 | E5-small-v2 | BGE-large-en-v1.5 |
|---|---:|---:|
| Original retrieval | 7.26 | 17.71 |
| BM25 history lookup | 14.31 | 22.46 |
| E5 semantic lookup, margin 0.03 | 19.41 | 24.83 |
| All historical keys | 19.49 | 23.79 |
| Merge only the closest historical list | 19.49 | 23.79 |
| DIVER on current question | 46.61 | 46.61 |

Against the original retrievers, gains were +12.23 [8.60, 15.99] and +6.08 [3.12, 8.97]. Against E5 lookup, differences were +0.08 [−1.66, 1.89] and −1.05 [−3.75, 1.43]. Intervals use 10,000 paired question bootstrap samples within domains, conditional on the histories. The same-encoder control in the JSON uses the stored index cosines, while E5 lookup uses the earlier replay's frozen similarity matrix.

All 77 pairs shared at least one lowercase alphanumeric token (ASCII). The median share of distinct earlier tokens appearing in the original was 36%. Only 11 pairs shared no token of length four or more. The JSON field `no_long_shared_repeat` gives the exploratory mean across those 11 questions on recurring probes only. No claim about zero lexical overlap follows.

### Why a single historical list suffices

The highest historical cosine gives ten distinct eligible passages a common minimum score. Every other historical cosine is lower. Thus only current document scores can displace those ten. Both replay scripts verify a unique maximum and ten eligible passages, then check exact ordered equality for all 76,800 comparisons (2 encoders × 100 histories × (307 shortened + 77 reworded)). This shortcut can fail with tied histories, exclusions, shorter lists or passage-specific weights. It still requires finding the closest history and retrieving current passages. Latency savings were not measured.

## Reproduction

Run `python scripts/paraphrase_keys.py --check` for [reworded results](paraphrases.json). The replay uses frozen counts of shared tokens, distinct earlier tokens and shared tokens of length at least four, in that order. Running without the flag rebuilds counts using local BRIGHT development questions.

Run `python scripts/ten_keys.py --check` to reproduce [the ten-link comparison](ten.json).

Run `python scripts/matched_index.py --check` for the frozen replay. The optional local builder `scripts/matched_index_inputs.py` requires the original cached model snapshots, vectors, BRIGHT files and independent retrieval lists. It verifies the document ID order, vector hashes and full-query top-20 sets. The replay includes all documents subject to update plus the baseline top 100 plus the maximum number of changes per history. Cross-document inner products are unnecessary because each updated vector contains only one document vector.
