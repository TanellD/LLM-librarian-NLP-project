# DIVER-v3 reconstruction on six BRIGHT biology questions

**The frozen Librarian policy reduced the combined score by 0.51 nDCG@10 points in this timing pilot.** One question accounts for the loss. The [protocol](protocol.md) fixes the sample and identifies reconstruction choices. Six questions from a single task cannot establish transfer, superiority or a leaderboard position.

| Stage | Baseline | + Librarian | Change |
|---|---:|---:|---:|
| DIVER-QExpand, DIVER-Retriever-4B and BM25 | 66.46 | 66.46 | 0.00 |
| Qwen2.5-32B-Instruct with retrieval | 63.09 | 62.82 | −0.27 |
| DIVER-GroupRank-32B with retrieval | 64.11 | 63.60 | −0.51 |
| Assumed pointwise and groupwise fusion | 64.11 | 63.60 | −0.51 |

Each row compares nDCG@10 at 50% recurrence on the same six questions. The two final rows have equal mean scores but different rankings. For the combined ranking, the Flash-selected passage already ranked first on 28, 67, 95 and 100. On 46 it moved from second to first in some histories without changing relevance at ten. On 24 the correct earlier issue matched in all 47 recurring histories. Its selected passage at rank eight was absent from the relevance labels. Promotion displaced the only listed top-ten positive from second to third. Hit@2 fell from 83.33% to 75.00% across the six questions. An unlisted document need not be irrelevant.

## Coverage and limitations

All six queries completed both expansion rounds. All 600 pointwise responses yielded a score, though 291 reached the 128-token limit. All 180 group responses yielded 20 valid scores with no truncations. Corpus hashes and candidate exclusions were checked. The archived [scores and timings](run.json) include pinned versions. The [summary](summary.json) contains individual results.

The [authors' shell recipe](https://github.com/AQ-MedAI/Diver/blob/cfdf09ad863540f78a655880ef133c4cb28b3676/Reranker/reranker_script.sh) specifies group size 20 and six repeats. It omits the final v3 merge. The [pointwise/listwise merger](https://github.com/AQ-MedAI/Diver/blob/cfdf09ad863540f78a655880ef133c4cb28b3676/Reranker/rerank_merge_point_and_list.py) was adapted to groupwise scores. The English analyzer and inference implementation also differ. The experiment uses the released short passages without independently reconstructing upstream document processing. The 46.8 score in the [DIVER paper](https://arxiv.org/abs/2508.07995) covers twelve tasks. This reconstruction measures retrieval only.

## Runtime and replay

On one Runpod H200, pointwise generation took 34.53 seconds and groupwise generation 260.84 seconds. At the observed $5.29/hour, linear extrapolation to 1,384 questions gives 18.93 hours ($100.12 GPU) for reranking alone. Throughput may change substantially with batching, task and passage length. Expansion, indexing, setup, storage and retries are additional.

For an estimate of the **paired difference only**, 648 questions have no matched stored selection in any of the frozen histories and contribute exactly zero. The remaining 736 could be reranked for an extrapolated 10.06 hours ($53.24 GPU), with additional pruning after hybrid retrieval if the selection is missing or already guaranteed unchanged. Preserve the zero contributions in all task denominators. Absolute scores require evaluating every baseline question.

Run `python scripts/score_diver_v3.py --check --cost` from the repository root. For inference, place the pinned upstream Reranker/rerank_groupwise.py and Retriever/prompts.py in runs/diver and QExpand/prompts.py in runs/diver-v3/source/QExpand. Run `python scripts/diver_v3_prepare.py` to extract the prompt literals and package the worker with the existing encoder. The bundle is a base64-encoded zlib-compressed JSON mapping of file names to contents. Run its run.sh in a fresh vllm/vllm-openai:v0.10.2 container with Python 3 and enough space for all four checkpoints. Collect meta, hybrid, point, group, stage statistics and elapsed JSON under their file stems. Generation is stochastic and numerical replay uses the archived scores.
