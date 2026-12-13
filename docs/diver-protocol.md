# DIVER transfer protocol

13 December 2026. Fixed before scoring any DIVER outputs. Development outcomes on NVIDIA and the E5 transfer are already known.

The [original paper](https://arxiv.org/abs/2508.07995v1) reported 28.9 (retriever) and 41.6 (pipeline). The [revised report](https://arxiv.org/pdf/2508.07995) reports 31.9 (4B-1020 retriever) and 46.8 (DIVER-v3-GroupRank). These are distinct 12-dataset results.

## Retrieval

Use AQ-MedAI/Diver-Retriever-4B-1020 at 3984377d297f4c3bcf5d625ea7b48feea7f58c57 with the batch document and query prefixes from [the official code](https://github.com/AQ-MedAI/Diver/blob/cfdf09ad863540f78a655880ef133c4cb28b3676/Retriever/retrievers.py), a 16,384-token limit, last-token pooling and normalized embeddings. Use Transformers BF16 SDPA instead of vLLM. Score the three full short-document corpora with original queries, official exclusions and stable ties. Compute ordinary per-domain means over all 307 questions separately from the 77-question matched replay. No reuse of evaluation answers in inference.

Compare with the frozen 77-issue recurring workload and the same automated votes, earlier candidate lists and E5 gate. Primary automatic policy promotes the first AI majority Direct passage within the current top 100. Positive controls supply an accepted positive or simulate up to three checks. Use the original paired question bootstrap, 50% recurrence, macro aggregation and stable order. The same-document-universe rule applies to all three primary comparisons. Compare the gain on DIVER directly to the gain on NVIDIA on identical question contributions. Also measure how often the top-ten routing rule fires.

## GroupRank pilot

If retrieval outputs pass validation, use the separate reranking budget to check AQ-MedAI/Diver-GroupRank-7B at 42a9504b32616f155970d5b7f349b63dc24b3e27 on the DIVER top 100. Start with the first two questions per domain by SHA-256 of diver-pilot-v1| followed by issue key. Use the official group prompt, ten documents per group and two shuffled passes with fixed seeds. Measure throughput and parse coverage. Continue the remaining development questions only if throughput projects within the cap. Reject incomplete coverage as a full comparison. Report model and implementation differences. This is a component transfer experiment. No document reprocessing, iterative query expansion or complete leaderboard reproduction is implied.
