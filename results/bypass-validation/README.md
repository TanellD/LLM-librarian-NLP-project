# Top-ten bypass on 230 additional GroupRank-7B questions

**The call-reduction target passed. The quality target narrowly failed.** At 50% recurrence, bypass would save 35.22% of reranker calls and 34.72% of prompt plus generated tokens. The score rose by 0.37 points, with a paired 95% interval from −1.047 to +1.779. The [protocol](protocol.md) required the lower bound to exceed −1. The cost of feedback, retrieval and generation remains outside these savings.

![Call reduction and paired quality changes across recurrence rates](../figures/bypass-validation.svg)

## Frozen bypass rule

The [77 development questions](../review-controls-v1/README.md) determined the rule. The remaining 230 probes have prior retrieval measurements but had no GroupRank scores during threshold selection. Each task has 100 seeded histories containing half its issues, rounded down. E5-small-v2 requires a cosine margin of 0.06. When the earlier DeepSeek V4.1 Flash selection appears in the original-query DIVER-Retriever-4B-1020 top ten, return the raw ranking with that document first. Otherwise use DIVER-GroupRank-7B. The current raw top 100 and saved judgments are identical across methods.

| Task | Questions | Always GroupRank | Top-ten bypass | Calls skipped | Always fuse | Promote after fusion |
|---|---:|---:|---:|---:|---:|---:|
| Biology | 77 | 46.82 | 47.86 | 36.82% | 51.66 | 52.16 |
| Economics | 77 | 32.75 | 31.30 | 35.46% | 32.36 | 32.57 |
| Psychology | 76 | 40.71 | 42.24 | 33.38% | 45.04 | 47.06 |
| Equal task mean | 230 | 40.09 | 40.47 | 35.22% | 43.02 | 43.93 |

170 questions could trigger a bypass in at least one history. Weighted across requests, 13.91% improved and 12.42% worsened versus always reranking. The raw retriever alone scored 39.54. Random skips at the same rate within each task scored 39.89. The top-ten rule gained 0.58 [−0.38, 1.55] against random skips. Skipping on exactly the same requests while preserving raw order scored 39.44. Moving the historical passage first added 1.03 [0.36, 1.76] against that control.

## Quality when retaining all reranking

The stronger baseline combines the GroupRank ordering with the current raw top 20 by reciprocal rank fusion (offset 60, weights 1 and 0.1). It scores 43.02. The top-ten bypass with fusion on delegated requests scored 42.15 (−0.87 [−2.08, +0.33]).

After inspecting those comparisons, I tested the already implemented alternative of promoting a matched historical selection after ranking. These additional contrasts are exploratory.

| Always-rerank baseline | Alone | + Librarian | Paired Δ nDCG@10 [95% interval] |
|---|---:|---:|---:|
| GroupRank-7B | 40.09 | 41.43 | +1.34 [0.46, 2.26] |
| GroupRank-7B with raw rank fusion | 43.02 | 43.93 | +0.91 [0.15, 1.70] |
| Same fusion, restrict promotion to raw top ten | 43.02 | 43.91 | +0.89 [0.15, 1.67] |

These gains require all reranker calls. The fusion gain at 100% recurrence was 1.82 points and at 0% it was zero. All comparisons use task-macro nDCG@10 on a 0–100 scale and paired question bootstrap intervals with 10,000 draws, conditional on the recorded histories. The intervals have no multiplicity correction. These results cover three tasks and the 7B reranker. The complete DIVER-v3 leaderboard system was outside this run.

## Validation and cost

All 230 rankings passed input checksum, candidate exclusion and seeded shuffle checks. Four of 4,600 groups failed strict parsing. The scorer assigned zero contribution on that pass as in the development worker. Excluding those four queries while retaining original histories left the bypass gain at +0.34 [−1.11, 1.80] and post-fusion promotion at +0.93 [0.15, 1.76].

The H200 processed 13,587,770 prompt and 5,203,669 generated tokens in 1,182 seconds of timed inference. Approximately 28 minutes of pod lifetime at $5.29 per hour plus 65 GB of temporary disk gives an estimated $2.48. The full validation ran the reranker on every question to score the counterfactual. Token savings are replay estimates, not a measured reduction in the bill.

## Replay

Run `python scripts/bypass_validate.py --check` with the pinned NumPy environment to verify the [candidate rankings](candidates.json), [GroupRank outputs](record.json) and [results by recurrence](summary.json). Render the figure with `python scripts/plot_bypass_validation.py` and Matplotlib.

To prepare inference again, `python scripts/bypass_prepare.py` uses the checksummed local three-task DIVER retriever arrays and pinned upstream prompts. The resulting runs/bypass-validation/bundle.txt is a base64-encoded zlib-compressed JSON map of filenames to contents. Run worker.py from the extracted directory with vllm/vllm-openai:v0.10.2, PyArrow and a continue.flag file for the post-pilot batches. Convert the worker's group.json to zlib-compressed base64 in runs/bypass-validation/result.b64 before running `python scripts/bypass_validate.py --import-run`. Inference is stochastic. The frozen-score replay is deterministic.
