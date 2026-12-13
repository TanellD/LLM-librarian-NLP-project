# Transfer to DIVER components

The [protocol](../../docs/diver-protocol.md) holds earlier requests, votes, candidate passages and E5-small-v2 matches fixed. Only the ranking at the later encounter changes. All scores are nDCG@10 on a 0–100 scale.

## Original questions

| Ranking | Biology | Economics | Psychology | Equal-domain mean |
|---|---:|---:|---:|---:|
| Published DIVER-Retriever (v2) | 49.0 | 32.0 | 41.9 | 40.97 |
| Local Diver-Retriever-4B-1020 | 49.97 | 31.76 | 42.13 | 41.29 |
| Published DIVER (v3), full pipeline | 66.0 | 42.4 | 55.0 | 54.47 |

These are the 103, 103 and 101 original questions respectively. Published means here average the three rounded domain scores from [Sun et al.](https://arxiv.org/pdf/2508.07995v5), tables on page 7. The corresponding twelve-dataset scores in the paper are 31.9 and 46.8. The local run uses raw BRIGHT passages, a single original query and Transformers BF16. It omits DIVER's corpus processing and iterative query expansion. The difference between 41.29 and 40.97 is a reproduction discrepancy. No memory is active in this table.

## Recurring questions

The replay uses the same 77 development issues and 100 histories at 50% recurrence. Each method can promote one historical passage only inside its own current top 100. Confidence intervals resample questions within domains with their histories together. All results are exploratory. The supplied positive and simulated checks use benchmark relevance labels at the earlier encounter.

| Earlier evidence | NVIDIA Llama NV-Embed-Reasoning-3B | Diver-Retriever-4B-1020 | DIVER gain [95% interval] |
|---|---:|---:|---:|
| None | 53.08 | 46.50 | — |
| AI majority Direct | 52.13 | 46.97 | +0.47 [−1.08, +2.39] |
| Up to three simulated checks | 55.65 | 49.54 | +3.04 [+1.37, +5.06] |
| Supplied positive | 60.06 | 55.13 | +8.63 [+5.64, +11.90] |

Automatic review gave a larger change on DIVER than on NVIDIA by 1.43 points [0.30, 2.71]. Its own gain on DIVER is uncertain. The automatic change is concentrated in economics (+2.03), with small decreases in biology (−0.45) and psychology (−0.17). The corresponding difference in gains for three checks is +0.47 [−1.13, +1.85]. The intervals describe sampling variability of these questions conditional on the frozen outputs.

## After reranking

[Diver-GroupRank-7B](https://huggingface.co/AQ-MedAI/Diver-GroupRank-7B) scored the same top 100 in groups of ten over two seeded shuffles. The worker sums scores and breaks ties by first appearance in the first shuffle. The baseline rose from 46.50 to 46.70 (paired change +0.19 [−5.74, +6.25]). Changes are computed before rounding.

| Historical feedback after GroupRank | Score | Change [95% interval] |
|---|---:|---:|
| AI majority Direct | 46.62 | −0.07 [−1.01, +0.91] |
| Up to three simulated checks | 49.02 | +2.32 [+1.09, +3.78] |
| Supplied positive | 55.34 | +8.64 [+5.90, +11.69] |

The checks helped in biology (+2.31), economics (+2.20) and psychology (+2.47). This establishes a consistent direction for the simulated policy on this development workload. Automatic review remains uncertain. These results do not establish an advantage over the full DIVER-v3 system.

### Pilot and compute

An initial six-question pilot generated 8,000 tokens on every request. I added an explicit stop at the first closing answer tag before scoring relevance. This reduced generation from 960,000 to 139,075 tokens and batch time from 481 to 81 seconds. Across the two pilot runs, 1,064 of 1,200 passage scores, 84 of 120 complete groups and one of six final orders matched. Sampling and batching may affect the result. The full comparison uses only the second configuration. The uncertainty intervals condition on frozen outputs.

All 1,540 groups parsed. The run used 4,568,739 input and 1,746,821 generated tokens. The two temporary GPU allocations together cost approximately $1.50 at their listed hourly rates, including the extra pilot and setup. This is a runtime estimate, separate from prospective token savings.

### Selective reranking

When an earlier majority-Direct passage matched under the E5 gate and appeared in the current encoder top ten, returning the encoder ranking would bypass 16.82% of GroupRank requests and 16.44% of total reranker tokens. This uses per-query prompt and generation counts weighted by replay traffic. Promotion on these same requests changed overall quality by −0.13 points relative to always reranking. Keeping the encoder order changed it by −0.05 [−1.82, +1.68]. Skipping at random at the same within-domain rates yielded an expected +0.01. The paired advantage of memory over random skipping was −0.06 [−1.44, +1.32], conditional on those rates. These exploratory controls do not establish superior selection or equivalence. Historical review costs, batching and retrieval costs are outside the token estimate.

## Offline checks

Run `python scripts/diver_group_results.py --check` to reconstruct the reranking orders and verify token statistics from [the group scores](group-records.json) and [initial pilot](pilot-default.json). The records omit document text and generated explanations.

Run `python scripts/score_diver.py --check` from the repository root after installing the repository requirements. [rankings.json](rankings.json) contains top-100 corpus row numbers for the 77 issues, model and corpus revisions, and the number of positives and one-based ranks of top-ten hits for each of the 307 questions. [summary.json](summary.json) contains the replay results. All candidate row numbers are zero-based within a domain.

The optional GPU workers use public data. Run `scripts/diver_encode.py` with a separate output directory specified by `DIVER_OUTPUT`, then place the six files under `runs/diver/retriever`. The `--export` conversion requires the original local BRIGHT study cache, including its download manifest, ordered documents and split files. The cache is excluded from the repository. The offline replay uses the exported records directly.

To rerun just the ranking stage, run `python scripts/diver_group_results.py`. Copy `runs/diver/input.json` and `scripts/diver_group.py` into a separate worker directory. The A100 worker used Torch 2.8.0, vLLM 0.11.0, Transformers 4.57.6 and PyArrow. Run `python diver_group.py` there. For the initial pilot only, set `DIVER_UNCAPPED_ANSWER=1` to disable the explicit answer stop. For the standard run leave this unset. After checking the six-question pilot, create an empty `continue.flag` in that directory within 15 minutes to process the other questions. Retrieve `group.json` and use `python scripts/diver_group_results.py --validate PATH` in a disposable checkout to export fresh orders, then `python scripts/score_diver.py` to score them. The worker uses the pinned [upstream prompt](https://github.com/AQ-MedAI/Diver/blob/cfdf09ad863540f78a655880ef133c4cb28b3676/Reranker/rerank_groupwise.py).
