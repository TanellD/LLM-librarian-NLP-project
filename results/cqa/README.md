# External test on recurring technical questions

The fixed rule raised nDCG@10 from **19.191 to 19.443** at 50% simulated
recurrence. The paired gain was +0.252 [0.074, 0.461], meeting the
[predefined criterion](protocol.md). A secondary control removed the
0.06 matching margin and scored 19.847. The results support reuse on this
derived workload. They do not establish that the fixed rule is optimal.

The [follow-up comparison](../cqa-memory/README.md) applies two published memory rules to these histories. It is separate from the original test.

## Construction

The [BEIR release](https://huggingface.co/datasets/BeIR/cqadupstack) of
[CQADupStack](https://github.com/D1Doris/CQADupStack) supplies real Stack
Exchange wording. No target is shared by separate query IDs in the selected
[test labels](https://huggingface.co/datasets/BeIR/cqadupstack-qrels).
For each query with at least two linked lower-ID questions, reserve the second
oldest by numeric ID as the historical question. Remove every reserved key
from the corpus. Score the original query against the remaining linked
lower-ID posts. The historical search uses its own title and lower-ID
documents. The duplicate relation defines the issues, while the automatic
reviewer has no access to the judgments.

This yields 914 issues from eight forums. The procedure favors issues that
have attracted several duplicates. Numeric IDs approximate posting order.
The index uses static corpus statistics, and duplicate annotation dates are
unknown. The histories and the assumption of one shared issue per group are
simulated. These are neither natural traffic rates nor official BEIR scores.

## Comparison

BM25 searches title plus body. E5-small-v2 reranks the current top 100 by
title cosine. Reciprocal rank fusion adds a bonus for the original top 20.
The MS MARCO MiniLM-L6-v2 reviewer selects the highest positive logit from
the earlier BM25 top 20. Of 914 earlier requests, 757 had a selection, 142
selected a listed target, and 93 selected a passage in the current raw top
ten. A listed target was available in 356 historical candidate lists.

For each later question, only earlier keys within a sampled history are
available. At least two are required. The primary rule promotes one passage
to first after fusion only if the match clears the margin and the passage
is in the later BM25 top ten. All methods use the same histories.

| Forum | Issues | Fusion | Fixed rule | Gain | Gain without margin |
|---|---:|---:|---:|---:|---:|
| Android | 103 | 26.55 | 27.43 | +0.88 | +1.98 |
| GIS | 47 | 27.11 | 27.49 | +0.38 | +1.17 |
| Mathematica | 101 | 22.87 | 22.87 | 0.00 | +0.36 |
| Programmers | 119 | 18.65 | 19.05 | +0.41 | +1.05 |
| TeX | 329 | 13.66 | 13.72 | +0.06 | +0.19 |
| Unix | 113 | 14.51 | 14.47 | −0.03 | +0.04 |
| Webmasters | 63 | 21.21 | 21.16 | −0.05 | +0.07 |
| WordPress | 39 | 8.97 | 9.35 | +0.38 | +0.38 |
| **Total / mean** | **914** | **19.19** | **19.44** | **+0.25** | **+0.66** |

Each forum has equal weight. The 100 histories per forum stay fixed in
10,000 paired bootstrap samples of questions within forums. Omitting each
forum in turn left a mean gain between +0.163 and +0.295. The gain was
−0.003 with no recurrence, +0.125 at 25%, and +0.506 at 100%.

The fixed rule recognized 13.43% of recurring issues. Removing the margin
raised recognition to 54.84%. At 50% recurrence, promotions from a different
issue rose from 0.12% to 0.64% of all requests. This is an issue-ID mismatch,
not necessarily an irrelevant passage. The no-margin control beat the fixed
rule by 0.404 [0.169, 0.700]. Unrestricted in-pool promotion scored 19.502.
Selective minus unrestricted was −0.059 [−0.217, +0.088]. These are secondary,
unadjusted comparisons. Simulating perfect review among the historical top
20 using linked targets yielded 19.76. This diagnostic uses labels and is
excluded from automatic method claims.

## Error analysis

The [case archive](cases.json) records each forum, probe and matched key
for which selective promotion changed nDCG@10 in at least one of the 100
sampled histories. Each of the 26 affected questions had just one such key.
Of the 16 gains and 10 losses, all gains and nine losses followed a match
to the correct issue. Page 15 of the [primary report](../../submission/main.pdf)
traces four examples.

The archive records post IDs, ranks, scores and history counts. The first
history and all ranks are numbered from one. The 527 improvements and 377
declines count individual question–history pairs without weights. The
reported rates of 0.85% improved and 0.46% declined give forums equal weight
and assign half the weight to recurring questions. Use the source dataset
to look up the text by forum and post ID.

## Reproduction

From the repository root, run `python scripts/cqa_replay.py --check` for the
aggregate results and `python scripts/cqa_cases.py --check` for the case archive. The [summary](summary.json)
includes scores by forum, recurrence rates and uncertainty. The frozen files
contain IDs and model outputs. For a new inference run, use a separate checkout,
download with `python scripts/cqa_download.py`, and run `python scripts/cqa_inputs.py`
after providing the local checkpoints in `scripts/reserved_inference.py`,
PyArrow, PyTorch and Transformers. The builder skips an existing forum JSON,
so use an empty output directory for new inference. Source revisions are
pinned in the downloader. No paid API or GPU service is needed.
