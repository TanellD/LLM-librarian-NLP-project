# A prespecified test on four new forums

[Paper, Table 10](../../submission/main.pdf#page=16) · [Frozen protocol](https://github.com/TanellD/LLM-librarian-NLP-project/blob/308b0f9c3d4cf2c16ce6e78a766baec4ad80aa27/results/cqa-holdout/protocol.md) · [ID eligibility note](eligibility.md) · [Results](summary.json) · [CPU replay](../../scripts/cqa_holdout.py)

The [original 914 questions](../cqa-tokens/README.md) supplied all policy choices for this test. None enter its estimates or intervals. The 584 new questions come from the four remaining CQADupStack forums in the same [BEIR collection](https://huggingface.co/datasets/BeIR/cqadupstack), with [duplicate links](https://huggingface.co/datasets/BeIR/cqadupstack-qrels). The forum split is disjoint. The protocol uses a constructed workload with 50% recurrence. A common dataset and synthetic histories limit transfer to live traffic.

**H1 was inconclusive.** All three lower bounds had to be above −0.10 nDCG@10 points. Only Proximity cleared that threshold (+0.237). The intervals against the ERM adaptation and the mean query update include both zero and losses greater than 0.10 points. These results establish neither non-inferiority to the full set nor inferiority to either update.

**H2 passed.** Relative to identical promotion with MiniLM always running, bypass would save 6.90% of current reranker inputs (95% CI 5.31% to 8.66%). The lower bound had to exceed zero. The paired quality change against this same control was −0.169 [−0.349, −0.022] points.

**The joint claim was not established.** The study supports a saving at the reranking stage. In a separate comparison with memory-free retrieval, charging new reviews to a single sweep increased combined MiniLM input by 94.49%.

The [post hoc analysis on page 17](sensitivity.md) separates promotion from bypass, estimates sensitivity under a common gain and shows when repeated sweeps recover the one-time cost of reviewing memory.

## Primary contrasts and controls

| Policy | nDCG@10 | Candidate minus row [95% CI] | Requests bypassed | Reranking tokens avoided against row, % [95% CI] |
|---|---:|---:|---:|---:|
| Librarian, no gap, bypass | 23.811 | — | 7.56% | — |
| Proximity lookup | 23.110 | +0.702 [+0.237, +1.219] | 4.36% | +3.11 [+1.40, +4.96] |
| ERM adaptation | 23.984 | −0.173 [−0.614, +0.253] | 0.00% | +7.11 [+5.51, +8.89] |
| Mean query update | 23.910 | −0.099 [−0.551, +0.354] | 0.00% | +7.18 [+5.57, +8.95] |
| Librarian, no gap, always | 23.980 | −0.169 [−0.349, −0.022] | 0.00% | +6.90 [+5.31, +8.66] |
| No memory | 23.592 | +0.219 [−0.143, +0.579] | 0.00% | +6.90 [+5.31, +8.66] |
| Proximity with review | 23.149 | — | 4.36% | — |
| Fixed gap, always | 23.766 | — | 0.00% | — |
| Fixed gap, bypass | 23.709 | — | 3.20% | — |

The first row is the only candidate. Positive quality differences and positive token savings favor that row. H1 uses the three quality differences against Proximity, ERM and the mean query update. H2 uses the token ratio against the no-gap always-rerank control. All remaining comparisons are descriptive. A dash means no direct contrast is displayed. The cache cutoff is 0.93 for both variants. The fixed gap controls use 0.06. None were tuned on these four forums.

| Forum | Issues | Candidate | Proximity | ERM | Mean query | Always | No memory | Saved vs. always |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English | 243 | 22.046 | 21.666 | 22.223 | 22.185 | 22.158 | 21.847 | 6.12% |
| Gaming | 160 | 37.640 | 35.782 | 37.238 | 37.082 | 37.647 | 36.367 | 10.69% |
| Physics | 141 | 23.536 | 22.681 | 23.396 | 23.294 | 23.729 | 23.679 | 6.80% |
| Stats | 40 | 12.024 | 12.310 | 13.080 | 13.080 | 12.386 | 12.475 | 4.84% |

Bypass used fewer current MiniLM tokens and scored lower than always reranking in each forum. Gaming had the largest token saving (10.69%) and the smallest quality loss (0.008 points). The four means are descriptive. All differences and ratios were calculated before rounding.

Each forum has weight 1/4. Within each of its 100 fixed histories, recurring issues get half the weight and unfamiliar issues the other half. I sampled half the keys rounded down with seeds 20261221 through 20261224 in table order. Only lower-ID keys can match. Librarian requires two earlier keys to act. I look up the closest one without a gap threshold. When its reviewed passage belongs to the current BM25 top ten, the candidate bypasses MiniLM and promotes that passage in the BM25–E5 fusion. Its control reranks first and then makes the same move. Otherwise both rerank. Proximity needs only one eligible key and returns its previous list on a cache hit. ERM and the mean query update rerank their revised lists. The [development methods](../cqa-memory/README.md) and [extra reranking stage](../cqa-tokens/README.md) are unchanged.

## What the intervals test

The tolerance of 0.10 on the 0–100 scale was chosen before held-out scoring. It is below half the smallest development gain among the three competing policies (0.238). The tolerance is an explicit research judgment. There is no measured user threshold. I knew eligibility counts when the plan was written. [Short ID-filtered lists](eligibility.md) were documented before examining any new scores. Every eligible question remains in the analysis.

I resampled questions 10,000 times within each forum using seed 20261213, keeping all outcomes of a question together. I recomputed equal-forum means and the ratio of mean current tokens in each draw. Confidence bounds use the 2.5th and 97.5th percentiles. The lower endpoint is a one-sided 97.5% bound. I split the 5% error budget across two primary claims. H1 is one intersection-union decision and needs all three inequalities to hold. The intervals do not guarantee simultaneous coverage for separate claims of superiority. Decisions compare unrounded values. Inference conditions on these forums, histories and model outputs. It excludes variation across new forums, new histories and new training runs.

## Model tokens per 1,000 requests

| Policy | MiniLM review | MiniLM rerank | MiniLM combined | E5 current | E5 keys | E5 expansions | FLAN input | FLAN output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Librarian, no gap, bypass | 1,325,248 | 1,216,926 | 2,542,174 | 15,806 | 7,933 | 0 | 0 | 0 |
| Proximity lookup | 0 | 1,256,039 | 1,256,039 | 15,806 | 7,933 | 0 | 0 | 0 |
| ERM adaptation | 1,325,248 | 1,310,070 | 2,635,318 | 15,806 | 7,933 | 10,126 | 16,401 | 10,080 |
| Mean query update | 1,325,248 | 1,310,990 | 2,636,238 | 15,806 | 7,933 | 0 | 0 | 0 |
| Librarian, no gap, always | 1,325,248 | 1,307,087 | 2,632,335 | 15,806 | 7,933 | 0 | 0 | 0 |
| No memory | 0 | 1,307,087 | 1,307,087 | 15,806 | 0 | 0 | 0 | 0 |
| Proximity with review | 1,325,248 | 1,256,039 | 2,581,287 | 15,806 | 7,933 | 0 | 0 | 0 |
| Fixed gap, always | 1,325,248 | 1,307,087 | 2,632,335 | 15,806 | 7,933 | 0 | 0 | 0 |
| Fixed gap, bypass | 1,325,248 | 1,270,858 | 2,596,106 | 15,806 | 7,933 | 0 | 0 | 0 |

MiniLM counts are unpadded input tokens for pairs of at most 192 tokens. H2 concerns only the current pass over ten results. New reviews score up to 20 earlier documents, including abstentions. Charging one preparation of each snapshot per complete pass through its forum gives 498.60 historical entries per 1,000 requests. Existing reviews can be reused. Columns are rounded after aggregation. Model token counts are not interchangeable prices. No final answer generation, GPU rental, API fees or live latency were measured.

The model archive covers 584 historical titles with 443 accepted choices, 11,671 historical pairs and 6,223 distinct current query–document pairs scored across policies. The 58,400 question–history combinations reuse those outputs. The statistical sample still has 584 questions. The resulting ranking and token counts describe offline policy replay. Scoring every alternative required precomputing the pairs that bypass would skip in deployment.

## Offline verification

From the repository root, use Python 3.11 and NumPy 1.26.4.

```sh
python scripts/cqa_holdout.py --check
```

The [base inputs](inputs/base/) contain only numeric IDs, relevance links, scores and source digests. The [memory inputs](inputs/memory/) include historical lists, E5 products for updated keys and generation hashes. The [reranking inputs](inputs/tokens/) store MiniLM logits and token lengths. The replay checks the digests and ID masks, rebuilds the histories, evaluates all policies and verifies the paired bootstrap intervals and both decisions. You can reproduce this with no model weights, network connection or API credentials.

### Optional full rebuild

Install the [inference dependencies and local E5 and FLAN-T5 checkpoints](../cqa-memory/README.md#optional-rebuild-from-model-weights) and the [MiniLM checkpoint](../cqa-tokens/README.md#replay-and-pricing). Use an empty `runs/cqa-holdout` for a new rebuild. The builders resume completed forums. Only the first command needs network access.

```sh
python scripts/cqa_download.py --holdout
python scripts/cqa_inputs.py --holdout
python scripts/cqa_holdout_inputs.py
python scripts/cqa_holdout.py --inputs runs/cqa-holdout --out runs/cqa-holdout/summary.json
```

The [pinned downloader](../../scripts/cqa_download.py) uses identifiers e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c for texts and 13595a9f221256a9a21e91c8b0fed3563382b6a7 for links. The raw corpus remains local. The [builder](../../scripts/cqa_holdout_inputs.py) reuses each set of generated expansions for scoring and token accounting. Different hardware or library versions may produce slightly different logits.
