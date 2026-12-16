# How much reranking can memory avoid?

[Paper, Table 9](../../submission/main.pdf#page=15) · [Protocol](protocol.md) · [Results by forum](summary.json) · [Replay script](../../scripts/cqa_tokens.py)

I added a MiniLM reranker to the [914-question comparison](../cqa-memory/README.md). All policies share the same earlier records, lower-ID cutoffs, simulated histories and 50% recurrence. Scores below include this extra stage. Compare policies within this table. The [original comparison](../cqa-memory/summary.json) and the [BRIGHT GroupRank test](../group9/cost.md) have different pipelines.

**With existing reviews**, fixed Librarian would avoid 2.50% of current MiniLM input tokens. Removing the matching margin would avoid 5.64%. **With new reviews**, MiniLM would process 97.89% and 94.75% more tokens than the memory-free system over one sweep. All model calls needed to score the policies were run offline. These are replay estimates of avoided work. No final answers or paid API calls enter this comparison.

These 914 questions later became the development set for a [prespecified test on four new forums](../cqa-holdout/README.md). Its 584 questions enter a separate analysis.

## MiniLM per 1,000 incoming requests

| Policy | nDCG@10 | Requests skipped | Rerank tokens | Review tokens | Combined MiniLM | Rerank tokens saved, % [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| No memory | 19.580 | 0.00% | 1,510,633 | 0 | 1,510,633 | +0.00 [+0.00, +0.00] |
| Proximity lookup | 19.818 | 3.55% | 1,460,593 | 0 | 1,460,593 | +3.31 [+2.44, +4.22] |
| Proximity with review | 19.331 | 3.47% | 1,461,217 | 1,516,458 | 2,977,675 | +3.27 [+2.36, +4.26] |
| ERM update | 19.935 | 0.00% | 1,512,243 | 1,516,458 | 3,028,701 | −0.11 [−0.19, −0.02] |
| Mean query update | 19.983 | 0.00% | 1,512,539 | 1,516,458 | 3,028,997 | −0.13 [−0.23, −0.03] |
| Fixed Librarian, always | 19.753 | 0.00% | 1,510,633 | 1,516,458 | 3,027,091 | +0.00 [+0.00, +0.00] |
| Fixed Librarian, bypass | 19.806 | 2.64% | 1,472,925 | 1,516,458 | 2,989,382 | +2.50 [+1.64, +3.43] |
| No margin, always | 20.095 | 0.00% | 1,510,633 | 1,516,458 | 3,027,091 | +0.00 [+0.00, +0.00] |
| No margin, bypass | 20.148 | 5.93% | 1,425,491 | 1,516,458 | 2,941,948 | +5.64 [+4.46, +6.86] |

The last column compares current reranking to the first row. A negative value means more tokens. Both index updates still rerank ten documents. A change in document lengths can therefore change tokens even when the skip rate is zero. Rounding is applied after subtraction or summation.

- **Current ranking.** Score each of the first ten BM25–E5 results with MS MARCO MiniLM-L6-v2. Each pair includes the current question and the candidate title plus body, jointly truncated to 192 tokens. Count the attention mask, including special tokens and excluding batch padding. Sort those ten by score, keeping ties stable. Leave later ranks unchanged.
- **Cache.** On a hit, return the stored result list directly. On a miss, rerank the current list. I froze the two sets of cutoffs learned on the other seven forums in the retrieval study. I did not optimize them for MiniLM.
- **Index updates.** Run MiniLM on the ten highest documents of each updated fused ranking, with the same one-batch rules as before. An updated key does not trigger a skip.
- **Librarian.** Bypass requires an eligible historical key, a MiniLM selection and its presence in the current BM25 top ten. Both versions require two earlier keys. The fixed rule additionally requires a cosine gap of at least 0.06. On bypass, promote that choice in the fused ranking. The always-rerank control first reranks and then promotes the same choice. All other requests use the same reranked list. The reviewer checks 20 historical pairs even when it abstains.
- **Workload.** For each forum I charged a single preparation of each snapshot, then one request per probe. I averaged 100 snapshots, weighting recurring and new requests equally within each and weighting the eight forums equally. This gives 493.58 historical entries per 1,000 requests because the half-samples round down. This ratio depends on the assumed snapshot lifetime and is independent of the recurrence weight.

If the same prepared snapshot could serve further requests with identical aggregate behavior, the MiniLM review cost would break even against no memory at 40.2 sweeps for fixed Librarian and 17.8 without the margin. This divides preparation tokens by avoided reranking tokens per sweep. It assumes no updates, distribution shift, or change in the token mix. It excludes E5 and all other costs. This sensitivity calculation is not a measured lifetime.

## Paired comparisons with bypass

| Left policy | Reference | Left minus reference, nDCG@10 [95% CI] | Current tokens avoided vs. reference, % [95% CI] |
|---|---|---:|---:|
| Fixed Librarian, bypass | Fixed Librarian, always | +0.053 [−0.009, +0.161] | +2.50 [+1.64, +3.43] |
| Fixed Librarian, bypass | No memory | +0.226 [+0.058, +0.427] | +2.50 [+1.64, +3.43] |
| Fixed Librarian, bypass | Proximity lookup | −0.012 [−0.361, +0.307] | −0.84 [−1.90, +0.23] |
| Fixed Librarian, bypass | ERM update | −0.129 [−0.405, +0.121] | +2.60 [+1.73, +3.54] |
| Fixed Librarian, bypass | Mean query update | −0.177 [−0.452, +0.071] | +2.62 [+1.75, +3.57] |
| No margin, bypass | No margin, always | +0.053 [−0.025, +0.173] | +5.64 [+4.46, +6.86] |
| No margin, bypass | No memory | +0.568 [+0.283, +0.894] | +5.64 [+4.46, +6.86] |
| No margin, bypass | Proximity lookup | +0.330 [−0.084, +0.738] | +2.40 [+1.11, +3.71] |
| No margin, bypass | ERM update | +0.213 [−0.099, +0.522] | +5.74 [+4.55, +6.97] |
| No margin, bypass | Mean query update | +0.165 [−0.139, +0.468] | +5.76 [+4.57, +6.99] |

Each point estimate compares the same requests. Positive quality differences favor the left policy. Positive token savings mean the left policy uses fewer MiniLM reranking tokens. Every resample recomputes the ratio of means. I drew 10,000 paired question samples within forums with seed 20261213. I kept all observations for a question together and held histories, reviews, cutoffs and model outputs fixed. These are pointwise 95% intervals for exploratory contrasts. They do not control familywise error.

There was no prespecified maximum acceptable loss. A difference whose interval crosses zero is inconclusive. It does not establish non-inferiority or equivalence. The same limitation applies to [the original comparison without MiniLM reranking](../cqa-memory/README.md).

## Other model tokens per 1,000 requests

| Policy | E5 current query | E5 earlier keys | E5 expansions | FLAN-T5 input | FLAN-T5 output |
|---|---:|---:|---:|---:|---:|
| No memory | 15,263 | 0 | 0 | 0 | 0 |
| Proximity lookup | 15,263 | 7,578 | 0 | 0 | 0 |
| Proximity with review | 15,263 | 7,578 | 0 | 0 | 0 |
| ERM update | 15,263 | 7,578 | 11,375 | 16,313 | 11,370 |
| Mean query update | 15,263 | 7,578 | 0 | 0 | 0 |
| Fixed Librarian, always | 15,263 | 7,578 | 0 | 0 | 0 |
| Fixed Librarian, bypass | 15,263 | 7,578 | 0 | 0 | 0 |
| No margin, always | 15,263 | 7,578 | 0 | 0 | 0 |
| No margin, bypass | 15,263 | 7,578 | 0 | 0 | 0 |

E5 encodes the current question once, including on cache hits. I assume precomputed document vectors and charge one historical encoding per stored question, plus ERM's distinct nonempty expansions per title. A shared historical title vector can serve matching and search. I count FLAN-T5 prompts before removal of duplicate or empty outputs, and generated tokens through EOS, excluding the decoder start token and trailing padding. FLAN-T5 and MiniLM tokens have different computational costs. I keep the model totals separate.

The full input archive contains 9,600 unique current query–document pairs across all alternative shortlists. It covers 914 historical titles, 757 positive selections and 1,514 expansion prompts (29,962 input and 20,671 output tokens). These are preparation totals for the archive. A simulated history contains only a subset of those records. Text digests matched all eight prior FLAN-T5 runs.

## Replay and pricing

Run from the repository root with Python 3.11 and NumPy 1.26.4.

```sh
python scripts/cqa_tokens.py --check
```

The [inputs](inputs/) contain document IDs, logits, token counts and digests. The replay verifies the original per-forum scores for all seven retrieval policies before checking this table. To rebuild locally, use the same [data and weights](../cqa-memory/README.md#optional-rebuild-from-model-weights) plus [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) in `models/minilm-verifier-233902d`. The [builder](../../scripts/cqa_tokens_inputs.py) uses only local models. It reuses the original MiniLM choices and verifies the decoded FLAN outputs. Numerical differences on another device can affect logits.

```sh
python scripts/cqa_tokens_inputs.py
python scripts/cqa_tokens.py --inputs runs/cqa-token-inputs --out runs/cqa-token-rebuild.json
```

For a model-only USD estimate per 1,000 requests, append `--rates MINILM E5 FLAN_IN FLAN_OUT` to the replay command, replacing each name with its price per million tokens. For each model multiply its volume above by its corresponding rate and divide by one million. The second estimate treats only the MiniLM reviews as already available. It still charges for E5 and any expansion. There is no observed per-token tariff for these local CPU runs. Dollar savings, answer generation, storage, hardware overhead and latency were not measured.
