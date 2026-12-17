# What does top-ten bypass save?

At 50% simulated recurrence on all twelve tasks, bypass skips 19.84% of
GroupRank calls and 18.69% of input and generated tokens combined
(paired 95% interval 17.62–19.78%). Each skipped request avoids 20 group
calls. Each request is still retrieved and matched. The matched passage moves
to first in the raw ranking when it appears in the raw top ten. Otherwise
the system reranks, fuses, and promotes any matched passage in the pool.
The resulting nDCG@10 change was −0.264 [−0.689, +0.175] versus always
reranking and fusing. The pooled analysis includes development issues.

Against selective promotion that retains both reranking passes, the paired
change was −0.830 [−1.118, −0.541]. The two policies also differ in how
they handle choices at raw ranks 11–100. On the nine evaluation tasks,
top-ten bypass avoided 14.87% of calls and 14.09% of tokens [12.92, 15.29],
with a change of −0.195 [−0.657, +0.265] versus fusion. The planned top-three
bypass avoided 10.51% of calls on those tasks, below the 20% target.
It avoided 9.74% [8.64%, 10.89%] of GroupRank tokens and changed nDCG@10
by +0.108 [−0.300, +0.510] points against fusion. See the first row of
[Table 8](../../submission/main.pdf#page=14).

The exploratory_contrasts section of [the replay output](practical-effects.json)
also compares the same 1,384 issues under different historical inputs. Each
nominal interval uses 10,000 paired question draws within tasks, holding
histories fixed. Cached minus fresh BM25 review was +0.250 [−0.021, +0.529].
Shortened keys minus paraphrase keys with unchanged review was +0.103
[−0.009, +0.218]. These comparisons were chosen after viewing the results.

## Repricing a fixed workload

The [OpenRouter model catalog](https://openrouter.ai/api/v1/models) checked
16 December 2026 had no DIVER-GroupRank-7B listing. The following scenarios
price the observed workload with substitute rates. Model quality, tokenization
and length may differ in an actual deployment. Per million uncached tokens,
the Qwen3.5-9B scenario charges $0.085 input and $0.125 output. DeepSeek
V4.1 Flash charges $0.05 input and $0.48 output in this snapshot.

| Stage | Mean input tokens | Mean output tokens | Assumed frequency |
|---|---:|---:|---|
| GroupRank before bypass | 68,835 | 21,741 | Per incoming request |
| Avoided by top-ten bypass | 12,581 | 4,349 | Per incoming request |
| Historical Flash review | 6,800 | 2 | Per reviewed request |
| Flash answer | 2,023 | 87 | Per answer |

The answer estimate uses 137 distinct two-passage contexts on 70 questions
in a separate pilot. Assume 500 reviews and 1,000 answers per 1,000 incoming
requests. The baseline has no memory maintenance charge. The review frequency
is a scenario assumption. Recurrence does not determine it.

| USD per 1,000 requests | Qwen3.5-9B ranking rates | Flash ranking rates |
|---|---:|---:|
| Baseline ranking | 8.569 | 13.877 |
| Answer generation at Flash rates | 0.143 | 0.143 |
| Baseline total | 8.711 | 14.020 |
| Avoided ranking cost | 1.613 | 2.716 |
| Added review cost at Flash rates | 0.171 | 0.171 |
| Top-ten total | 7.269 | 11.474 |
| Net savings | 16.56% | 18.16% |

At the Qwen proxy rates, ranking consumes 98.36% of the two-stage baseline
bill, including 31.72% of ranking cost for output tokens. The answer share
is small because the pilot answers were short. Longer, more expensive answers
reduce the percentage saved. The figures exclude retrieval, embedding, storage,
provider fees, and capacity overhead. A fixed hourly GPU bill may be unchanged.
The actual nine-task GPU run cost approximately $8.83 for 1,077 queries,
including setup and temporary disk, and reranked every query.

Run `python scripts/practical_effects.py --check` to reproduce the
[estimates](practical-effects.json) offline. For each bootstrap draw, the
calculation divides the mean number of avoided tokens by the mean total tokens.
It uses the same paired question resample for numerator and denominator.
