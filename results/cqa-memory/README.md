# Reusing a list, updating an index or moving one result

[Paper, Table 7](../../submission/main.pdf#page=13) · [Protocol](protocol.md) · [Scores, intervals and thresholds](summary.json) · [Offline replay](../../scripts/cqa_memory.py)

This exploratory study uses the same 914 questions from eight CQADupStack forums as the [original test](../cqa/README.md). That test's results were known before these comparisons. I implemented two published memory mechanisms within one retrieval pipeline. The original systems used different data, objectives and evaluation settings.

## Direct comparisons

Subtract the indicated policy from Librarian with its original 0.06 margin. Units are nDCG@10 points on a 0–100 scale. The two paired intervals are 97.5% each, using Bonferroni correction for a family level of 95%.

| Contrast | Difference and interval |
|---|---:|
| Librarian − Proximity lookup | +0.002 [−0.360, +0.822] |
| Librarian − ERM adaptation | −0.483 [−0.891, −0.106] |

The interval against Proximity includes zero. It does not establish equivalence. The ERM adaptation scored higher on seven of eight forums and its paired difference from fixed Librarian excludes zero. This result is conditional on the candidate pool, feedback proxy and simulated histories.

I added two checks after seeing the initial scores. Librarian without the margin minus ERM was −0.080 [−0.396, +0.215]. The mean query update minus ERM was +0.263 [+0.059, +0.498]. These are exploratory 95% intervals without multiplicity correction. The highest mean in this table came from the simple update that uses no generated text.

In further post hoc checks, Librarian without the margin minus Proximity was +0.406 [+0.008, +1.208], and minus the mean query update it was −0.343 [−0.699, −0.036]. These are unadjusted 95% intervals. No acceptable loss was prespecified. In particular, the interval against ERM allows a loss of almost 0.4 points. The data do not establish equivalence or non-inferiority.

The [separate MiniLM experiment](../cqa-tokens/README.md) tests token use by adding a common reranking stage. Do not pair the scores in this table with savings from that different pipeline.

## All methods

| Policy | Mean | Difference from fusion and 95% interval |
|---|---:|---:|
| BM25 + E5 fusion | 19.191 | — |
| Proximity lookup | 19.441 | +0.250 [−0.451, +0.525] |
| Proximity with MiniLM review | 18.996 | −0.195 [−0.513, +0.467] |
| ERM, one update batch | 19.926 | +0.735 [+0.366, +1.125] |
| Key + mean query vector | 20.189 | +0.998 [+0.550, +1.497] |
| Librarian, fixed margin | 19.443 | +0.252 [+0.074, +0.461] |
| Librarian, no margin | 19.847 | +0.656 [+0.332, +1.031] |
| List on Librarian matches | 18.913 | −0.278 [−0.749, +0.184] |
| Reviewed list on Librarian matches | 19.001 | −0.191 [−0.677, +0.271] |

These intervals are pointwise. Each difference uses unrounded scores. A positive difference here favors the row's policy. The last two controls use the exact same accepted matches as Librarian and replace the entire list even if the selected document fails Librarian's top-ten check. The [JSON](summary.json) also gives direct secondary contrasts.

## Results by held-out forum

| Forum | Questions | Fusion | Fixed Librarian | Proximity | ERM | Cache cutoff | Hits | Reviewed cutoff | Reviewed hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| android | 103 | 26.550 | 27.426 | 26.556 | 28.678 | 0.93 | 6.34% | 0.92 | 8.18% |
| gis | 47 | 27.108 | 27.492 | 27.743 | 27.862 | 0.93 | 5.30% | 0.92 | 7.48% |
| mathematica | 101 | 22.874 | 22.874 | 22.806 | 23.261 | 0.93 | 0.97% | 0.93 | 0.97% |
| programmers | 119 | 18.648 | 19.054 | 19.558 | 20.018 | 0.93 | 4.62% | 0.99 | 0.00% |
| tex | 329 | 13.662 | 13.721 | 13.843 | 14.310 | 0.93 | 3.34% | 0.93 | 3.34% |
| unix | 113 | 14.505 | 14.470 | 14.388 | 14.533 | 0.93 | 3.92% | 0.93 | 3.92% |
| webmasters | 63 | 21.212 | 21.159 | 21.663 | 20.929 | 0.93 | 3.87% | 0.93 | 3.87% |
| wordpress | 39 | 8.972 | 9.347 | 8.972 | 9.821 | 0.93 | 0.00% | 0.93 | 0.00% |

The two caches served 3.55% and 3.47% of weighted requests. The fixed Librarian matcher accepted 7.76% before checking the selected passage or its rank. On 34.82% of requests the current candidate pool included at least one updated ERM key. These rates measure different events. None directly measures how often a ranking improved or how much time a live system would save.

## What changes between policies

All methods read the same 100 random half-sample histories per forum. Earlier keys must have a lower post ID than the probe. Each historical list uses documents with IDs below its own key. All earlier issue posts are excluded from the corpus. IDs approximate time and BM25 collection statistics are shared across requests. The replay is a simulation, with no new writes from test requests.

- **Current fusion.** BM25 retrieves 100 documents. E5 reranks their titles. [Rank fusion](../../scripts/score_history20.py) adds the original BM25 top-20 bonus. For each earlier title I rebuilt its historical ranking the same way and checked its first 20 BM25 results against the original archive.
- **Librarian.** Of the 20 historical BM25 candidates, MiniLM selects the highest positive logit or abstains. With at least two eligible keys and an E5 cosine gap of at least 0.06, the selected document moves to the front if it is in the current BM25 top ten. Removing the gap leaves the two-key and top-ten requirements intact.
- **Proximity.** I adapted the lookup in [Bergman et al., Algorithm 1](https://arxiv.org/html/2503.05530v1#S3). One eligible key suffices. A hit returns the nearest key's entire historical ranking. It can include items outside the current pool. A miss returns current fusion. I used fixed snapshots without eviction. The reviewed variant moves MiniLM's choice to the front of the stored list before serving it. The two variants tune their absolute cosine cutoffs separately. Each held-out forum uses the best equal-forum mean on the other seven, with a 0.70–1.00 grid in steps of 0.01 plus off. A tie at 12 decimals favors off and then the higher cutoff.
- **Evolving Retrieval Memory.** I adapted [Hu et al.](https://proceedings.mlr.press/v306/hu26ac.html), using their [attribution and key update](https://arxiv.org/html/2602.05152v1#S4.SS3) in one batch. MiniLM's choice proxies for success. FLAN-T5-base receives the earlier title alone and generates a paraphrase and a possible answer. I discard empty and duplicate outputs per title. For each unit, the gain is the cosine with the earlier query after adding its vector to the document key, minus the original cosine. I normalize softmax weights over positive gains only, then sum weighted gains per document and unit over eligible history entries. I add at most two highest-scoring unit vectors to each original key and normalize. E5 reranks only the current BM25 candidates before fusion. This restricts the ability of a full index update to recover missing items. I omit iterative expansion, independent correctness checks and repeated updates.
- **Mean query control.** Given identical MiniLM choices, I add the mean vector of eligible historical titles assigned to the document and normalize. This uses no generated expansions.

The [earlier BRIGHT index experiment](../index-memory-v1/README.md) used another corpus and feedback protocol. Its figures are outside these comparisons.

## Estimation and replay

Within each history I give half the weight to recurring issues and half to new issues. I average histories and weight forums equally. The paired bootstrap resamples questions within each forum 10,000 times with seed 20261213, carrying along every historical observation for each question. Both cache cutoffs are refit inside every draw. Intervals are percentile intervals conditional on these forums, histories, retrieval outputs, generated text and reviewer choices. They do not quantify variation across new forums.

From the repository root with Python 3.11 and NumPy 1.26.4, run

```sh
python scripts/cqa_memory.py --check
```

The replay uses [the original scores](../cqa/) and [archived model outputs](inputs/). It verifies SHA-256 links to the original files, reproduces three published scores per forum, and checks all estimates against [summary.json](summary.json). Each input file contains the historical rankings, model hashes and a digest of generated units. For each selected document the vector basis consists of its title, the historical titles that selected it and their distinct generated units. The Gram matrix and dot products with eligible probes let the script reconstruct updated cosine scores without model downloads.

### Optional rebuild from model weights

The [builder](../../scripts/cqa_memory_inputs.py) uses local files. Download the pinned data with `python scripts/cqa_download.py`. Place [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) in `models/models--intfloat--e5-small-v2/snapshots/ffb93f3bd4047442299a41ebb6fa998a38507c52` and [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) in `models/flan-t5-base-7bcac57`. Check model hashes against an input manifest. The local run used PyArrow 19.0.1, PyTorch 2.15.0, Transformers 4.57.6 and Tokenizers 0.22.2 in addition to the replay environment. The download script uses Requests.

```sh
python scripts/cqa_memory_inputs.py
python scripts/cqa_memory.py --inputs runs/cqa-memory-inputs --out runs/cqa-memory-rebuild.json
```

The builder skips completed forums in its output folder. It runs greedy decoding with 32 new tokens per prompt and uses no API. Model versions and numerical precision can affect a fresh run. Use the archived inputs for exact replay.
