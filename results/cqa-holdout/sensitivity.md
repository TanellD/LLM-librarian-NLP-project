# How precise is the quality test, and when do reviews pay for themselves?

[Paper, page 17](../../submission/main.pdf#page=17) · [Frozen test](protocol.md) · [Primary estimates](summary.json) · [Scenario data](sensitivity.json) · [Replay](../../scripts/cqa_sensitivity.py)

This analysis followed the four-forum test. It changes no hypotheses, thresholds, inputs or decisions. All results condition on the 584 questions from four forums, fixed histories and frozen model outputs.

## What promotion and bypass changed

| First policy minus second | nDCG@10 points | Paired 95% interval |
|---|---:|---:|
| Promote after always reranking minus no memory | +0.388 | +0.110 to +0.696 |
| Bypass minus always reranking with the same promotion | −0.169 | −0.349 to −0.022 |
| Bypass with promotion minus no memory | +0.219 | −0.143 to +0.579 |

All rows use no gap threshold and 50% recurrence. The first two point differences sum to the third. Each interval comes from its own paired differences, with no adjustment for these descriptive comparisons. The no-memory system always reranks. Bypass reduced the observed gain over that system, leaving the net difference inconclusive. The candidate for H1 remains Librarian with bypass.

The [914-question comparison with MiniLM](../cqa-tokens/summary.json) gave +0.213 [−0.099, +0.522] against the ERM adaptation for the same policy. The [earlier −0.080](../cqa-memory/summary.json) came from the pipeline without the current MiniLM stage. Both estimates use development data only.

## Conditional power for H1

The prespecified tolerance is 0.10 points on a 0–100 scale. H1 requires all three lower limits to exceed −0.10. The ERM interval alone on the new data has half-width 0.434. We asked how often the joint quality criterion would pass under hypothetical true gains and the observed error distribution. This is a post hoc sensitivity analysis. It does not estimate the probability that H1 is true.

1. Reproduce the original 10,000 paired question bootstrap draws within forums. Preserve all 100 histories for each sampled question and equal forum weights. Use the original seed 20261213.
2. Subtract each observed contrast from its bootstrap replicates to obtain a matrix of centered errors. Keep the three errors from each draw together. Their 2.5th percentiles are −0.4644, −0.4411 and −0.4523 points for Proximity, ERM and the mean update.
3. Assume the same true difference *g* against each competitor. For each draw add *g* to each error and add its corresponding lower offset. Count the draw as a pass only if all three resulting lower bounds exceed −0.10.
4. For each draw, the common gain must exceed the largest of the three values of −0.10 minus the error minus the offset. The 80th percentile of those maxima is approximately +0.655 points.

| Assumed common gain, points | 0 | +0.20 | +0.40 | +0.60 | +0.70 | +0.80 |
|---|---:|---:|---:|---:|---:|---:|
| H1 pass rate | 1.03% | 9.75% | 36.69% | 72.13% | 85.36% | 93.91% |

This shift model holds the error distribution and interval offsets fixed. Future forums, different variances, unequal true effects or another recurrence mix could change these rates. A prospective sample size calculation requires additional assumptions. H2 does not enter this H1 sensitivity calculation.

## A fixed memory snapshot

![Net MiniLM savings over repeated sweeps and first positive sweep by recurrence](../../submission/figures/break-even.pdf)

One sweep processes each forum question once. For comparability, counts below are normalized to 1,000 requests per sweep. Initial review uses 1,325,248 MiniLM input tokens once, including unsuccessful selections. With recurrence weight *p*, let *B* be the mean tokens per sweep without memory, *C* with bypass and *R* the one-time review bill. At sweep *k* the cumulative number saved is *k(B − C) − R*. Divide by *kB* for the percentage. The first positive integer sweep must exceed *R / (B − C)*. It does not exist when *B ≤ C*.

| Recurrence | Avoided per sweep | Break-even sweeps | First positive sweep |
|---|---:|---:|---:|
| 0% | 23,095 | 57.38 | 58 |
| 10% | 36,508 | 36.30 | 37 |
| 25% | 56,628 | 23.40 | 24 |
| 50% | 90,161 | 14.70 | 15 |
| 75% | 123,694 | 10.71 | 11 |
| 100% | 157,228 | 8.43 | 9 |

The replay reweights recurring and unfamiliar requests as in Equation 4. It combines mean token counts before computing ratios. Memory size, earlier reviews and the ID cutoff stay fixed. At 0% a similar but unrelated issue can still trigger a bypass. The table makes no claim that these matches improve quality.

At 50%, bypass saves 90,161 current tokens per sweep. Charging reviews to one sweep raises total MiniLM input by 94.49%. The cumulative saving becomes 0.14% after 15 sweeps and 1.83% after 20. These are scenarios for stable, reusable records. Refreshes, generation, E5 processing, latency, energy and billed prices are outside the calculation. No live traffic was measured.

## Reproduction

From the repository root with the standard replay dependencies, run

```sh
python scripts/cqa_holdout.py --check
python scripts/cqa_sensitivity.py --check
```

The [plot script](../../scripts/plot_cqa_sensitivity.py) uses Matplotlib 3.10.1 separately from the NumPy-only replay. Run `python scripts/plot_cqa_sensitivity.py` to rebuild Figure 4. Use `--ru --out PATH` for the translated graphic.
