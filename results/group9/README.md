# Does reviewed evidence improve DIVER-GroupRank-7B on nine additional tasks?

The [primary test](protocol.md) was inconclusive. At 50% simulated recurrence,
promotion gained 0.285 nDCG@10 points over fusion, with a paired 95% interval
of [−0.027, +0.602]. Seven of nine tasks improved. Removing all 29 questions
with any invalid group response yielded +0.235 [−0.085, +0.555]. Balancing
recurrence within each question instead of each history yielded +0.285
[−0.026, +0.597].

## Study design

The nine tasks contain 1,077 questions without prior GroupRank results. Earlier
retriever scores and Flash selections were known. The descriptive 12-task analysis
adds the 307 questions from biology, economics and psychology, rebuilding histories
across each complete task. It includes questions used in development.

Each question uses the original DIVER-Retriever-4B-1020 top 100, two shuffled
passes of DIVER-GroupRank-7B in groups of ten, and reciprocal rank fusion with
the raw top 20 (offset 60, weights 1 and 0.1). The stored DeepSeek V4.1 Flash
selection comes from the earlier shortened question's DIVER top 20.
E5-small-v2 matches require a cosine margin of 0.06. The primary policy moves
the selection to first if it is in the current pool. Scores are equally weighted
across tasks. Each task uses 100 fixed histories. Recurrence rates reweight
those histories. The paired bootstrap resamples questions within tasks.

| Method at 50% recurrence | Nine new tasks | All twelve |
|---|---:|---:|
| Raw retrieval | 29.03 | 32.09 |
| GroupRank alone | 30.75 | 33.50 |
| GroupRank with promotion | 31.06 | 34.07 |
| GroupRank with fusion | 31.55 | 34.89 |
| Fusion with semantic cache of earlier top 20 in pool | 27.32 | 29.88 |
| Fusion with earlier reciprocal ranks | 31.15 | 34.57 |
| Fusion with MiniLM selection | 31.12 | 34.32 |
| Fusion with Flash and literal prefix matching | 31.78 | 35.28 |
| Fusion with Flash and semantic matching (primary) | 31.83 | 35.32 |
| Fusion with Flash and raw top-ten restriction (exploratory) | 31.98 | 35.45 |

Whole-string caching never hits because the earlier request is shortened.
Literal prefix matching can reconstruct many of these synthetic pairs. The
primary method gained only +0.049 [−0.097, +0.191] over that control. Against
MiniLM the difference was +0.709 [+0.386, +1.037]. These are nominal intervals.
The primary policy gained +0.746 on four additional Stack Exchange tasks and
−0.083 on five coding and math tasks in an exploratory breakdown.

## Selective promotion and efficiency

The strongest exploratory rule retained both passes and promoted the reviewed
passage after fusion only when it also appeared in the original raw top ten.
Its gain was +0.433 [+0.133, +0.739] on the nine tasks. A simultaneous interval
across 17 alternatives against the same fused baseline was [+0.009, +0.856].
This uses 50,000 paired bootstrap draws and the 95th percentile of the largest
absolute centered change divided by its bootstrap standard deviation. The family
was defined after inspection and covers only the 17 alternatives at 50% recurrence.
It does not correct for the broader research program. Excluding affected questions
gave +0.381 [+0.085, +0.680] nominally. Omitting each task in turn gave gains
between +0.336 and +0.520. Independent confirmation remains necessary.

The [secondary top-three bypass](efficiency-plan.md) saved 10.51% of calls
in replay and changed nDCG@10 by +0.108 [−0.300, +0.510]. It missed the 20%
call-reduction target. The top-ten bypass saved 14.87% with a change of −0.195
[−0.657, +0.265] when delegated queries retained promotion after fusion.
Skipping the second pass unconditionally cost 2.40 points without promotion.
These estimates exclude offline review and retrieval. The actual run scored
all candidates to enable paired comparisons.

These are retrieval experiments on simulated histories. They do not establish
an answer-quality gain, a win over the full DIVER-v3 system or a BRIGHT record.

## Reproduction

Run `python scripts/group9.py --check` from the repository root using the pinned
NumPy version. [Summary](summary.json) includes all recurrence rates, task means,
comparisons and sensitivities. [Candidate IDs](candidates.json) and the
[group scores](record.json) are sufficient with the repository's earlier caches.
The recorded model produced 31 invalid responses in 21,540 groups. These assigned
zero on the affected pass, following the existing protocol.

To regenerate inference inputs with local BRIGHT and DIVER files, run
`python scripts/group9_prepare.py`. Unpack the base64 and zlib JSON bundle
into its three files in an isolated directory. Run `python3 worker.py` with
PyArrow, vllm/vllm-openai:v0.10.2 and a continue.flag file. The worker checks
the pilot error count before advancing. Put group.json in runs/group9 and run
`python scripts/group9.py --import-run` in a separate checkout to regenerate
the results. Generation can vary. The archived replay is deterministic.

Timed inference took 5,439 seconds. The temporary H200 ran for about 100 minutes
including setup, download and verification at $5.29 per hour plus 70 GB temporary
disk, approximately $8.83 total. No additional reviewer calls were made.
