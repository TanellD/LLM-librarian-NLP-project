# Which historical passages should Librarian keep?

The [experiment plan](../../docs/librarian-sequence.md) orders four exploratory comparisons. All use previously examined questions, 100 fixed histories per domain, a 0.03 E5 matching margin and 50% recurrence. Scores below are changes in nDCG@10 points from each later ranking without memory. Intervals resample questions within domains, keeping their histories paired, using 10,000 draws. They exclude uncertainty from model sampling and are unadjusted for multiple comparisons.

## 1. Diversify the historical search

Alternate the two lists, skipping duplicates. On 77 development questions, each list uses the existing BM25 and E5 hybrid search. The first uses the generated explanation, the second the original abbreviated request. For 230 title histories, the first list uses E5-small-v2 and the second uses title BM25 with k1 = 1.2 and b = 0.75. No new explanation was generated for the title study. The first three E5 results matched the earlier cache for all 230 questions.

| Histories with a listed positive | First three | Mixed three | First six | Mixed six |
|---|---:|---:|---:|---:|
| Abbreviated requests, 77 | 33 | 32 | 36 | 36 |
| Titles, 230 | 27 | 22 | 34 | 36 |

Mixing also reduced the total number of listed positives at depth six from 68 to 56 and from 58 to 54, respectively. The two extra covered title histories did not increase the potential gain. With perfect hindsight, the maximum title-based DIVER gain fell from +1.49 to +1.35. These bounds use labels only for evaluation and allow abstention.

## 2. Delay selection until the full question arrives

Store up to six historical candidates. A candidate must occur in the current top 100, score above zero and beat the leader with [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a). Promote only the highest-scoring eligible challenger. The current-ranking control uses ranks two onward on the same requests with exactly the same number of alternatives. Its eligibility still depends on history.

| Later ranking | First three | First six | Mixed six [95% interval] | Current control |
|---|---:|---:|---:|---:|
| NVIDIA Reasoning-3B, 77 | −0.33 | −0.49 | −0.56 [−1.80, +0.79] | −0.76 |
| DIVER 4B, 77 | +0.40 | +0.41 | +0.40 [−0.51, +1.95] | −0.38 |
| DIVER 4B + GroupRank 7B, 77 | +0.27 | +0.23 | +0.17 [−0.66, +1.11] | −0.42 |
| E5-small-v2, 230 | +0.65 | +0.62 | +0.76 [+0.17, +1.52] | +0.01 |
| DIVER 4B, 230 | −0.33 | −0.32 | −0.67 [−1.24, −0.04] | −0.31 |

On titles, E5 improved on nine questions and worsened on three. Its advantage over the current control is +0.75 [+0.16, +1.51]. Its advantage over three E5 candidates is +0.10 [−0.07, +0.41]. DIVER improved on six questions and worsened on 31. For DIVER the mixed policy lost 0.34 points relative to three E5 candidates [−0.63, −0.10].

## 3. Compare against the current leader with GroupRank

The [frozen GroupRank-7B records](../diver-v1/group-records.json) cover only the 77 DIVER encoder pools. Each document was scored twice in shuffled groups of ten. Compare the sum of its two scores with the leader's sum and retain the leader on ties. This uses the same frozen context-dependent scores as the earlier reranking experiment. It provides no measurement of live pairwise inference or cost savings.

- Choosing the best mixed challenger by GroupRank gave +1.00 [−0.58, +2.98]. Nine questions improved and seven worsened.
- Choosing among the same number of current alternatives gave +0.27. The paired advantage of memory was +0.73 [−0.81, +2.65].
- The paired advantage of GroupRank over MiniLM for mixed candidates was +0.60 [−0.55, +1.86].
- Vetoing MiniLM promotions unless GroupRank also preferred the challenger yielded +0.61 [−0.22, +2.05].

## 4. Intervene only when the leader looks weak

Require the leader's MiniLM logit to be nonpositive before comparing alternatives. This is an uncalibrated uncertainty proxy. Changes with MiniLM became −0.76, −0.14, +0.08, +0.65 and −0.62 in table order. No paired comparison against random thinning at the same expected within-domain promotion rate excluded zero.

For the GroupRank verifier on DIVER, the gate reduced the fraction of requests requiring challenger comparisons from 36.00% to 26.73%. The actual promotion share fell from 14.25% to 8.47%. The gain fell to +0.52 [−0.53, +1.70]. Its difference from random thinning was −0.07 [−1.06, +0.70]. These simulated request shares exclude the cost of scoring the leader and constructing the history.

## Replay

Run `python scripts/score_sequence.py --check` from the repository root after installing the standard requirements. Use `--stage 1` through `--stage 4` without `--check` to inspect cumulative results. [summary.json](summary.json) contains the full estimates. The three-candidate results are checked against the [earlier replay](../reliability-v1/README.md).

Optional CPU inference requires the excluded local caches. Run `scripts/sequence_search.py` to build title rankings, then `scripts/sequence_verify.py` to score additional question and passage pairs using the same 512-token truncation rule. Search files contain domain-local row numbers. Verifier files supply only logits absent from the earlier replay. No new API or GPU spend was required.
