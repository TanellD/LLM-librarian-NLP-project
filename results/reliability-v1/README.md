# Can automatic feedback be trusted?

The [initial plan](../../docs/feedback-reliability.md) tests the same 77 synthetic earlier requests and 230 title histories used in the previous experiments. All five comparisons use the same 0.03 margin and 50% recurrence weighting. Each change below is in nDCG@10 points relative to the unmodified later ranking. Paired intervals resample issues within domains over 10,000 draws. No question is a new holdout. The intervals are exploratory and unadjusted for multiple comparisons.

## Rechecking one accepted passage

On development, the historical reviewer accepts the first of three passages with at least two Direct votes. In the title study, it takes the highest positive MiniLM logit among the title's three E5 results. The primary intervention compares the accepted passage with the current leader using [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) on the full incoming question. To move to first place, the passage must be in the top 100 and score strictly above zero and the leader. Its score is a ranking signal. It has no calibrated probability interpretation.

| Later ranking | Original automatic change | Rechecked change [95% interval] | Changed traffic | Better / worse questions |
|---|---:|---:|---:|---:|
| NVIDIA Reasoning-3B, 77 | −0.96 | −0.06 [−1.21, +1.22] | 4.89% | 3 / 3 |
| DIVER 4B, 77 | +0.47 | +0.69 [0.00, +2.07] | 3.31% | 2 / 0 |
| DIVER 4B + GroupRank 7B, 77 | −0.07 | +0.20 [−0.39, +0.88] | 4.30% | 4 / 1 |
| E5-small-v2, 230 | +0.04 | +0.06 [−0.02, +0.17] | 5.88% | 2 / 1 |
| DIVER 4B, 230 | −0.76 | −0.51 [−0.89, −0.18] | 7.58% | 2 / 16 |

The estimated change from adding the verifier is positive in each row, but every paired interval for that incremental change includes zero. A follow-up control randomly retains the same expected share of original changes per domain. The verifier has no clear advantage over that control. DIVER's development gain comes from only two questions. On title histories the verified DIVER policy still hurts retrieval.

Among all 231 historical candidates, 18 of 44 unanimous Direct passages and 10 of 27 two-vote Direct passages are official positives. Unlisted passages may still help users. Requiring unanimity yielded changes of −0.77, +0.38 and −0.16 on the three development rankings. Requiring majority support and presence in the historical unexpanded top 20 yielded −0.35, +0.24 and +0.14.

## How much can a better filter recover?

After the primary experiment, I computed two label-dependent upper bounds. A perfect veto rejects every harmful promotion of the already accepted document. Perfect selection chooses the best of the three historical documents or abstains. Both use the current question's labels after matching. Neither is deployable.

| Ranking | Perfect veto | Perfect selection |
|---|---:|---:|
| Reasoning-3B, 77 | +1.01 | +2.65 |
| DIVER 4B, 77 | +1.53 | +3.11 |
| DIVER + GroupRank, 77 | +0.70 | +2.62 |
| E5, 230 | +0.11 | +1.21 |
| DIVER 4B, 230 | +0.21 | +0.95 |

On DIVER's title workload, even perfect selection among these three candidates cannot add a full point under the tested promotion and matching rules. Larger improvements require changes to candidate retrieval, history content, matching or the ranking action itself.

## Keeping three candidates until the question returns

This exploratory extension uses no votes. It scores the historical top three within the current top 100 and promotes the highest-scoring alternative only if it clears the same threshold. One control considers the current top four on every request. The second uses the same matches and number of distinct alternatives as historical selection, choosing candidates from rank two onward. Only the former is entirely history-free. Equal numbers of passages need not imply equal token costs.

| Ranking | Historical selection | Current top four | Same requests and candidate count |
|---|---:|---:|---:|
| Reasoning-3B, 77 | −0.33 | −1.50 | −0.49 |
| DIVER 4B, 77 | +0.40 | −1.11 | −0.14 |
| DIVER + GroupRank, 77 | +0.27 | −0.76 | −0.36 |
| E5, 230 | +0.65 | −0.04 | 0.00 |
| DIVER 4B, 230 | −0.33 | −0.65 | −0.14 |

E5-small-v2 rose from 6.17 to 6.82 [+0.13, +1.38 for the gain]. Eight questions improved and one worsened. Relative to the original automatic choice, the gain was +0.61 [+0.09, +1.33]. Relative to reranking the current top four it was +0.70 [+0.14, +1.44]. Relative to the same-request control it was +0.65 [+0.13, +1.38]. On the same 230 questions DIVER fell from 39.54 to 39.20, with seven questions improving and 21 worsening. The E5 result needs fresh replication. A strong next test would collect better historical candidates independently of the later query and measure how often their best possible promotion beats the current leader.

## Reproduction

Run `python scripts/score_reliability.py --check` from the repository root with the standard NumPy requirements. The [summary](summary.json) records all paired contrasts, per-domain changes and official positive shares among actual promotions. Evaluation files freeze title matches, rankings, candidates and positives. Development files join to the existing replay and DIVER results. Scores are indexed by domain-local document row. The optional `scripts/reliability_inputs.py` runs local CPU inference using the original study, E5, MiniLM and DIVER caches. It fills missing scores in place. Use an empty output directory for fresh inference. It truncates query and passage pairs to 512 tokens with the tokenizer's longest-first rule. Only passage IDs in the current pool are eligible and unlisted passages receive zero gain.
