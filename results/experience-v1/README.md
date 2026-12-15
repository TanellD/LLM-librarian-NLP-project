# How much evidence does Librarian need?

The [protocol](protocol.md) distinguishes synthetic judgments, archived Flash selections and model responses to presentation changes. Recurrence is 50% unless indicated. All scores use a 0–100 scale.

## Observed evidence on 1,384 BRIGHT questions

| Policy | nDCG@10 | Paired gain [95% interval] | Recall@100 |
|---|---:|---:|---:|
| Reasoning-query DIVER-Retriever-4B | 32.58 | — | 63.68 |
| Use matched earlier top 20 first | 27.85 | −4.73 [−5.40, −4.09] | 63.75 |
| Promote archived Flash choice within top 100 | 33.14 | +0.57 [0.27, 0.87] | 63.68 |
| Allow Flash to inject a missing document | 33.11 | +0.53 [0.21, 0.86] | 63.76 |
| Require Pro agreement on 120 sources, keep Flash elsewhere | 33.09 | +0.51 [0.19, 0.84] | 63.76 |

Flash selected a document on 833 questions. BRIGHT lists 271 selections as positive (32.5%). A missing label does not prove irrelevance. Injection changed candidate membership on just 1.95% of weighted requests. The second opinion changed the injection result by −0.018 points [−0.077, 0.033]. This partial check covers the original 120 sources, not all questions.

## Do additional Flash reviews improve retrieval?

![Paired differences for repeated Flash assessments](../figures/experience-flash.svg)

The [120-source pilot](actual.json) fixes the same ten questions per task at every step. The first assessment uses the archived DIVER order. The other nine change passage order only. The first column uses the most votes, breaking ties by historical DIVER rank. Majority injection abstains until the winner receives at least two votes and more than half of all non-abstentions.

| Reviews | In-pool promotion | Unrestricted injection | Majority injection |
|---:|---:|---:|---:|
| 0 | 34.28 | 34.28 | 34.28 |
| 1 | 34.78 | 34.54 | 34.28 |
| 2 | 34.51 | 34.25 | 34.54 |
| 3 | 34.42 | 34.16 | 34.41 |
| 4 | 34.25 | 33.99 | 34.52 |
| 5 | 34.05 | 33.62 | 34.34 |
| 10 | 34.24 | 33.78 | 33.86 |

Only 41/120 decisions stayed identical across all ten assessments, counting abstention. Across subsequent decisions 69.35% matched the first. The ten-review promotion result differs from S1 by −0.54 [−1.02, −0.11] and from S0 by −0.03 [−0.78, +0.76]. A [single shuffled assessment](order.json) averaged −0.22 against S0, a difference of −0.72 [−1.25, −0.26] versus the original single assessment. The original order came from an earlier run, so ordering and serving conditions are confounded. All intervals are exploratory, paired within tasks and unadjusted for multiple comparisons. The sample and weighting differ from the 1,384-question experiment.

The 1,080 additional reviews used 7,323,613 input and 2,130 output tokens. The peak-rate estimate was $4.40. Reusing the first archived review incurred no new cost. No repeated review saw the benchmark reference or relevance labels.

## Generated answers

On the 70 pilot questions with references, 137 unique two-passage contexts covered every method and depth. DeepSeek V4.1 Flash received only the question and passages. No output reached the 256-token limit. Usage was 277,214 input and 11,868 output tokens ($0.195 at peak rates). Both review and generation costs are estimates, separate from billing receipts.

| Ranking | Token F1 | Paired change from baseline [95% interval] |
|---|---:|---:|
| No memory | 18.20 | — |
| One Flash assessment, in-pool promotion | 18.26 | +0.06 [−0.21, +0.30] |
| Ten assessments, in-pool promotion | 18.10 | −0.10 [−0.39, +0.16] |
| Five assessments, majority injection | 18.09 | −0.11 [−0.40, +0.15] |
| Ten assessments, majority injection | 18.03 | −0.17 [−0.44, +0.07] |

[Generated-answer scores](generated.json) measure reference overlap. Independent correctness and grounding ratings are pending. The local runs/experience-v1/review.html form hides system labels. Use Export ratings to save progress and reload the JSON to resume. After independent assessment run `python scripts/experience_blind.py --ratings path/to/ratings.json` to obtain paired 0–2 means and intervals in runs/experience-v1/judgments.json.

## Learning curves

![Retrieval gains and reranker bypass across review counts](../figures/experience.svg)

| Reviews | 80% target | 80%, correlated | 80%, half coverage | 60% target |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 |
| 2 | +2.30 | +2.52 | +0.56 | +1.25 |
| 3 | +3.18 | +2.61 | +1.22 | +2.21 |
| 4 | +3.28 | +2.62 | +1.85 | +2.43 |
| 5 | +3.41 | +2.64 | +2.34 | +2.68 |
| 10 | +3.50 | +2.76 | +3.28 | +2.98 |

Entries are simulated nDCG@10 changes versus no memory. Majority injection requires at least two votes for a document and more than half of non-abstentions. At S1 this rule necessarily abstains. Single-vote injection at 80% target precision instead gives +2.58. The one-positive oracle gives +3.57. The five-review gain under independent errors turns positive between 20% and 30% on the [exploratory grid](thresholds.json). The model concentrates all correct votes on one document and spreads errors over up to three others. Shared errors can create false consensus. These assumptions make the curve unsuitable for predicting real users directly.

The [CSV](curves.csv) includes six recurrence rates for every policy. They are mixtures of the same recurring and unfamiliar histories. The [full results](summary.json) contain per-task scores, precision counts, MRR@10, hits, recall, changes and routing. The 12-task arm uses one fixed reasoning-query retrieval list per current question. Promotion, injection and majority operate on that list. “Route” on this arm is eligibility only. No 32B reranking was run for the simulation.

## Reranking and downstream evidence

With the existing 77-question DIVER-GroupRank-7B replay, routing when Flash supplied a usable choice bypassed 39.66% of reranker calls. nDCG@10 changed from 46.70 to 47.45 (+0.76, interval −1.71 to +3.18). This does not establish non-inferiority. The rule uses current original-query retrieval without reranking on bypass and injects the historical choice first. Always using that original-query retriever scored 46.50 in the [pipeline comparison](../pipeline-v1/README.md). A five-vote simulation at 80% precision bypassed 34.96% and scored 53.63. Bypass rates exclude the offline cost of obtaining feedback. If a review costs C and reranking costs R, an issue with k paid reviews needs more than kC/R successful skips to recover its review expense.

For the first simulation seed, 4,976 unique ordered lists produced 4,678 two-passage inputs, of which 3,168 have references. On 749 questions from seven tasks the [extractive control](extractive.json) changed token F1 by −0.002 [−0.113, 0.108] with observed Flash promotion and +0.154 [0.069, 0.246] with five simulated 80% majority votes. Each arm uses the same sentence selection algorithm as the [pipeline study](../pipeline-v1/README.md). These lexical metrics leave generated correctness and grounding unresolved.

The [bypass controls](bypass.json) scored 47.16 with the same skip decisions and no promotion, and 46.59 for random skips at the same task-wise rates. The full routing policy helped 18.02% and hurt 11.62% of requests. Its differences from both controls have intervals spanning zero.

## Replay and dataset access

Run from the repository root with the pinned NumPy dependency.

```sh
python scripts/experience.py --check
python scripts/experience_threshold.py --check
python scripts/experience_bypass.py --check
python scripts/experience_actual.py --check
python scripts/experience_order.py --check
python scripts/experience_answers.py --check
```

With PyArrow and verified BRIGHT parquet files in runs/bright12, regenerate the local artifacts.

```sh
python scripts/experience_exclusions.py
python scripts/experience.py --materialize --check
python scripts/experience_reader.py --build --check
python scripts/experience_export.py
python scripts/experience_actual.py
python scripts/experience_actual_reader.py
```

The materialized database in runs/experience-v1/snapshots.sqlite stores seed zero. The other 19 simulation seeds enter the aggregate only. Historical source rows use the shortened question's DIVER-Retriever-4B-1020 top 20. The votes table stores a sequence of historical document row indices or nulls per arm, source and scenario. Document indices are task-local, zero-based rows of the pinned BRIGHT parquet files. An empty source means no confident match. The selected field names the proposed document before exclusion and membership checks. Only the group arm has a reranker to bypass.

```sql
SELECT q, question, recurring, source, reviews, method, docs
FROM dataset
WHERE arm='reasoning' AND history=0
  AND ((scenario='static' AND method='base')
    OR (scenario='p80' AND method='majority'))
ORDER BY q, reviews;
```

Use example.jsonl for a single history with baseline, real promotion and six majority snapshots. rankings.jsonl has deduplicated ordered candidate lists. reader_inputs.jsonl has the deduplicated questions and passage text with no gold labels. These local files stay outside Git. Regenerate after changing the protocol. Distinct sets alone cannot identify interchangeable order-sensitive reranker calls.
