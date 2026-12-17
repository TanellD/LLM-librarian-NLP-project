# Experiment index

The [primary paper](../submission/main.pdf) ends with possible extensions on page 19. The [study designs below](#possible-extensions) describe what to test next. Two [completed exploratory comparisons](../results/paired-controls/README.md) use archived rankings and provide starting points for independent replication.

Page 13 compares Librarian with [Proximity lookup and an ERM key update](../results/cqa-memory/README.md) on the same 914 forum questions. Page 15 tests [MiniLM token use](../results/cqa-tokens/README.md) on the same requests, charging for historical reviews separately. Both extensions use previously examined data and are exploratory.

Page 16 reports the [prespecified test on 584 questions from four additional forums](../results/cqa-holdout/README.md). The first 914 questions informed the choice of the policy and the non-inferiority tolerance. The new estimates and intervals use only the four additional forums. The two endpoints cover nDCG@10 against three alternative policies and current MiniLM tokens against the same promotion rule with reranking on every request. Page 17 adds a [conditional power calculation and a break-even analysis](../results/cqa-holdout/sensitivity.md) using the same frozen model scores.

## Earlier experiments

All six groups share [one runner](../scripts/reproduce_results.py) and [one implementation](../src/librarian/study.py). Each row below names a key in [the results](../results/summary.json).

| Group | Question | Conditions |
|---|---|---|
| baselines | How well do other caches match supplied resolutions? | Exact, TF-IDF, BM25, cosine, calibrated margin |
| memory | What does historical knowledge buy? | Supplied positive with and without insertion, three simulated checks |
| feedback | What if review makes errors? | Eight fixed probability pairs |
| recurrence | What if fewer issues return? | Six recurrence weights from zero to one |
| automated | Can an AI panel replace label-guided acceptance? | Official and expanded labels |
| ablations | Does the search wording or review budget matter? | Original wording, first unchecked result, ten generated-search checks |

The unchanged baseline is stored alongside each comparison. Compare gains within a scoring condition. The baseline changes with the traffic distribution and the label set.

## Possible extensions

These are proposed follow-ups. Some build on existing pilots. For each study, specify one primary comparison before looking at new outcomes, keep the same questions and histories on both sides, and report paired changes in nDCG@10 in points with 95% intervals. Use fresh issues to confirm a policy chosen on existing data. State which tests share a multiple-comparison correction.

### 1. How does memory size affect recognition?

[Figure 3](../submission/main.pdf#page=14) varies the weight of recurring requests while holding memory fixed. To vary memory size at 50% recurrence, retain the same probes and pin the correct earlier entry for repeats. Exclude it for new issues. Add progressively larger, nested samples of other eligible entries from the same task. Target 10%, 25%, 50%, 75% and 90% of the eligible pool. Keep at least two distinct entries, respect the forum ID cutoff and report any exclusions and actual counts.

Freeze past selections and current rankings. Measure repeat recognition, promotions from other issues, lookup latency and storage. Compare randomly added entries with equally many close alternatives to test whether confusing neighbors drive the effect.

### 2. Can several phrasings of one past question improve retrieval?

**Proposed, not yet run.** The [paraphrase study](../results/paraphrase-check/README.md) replaced one memory key with another. Test whether keeping several keys together helps Librarian recognize repeats without increasing false matches.

- Compare the original historical request alone, one paraphrase alone, and the original plus one or three paraphrases. Generate variants only from the historical request, without access to the later question, documents or relevance labels.
- Link every variant to the same memory entry, including the same selected passage or abstention. Keep the histories, current rankings and raw top-ten rule fixed.
- Score each entry by its highest E5 cosine similarity across variants. Apply the 0.06 margin to the two best **distinct entries** so two phrasings of the same question cannot block each other.
- Compare the original plus three variants against the original alone at 50% simulated recurrence. Report the paired change in nDCG@10 with a 95% interval, repeat recognition, promotions from unrelated questions, and the added storage, generation cost and lookup time.

### 3. Can the system detect a change in one essential condition?

Create matched pairs that change just one condition, such as a software version, a negation or administrator privileges. Have independent reviewers verify that the required answer changes. Pair these with genuine paraphrases that preserve the answer. Under each matching rule, measure how often the system recognizes genuine repeats, promotes an incompatible passage or displaces a relevant first result. A different issue ID alone does not establish that a passage is wrong.

### 4. Which stage is sensitive to wording?

The [existing comparison](../results/paraphrase-check/README.md) changes historical retrieval and review together. Use the same historical retriever, reviewer, current ranking and histories throughout. Cross the original and rewritten wording at three stages, giving eight conditions.

| Stage varied | Change | Keep fixed for this contrast |
|---|---|---|
| Memory lookup | Text used as the key | Selected passage or abstention |
| Earlier retrieval | Text used to retrieve the 20 candidates | Key and wording shown to the reviewer |
| Passage selection | Text shown to the reviewer | Key, candidate IDs and order |

Compare pairs differing at one stage. Record whether a relevant candidate is present, what the reviewer selects and whether the final ranking improves. Generate rewrites from the earlier request alone and check that essential constraints survive.

### 5. How much do a few questions matter?

In the [forum case archive](../results/cqa/README.md#error-analysis), 26 of 914 issues changed score at least once under the fixed rule. Recompute the mean after omitting each probe in turn, with histories fixed. As a sensitivity analysis, omit the largest one, three and five gains, then the largest one, three and five losses separately. Show both directions. In a separate simulation, vary issue popularity independently of observed gains while keeping overall recurrence and forum weights fixed.

### 6. When should an entry expire?

Replay dated queries against the document version available at each date. Compare indefinite retention, fixed expiry, age-based downweighting, rechecking before use and replacement after a verified update. Judge correctness as of the request date. Report outdated promotions, missed useful repeats and the cost of rechecking. Forum ID order alone cannot establish when advice became obsolete.

### 7. Which matches should trigger promotion?

Compare no margin with gaps of 0.01 through 0.06 in steps of 0.01, then 0.08 and 0.10. Compare the gap between the best two entries with an absolute similarity threshold and a combination of the two. Keep raw top-ten eligibility fixed. Plot gain, fraction of rankings changed and cross-issue promotions. Select a threshold on development data, freeze it and evaluate it on new issues. Repeat the [first-hit and MiniLM comparison](../results/paired-controls/README.md#review-and-matching-on-cqadupstack) under each frozen rule.

### 8. Does presentation order change the review?

The [earlier pilot](../results/review-controls-v1/README.md) ran the first review before the shuffled reviews. Randomly interleave identical repeats and shuffled lists in the same time window with a fixed model version and prompt. Compare agreement on the selected document or abstention. In separate arms vary the instruction or sampling temperature where supported. Compare a single decision, a majority of three and unanimous acceptance on ranking quality, abstention and review cost.

### 9. Do users receive better answers?

Generate answers from the same questions with memory off, a fixed margin and no margin. Hold generator, prompt and context budget constant. Randomize output order and hide system identity. Have independent judges assess correctness, completeness, support in the passages and unsupported claims. Report wins, ties, losses and agreement. Show results across all requests and separately where rankings changed. A ranking gain alone cannot establish answer quality.

### 10. Does skipping reranking reduce the cost per solved issue?

On time-stamped traffic, compare always reranking with skipping both passes when a selected passage is in the raw top ten. Keep top-ten promotion identical in both arms, as in the [isolated replay](../results/paired-controls/README.md#reranking-on-bright). Define successful resolution and the acceptable quality loss before testing. Measure wall-clock median and 95th-percentile latency, actual calls, tokens and billed cost including review, retrieval and storage. Report cost per resolved issue and gains and losses per 1,000 requests.

### Uncertainty across the proposed studies

- Redraw histories with independent seeds and compare estimates using 50, 100, 200, 500 and 1,000 histories. Keep history draws paired across methods. Repeating one question in more histories does not increase the number of independent questions.
- Report the paper's question-level bootstrap alongside a sensitivity analysis that resamples tasks or forums first and questions within them second. Retain all observations of a question together. Show leave-one-domain-out results because the number of domains is small.
- Keep replay estimates, new model calls and live measurements separate. Report the eligible sample, denominators and baseline for each comparison.
