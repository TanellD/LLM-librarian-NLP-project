# Can Librarian predict whether to reuse a ranking?

The main test uses BGE-large-en-v1.5 on shortened requests because this arm produced the largest losses in the [previous analysis](../dense-history-v1/README.md). These questions have already informed that choice. The comparisons are exploratory.

## Results

All rows use the published DIVER-Retriever-4B reasoning-query top 100. Scores are task means of nDCG@10 multiplied by 100, over 100 histories and 50% recurrence. The first four rows use the same 230 previously reserved questions. Only the DIVER historical row uses complete historical questions. The final row transfers the BM25 rule to 1,077 questions across the nine remaining tasks.

| Historical ranking | No reuse | Fuse on match | Protect rank one | Random | Learned | Perfect selection |
|---|---:|---:|---:|---:|---:|---:|
| BGE, short | 40.50 | 38.25 | 39.74 | 40.35 | 40.42 | 40.92 |
| E5, short | 40.50 | 39.47 | 40.22 | 40.45 | 40.49 | 41.00 |
| BM25, short | 40.50 | 39.78 | 40.31 | 40.39 | 40.34 | 41.07 |
| DIVER, full | 40.50 | 41.51 | 41.13 | 41.30 | 41.00 | 41.99 |
| BM25, short, nine other tasks | 29.66 | 29.11 | 29.62 | 29.62 | 29.65 | 30.09 |

For BGE the learned rule changed 3.16% of rankings versus 43.09% under unconditional fusion after matching. It recovered 2.17 points [1.46, 2.94] versus that policy. Its difference against random reuse was +0.066 [−0.085, +0.188]. The difference against no reuse was −0.084 [−0.235, +0.032]. No predictive advantage was established. For full-question DIVER, the learned policy lost 0.51 points [−0.92, −0.16] versus unconditional fusion. Across the nine other tasks the learned BM25 policy was −0.002 [−0.047, +0.041] relative to no reuse.

## Design

Fit a separate ridge regression for each historical retriever on the original 77 development issues from biology, economics and psychology. Construct 100 histories within each split using the existing deterministic procedure. Only training events in which a matched historical list changes the top ten enter the fit. The target is the signed change in nDCG@10 after [weighted reciprocal rank fusion](../history20-v1/README.md). Each event receives weight 1/100. The model has an unpenalized intercept and a fixed squared coefficient penalty of 10 on training-standardized features.

Inputs are E5 match similarity, historical overlap with the current top ten and top hundred, presence of the historical first result in the current top ten, preservation of first place, number of changed top-ten positions and number of new top-ten documents. Predict before reading evaluation labels. Accept only strictly positive predicted gains. No inference service is called. The current ranking is required, so this policy cannot save the original retrieval call.

The random control analytically averages a uniform subset of the eligible changes with exactly the same count in each task and history. Balanced weighting of familiar and unfamiliar cases can produce small differences in weighted percentages. Protect rank one accepts every eligible change preserving the top result. Perfect selection accepts only observed positive changes using evaluation labels and gives an upper bound for choosing between the two specific rankings. It cannot be deployed. All intervals are question-paired bootstrap intervals conditional on the fitted models and fixed histories, without adjustment for multiple comparisons.

Run `python scripts/reuse_gate.py --check` to refit from the frozen inputs and verify [summary.json](summary.json).
