# Experiment index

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
