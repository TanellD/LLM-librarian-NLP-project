# When do multiple requests support the same passage?

I used the same three domains, 100 frozen histories, 50% recurrence and task-averaged nDCG@10 × 100. The 77 development questions occur in three conditions. The 230 other questions only have shortened histories. These are exploratory comparisons on previously examined data.

| Historical requests | Encoder | E5 semantic cache | Closest list merged | Three lists, maximum | Three lists, combined |
|---|---|---:|---:|---:|---:|
| Reworded, 77 | E5 | 19.41 | 19.49 | 15.29 | 15.29 |
| Reworded, 77 | BGE | 24.83 | 23.79 | 22.90 | 22.90 |
| Shortened, 77 | E5 | 18.84 | 19.01 | 19.01 | 19.01 |
| Shortened, 77 | BGE | 23.98 | 23.99 | 24.21 | 24.21 |
| Shortened, 230 | E5 | 15.57 | 15.05 | 15.42 | 15.42 |
| Shortened, 230 | BGE | 19.85 | 19.99 | 19.90 | 19.90 |
| Both, 77 | E5 | 18.68 | 19.10 | 19.01 | 19.16 |
| Both, 77 | BGE | 24.50 | 23.93 | 24.03 | 24.07 |

E5-small-v2 and BGE-large-en-v1.5 each retrieve the current top ten and find the closest historical requests by cosine. Each historical list has ten DIVER-Retriever-4B passages. The E5 semantic cache returns a list only at a best versus second-best margin of at least 0.03, otherwise it keeps current retrieval. In the dual condition each stored issue contributes two separate requests and they can compete for this margin. Only workload construction uses issue IDs.

The closest-list control gives each passage its historical cosine. In the three-list variants each rank r costs 0.01 log2(r), and each historical E5 or BGE top twenty missing the passage costs another 0.005. This proxy for reliability needs extra historical rankings. It hurt on reworded histories relative to the rank-only sum by 1.36 points for E5 and 0.64 for BGE. The maximum and combined variants use identical inputs. The latter computes 0.01 ln(sum(exp(score / 0.01))) over occurrences. Each document keeps the higher of current and historical scores.

Combining evidence changed only 16 of 7,700 E5 and zero BGE top tens on rewordings. With both forms, 4,733 E5 and 5,509 BGE trials had a duplicate passage among the three lists. Rankings changed in 368 and 295 trials. The E5 difference of +0.147 [0.008, 0.364] came from four question-level wins and no losses. BGE gained +0.041 [0.000, 0.105]. Neither beat the semantic cache conclusively. Intervals use 10,000 paired question resamples within domains without multiplicity adjustment.

## Current DIVER-Retriever-4B top twenty

| Earlier requests | Current DIVER | Cache fusion | Combined fusion | Difference vs current, 95% interval |
|---|---:|---:|---:|---:|
| Reworded, 77 | 46.61 | 46.93 | 46.96 | +0.34 [−0.83, 1.57] |
| Shortened, 77 | 46.61 | 45.83 | 45.83 | −0.79 [−2.05, 0.39] |
| Shortened, 230 | 39.56 | 38.12 | 38.13 | −1.43 [−2.14, −0.78] |
| Both, 77 | 46.61 | 45.83 | 45.83 | −0.79 [−2.05, 0.39] |

Both fusion controls use the same E5 margin gate. On a match, each current candidate at rank r receives 1/(60+r) plus 0.1/(60+h) if it occurs at historical rank h in the selected top ten. The cache uses one list and the combined method ranks historical documents by their combined scores. Both call the current retriever on every probe. No inference savings are inferred.

## Replay

Run `python scripts/passage_support.py --check` for [frozen results](support.json). Counts give trials with duplicates, changed top tens versus maximum, and total trials. Within E5 reports, DIVER rows compare combined DIVER fusion against the named method. All other gaps, wins and losses compare the combined small retriever against the named method. The rank_one and rank_three rows isolate rank decay, rank_sum disables agreement penalties and agreement uses the maximum with penalties.
