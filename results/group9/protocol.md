# Nine-task GroupRank confirmation

Frozen before new GroupRank inference. Earlier retriever and Flash results are known.
Exclude biology, economics and psychology from confirmation. Include every remaining
question (1,077) from the nine other tasks. Use original DIVER-Retriever-4B-1020
top 100 and the same GroupRank-7B settings as the 230-question study. Two shuffled
passes, groups of ten, invalid groups contribute zero. Require complete coverage.

Primary test at 50% recurrence follows the previous post_any versus fusion comparison.
Fuse GroupRank with original top 20 using reciprocal ranks (offset 60, weight 0.1
for original). Promote the earlier Flash choice to first only for a match at E5
margin 0.06 and passage in the pool. Use the existing 100 seeded histories per
task and equal weight for recurring and unfamiliar cases within each history,
as in librarian.evaluation.contributions. Also report per-question balancing
as a sensitivity test (clarified during container setup before inference). Average
nDCG@10 equally over tasks. Success requires a positive lower endpoint of the
paired 95% percentile interval from 10,000 within-task question bootstraps, seed
20261213. Histories are fixed. Do not change the rule after seeing results.

Secondary analyses include unfused promotion, top-ten bypass, historical fusion,
exact and semantic reuse, reviewer ablations, recurrence reweighting, invalid
response sensitivity and descriptive twelve-task results. No leaderboard claim.
