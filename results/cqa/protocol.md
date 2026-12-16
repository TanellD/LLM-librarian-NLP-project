# Frozen external transfer test on CQADupStack

Before calculating retrieval scores I checked the public BEIR split structure,
ID ranges and coverage. Query IDs do not share targets. Use every query with
two or more lower-ID linked targets in Android, GIS, Mathematica, Programmers,
TeX, Unix, Webmasters and WordPress (914 queries). The second-lowest linked
ID is the historical request. Use its title only. Exclude every historical
request from the searchable corpus. For each request restrict retrieval to
lower post IDs. This approximates order, not dates of duplicate annotations.
The later probe is the original BEIR query text. Score against its remaining
lower-ID linked documents. No synthetic rewrites. The triplet selection uses
labels and favors frequently duplicated issues. This is a derived task.

Use full-forum BM25 statistics on remaining title plus body, k1=1.2 and b=.75,
stable corpus-order ties. Restrict output by ID. Rerank the top 100 for each
probe by E5-small-v2 query-to-passage cosine on titles, then fuse with BM25
top 20 using the existing 1 and 0.1 weighting and offset 60. This CPU test
assesses policy transfer, not DIVER replication.

Primary comparison at 50% recurrence is selective promotion minus that fused
ranking. Use a local MS MARCO MiniLM-L6-v2 cross-encoder to review each
historical BM25 top 20 (title plus body, 192 tokens). Store its highest scoring
passage when its logit exceeds zero. This is automatic feedback with no labels.
Match by E5 query-to-query cosine with margin 0.06. Require two available
keys. Promote after fusion only if the selected document is in the later raw
BM25 top ten. Generate 100 half-sample histories per forum, seeds 20261213
plus zero-based index in the order above. Hide keys newer than the probe.
Use the previous equal-task nDCG@10 measure and paired within-forum question
bootstrap, 10,000 draws, seed 20261213. Success requires a positive lower 95%
endpoint. Treat histories as fixed. No selection or model training on outcomes.

Secondary controls include unrestricted in-pool promotion, a first-result
cache, exact title matching, nearest without a margin, and label-assisted
feedback. For the last, use the first historical top-20 document also linked
to the later probe. This is a diagnostic using evaluation labels and cannot
establish deployed performance. Check alternative recurrence weights and
separate matcher errors from review errors.
