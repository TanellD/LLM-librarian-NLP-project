# Methodology

## Repeated issues

The project split used seed 20261204. The committed keys define the exact split for this replay. Sample half of each domain without replacement, rounding down, using NumPy default generators with seeds 20261213 through 20261215 in biology, economics, psychology order. A question counts as recurring if the earlier issue was sampled, even if review abstained. This yields 3,800 recurring and 3,900 unfamiliar observations across 77 underlying questions.

## Retrieval and feedback

The [NVIDIA Llama NV-Embed-Reasoning-3B](https://huggingface.co/nvidia/llama-nv-embed-reasoning-3b) baseline embeds the original question and ranks the full domain by dot product. It keeps the first 100 passages after BRIGHT exclusions, breaking ties by corpus order. The charts call this baseline Reasoning-3B. For historical search, DeepSeek V4.1 Flash (`deepseek-v4.1-flash`) proposed an explanation from the abbreviated wording. Both the original and generated variants used [BM25](https://doi.org/10.1561/1500000019) and [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2), fusing each engine's top 100 by [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114) with constant 60. This resembles [HyDE](https://aclanthology.org/2023.acl-long.99/) with the generated explanation also used for lexical retrieval. The generated variant used the explanation alone. Only the first 20 candidates are needed for the bundled experiments.

- Resolved history supplies one positive per issue. Select the smallest SHA-256 digest of the pipe-separated strings feedback, issue key and original passage identifier before remapping IDs. All resolved cache controls permit insertion outside the original top 100. The fixed-margin policy is also tested with insertion disabled.
- Limited review accepts the first listed positive among up to three earlier candidates. In the error simulation a listed passage is accepted with probability one minus false rejection. Other passages are accepted with probability false acceptance. Multiply each probability by the chance all previous candidates were rejected. The residual mass means abstention.
- Automated review accepts the first candidate with at least two Direct votes from the session assistant, GPT-6.1 Sol (`gpt-6.1-sol`) and DeepSeek V4.1 Flash (`deepseek-v4.1-flash`). The API returned these model IDs. They do not independently verify the underlying checkpoints. The assistant checkpoint is unspecified. Context alone does not qualify. No human vote enters aggregation.

## Matching and scoring

Resolved controls use exact text identity, BM25 (k1 = 1.2 and b = 0.75), unigram and bigram TF-IDF cosine, E5-small-v2 cosine, or its best-to-second-best score difference. The two lexical controls remove English stopwords. Tunable thresholds maximize mean nDCG@10 at 50% recurrence on the other two domains. The fixed 0.03 margin is the project?s own rule.

Within each domain compare the full question and all earlier keys by E5-small-v2 cosine similarity, using the query prefix for both texts. Accept the best match if it leads the runner-up by at least 0.03. Keep unresolved keys in the competition. Abstain if the winning key has no accepted evidence. Except in unrestricted resolved comparisons, only an ID already in the Reasoning-3B top 100 can move to first. Preserve the remaining order.

Use binary nDCG@10 × 100 with log base two discount and the ideal ordering for the same positive set. Within each domain and history, weight the means for recurring and unfamiliar questions by the requested share and its complement. Average histories and domains equally. Pair each intervention with the unchanged ranking and bootstrap question contributions within domain 10,000 times with seed 20261213, keeping histories fixed.

The pooled diagnostic adds 45 unlisted pairs accepted as Direct by both external judges from the union of both top tens across changed rankings. Both sides share the expanded labels. The resulting 57.35 versus 58.06 comparison uses a different denominator from official scoring.
