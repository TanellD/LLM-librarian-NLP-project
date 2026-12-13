# Methodology

## Repeated issues

The project split used seed 20261204. The committed keys define the exact split for this replay. Sample half of each domain without replacement, rounding down, using NumPy default generators with seeds 20261213 through 20261215 in biology, economics, psychology order. A question counts as recurring if the earlier issue was sampled, even if review abstained. This yields 3,800 recurring and 3,900 unfamiliar observations across 77 underlying questions.

## Retrieval and feedback

The [NVIDIA encoder](https://huggingface.co/nvidia/llama-nv-embed-reasoning-3b) produced the later top 100 in each full domain after exclusions. For historical search, DeepSeek V4.1 Flash proposed an explanation from the abbreviated wording. Both the original and generated variants used BM25 and E5-small-v2, fusing each engine's top 100 by reciprocal rank fusion with constant 60. The generated variant used the explanation alone. Only the first 20 candidates are needed for the bundled experiments.

- Resolved history supplies one positive per issue. Select the smallest SHA-256 digest of the pipe-separated strings feedback, issue key and original passage identifier before remapping IDs. All resolved cache controls permit insertion outside the original top 100. The fixed-margin policy is also tested with insertion disabled.
- Limited review accepts the first listed positive among up to three earlier candidates. In the error simulation a listed passage is accepted with probability one minus false rejection. Other passages are accepted with probability false acceptance. Multiply each probability by the chance all previous candidates were rejected. The residual mass means abstention.
- Automated review accepts the first candidate with at least two Direct votes from the assistant, GPT-6.1 Sol and DeepSeek V4.1 Flash. Context alone does not qualify. No human vote enters aggregation.

## Matching and scoring

Within each domain compare the full question and all earlier keys by E5 cosine. Accept the best match if it leads the runner-up by at least 0.03. Keep unresolved keys in the competition. Abstain if the winning key has no accepted evidence. Except in unrestricted resolved comparisons, only an ID already in the NVIDIA top 100 can move to first. Preserve the remaining order.

Use binary nDCG@10 × 100 with log base two discount and the ideal ordering for the same positive set. Within each domain and history, weight the means for recurring and unfamiliar questions by the requested share and its complement. Average histories and domains equally. Pair each intervention with the unchanged ranking and bootstrap question contributions within domain 10,000 times with seed 20261213, keeping histories fixed.

The pooled diagnostic adds 45 unlisted pairs accepted as Direct by both external judges from the union of both top tens across changed rankings. Both sides share the expanded labels. The resulting 57.35 versus 58.06 comparison uses a different denominator from official scoring.
