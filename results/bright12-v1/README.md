# Recurring questions on all twelve BRIGHT tasks

At 50% recurrence, DIVER scored **32.58** and DIVER + automatic Librarian scored **32.12**. The mean paired change was −0.46 nDCG@10 points [−0.65, −0.27]. The automatic method improved 20 questions, hurt 137 and left 1,227 unchanged in average nDCG@10 across histories. Simulated review using official labels reached 33.06 (+0.48 [0.31, 0.67]).

| Task | Questions | DIVER | DIVER + Librarian | Change |
|---|---:|---:|---:|---:|
| Biology | 103 | 53.58 | 52.45 | −1.12 |
| Earth science | 116 | 56.66 | 55.22 | −1.44 |
| Economics | 103 | 29.37 | 28.36 | −1.01 |
| Psychology | 101 | 41.08 | 40.90 | −0.18 |
| Robotics | 101 | 21.54 | 21.07 | −0.47 |
| Stack Overflow | 117 | 28.32 | 28.10 | −0.23 |
| Sustainable living | 108 | 25.97 | 25.13 | −0.84 |
| LeetCode | 142 | 33.50 | 33.81 | +0.31 |
| Pony | 112 | 12.11 | 12.11 | −0.01 |
| AoPS | 111 | 9.55 | 9.40 | −0.15 |
| TheoremQA questions | 194 | 39.35 | 38.97 | −0.38 |
| TheoremQA theorems | 76 | 39.91 | 39.89 | −0.02 |
| **Equal task mean** | **1,384** | **32.58** | **32.12** | **−0.46** |

Changes use unrounded scores. Intervals resample questions within tasks 10,000 times with history observations kept together. LeetCode's positive estimate has interval [−0.50, +1.25]. This exploratory test reuses some previously examined questions.

## What the comparison measures

Both arms start with the same [SituatedEmbedding DIVER-Retriever-4B top 100](https://huggingface.co/datasets/SituatedEmbedding/BRIGHT-DIVER-4B-Top100-QRRanker/tree/344555fe058139e6c04903cdb63869619ddb76f9), retrieved using GPT-4 reasoning queries. The baseline takes the supplied paragraph order before QRRanker. No new DIVER inference was needed. This differs from both the previous local original-query encoder run and the full DIVER-v3-GroupRank leaderboard pipeline. All query IDs, texts, document mappings, top-100 uniqueness and exclusions were checked. The pool's embedded gold sets differed for 24 questions, so the evaluation uses [official BRIGHT labels](https://huggingface.co/datasets/xlangai/BRIGHT/tree/8c3fa985016abc6b0e914d82dd01950e0669c0b7) throughout.

The [protocol](../../docs/bright12-recurring.md) uses a synthetic prefix containing the first half of each question, capped at 24 words. Five prefix strings repeat within tasks beyond their first occurrence. This is an optimistic test of lexical overlap. Historical search uses full-corpus BM25, with lowercase word tokens, distinct query terms, k1 = 1.2 and b = 0.75. The automatic reviewer uses [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) on the earlier request and each of its first three results. Store the highest positive logit if one exists. This replaces the 77-issue study's generated explanations and three-judge panel with a scalable automatic policy.

For each task, sample half the issues without replacement (round down) using 100 histories. Each probe sees only the earlier issues in that history. Match with [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52), requiring a 0.03 gap between the highest and second-highest similarities. Promote the accepted passage to first only within the existing DIVER top 100. The probes have 50% recurring and 50% unfamiliar traffic. The paired change is −0.89 on recurring probes and −0.03 on unfamiliar ones. The policy changed 9.89% of weighted rankings. Of 579 accepted passages, 74 were official positives, and unlisted passages can still be useful.

The diagnostic instead accepts the first listed positive among the same three historical candidates. This is privileged historical feedback and cannot be used to claim automatic improvement. Only 131 historical candidate lists contained any official positive.

## Reproduce

Run `python scripts/score_bright12.py --check` with NumPy. The 12 task files freeze corpus row numbers, logits, similarities, labels and input checksums. [summary.json](summary.json) contains all contrasts. An independent history-by-history implementation in [the tests](../../tests/test_bright12.py) validates both policies and the baseline for every task.

For fresh CPU inference in a separate checkout, provide the pinned E5 and MiniLM models at the locations in `scripts/reserved_inference.py` with Torch, Transformers, PyArrow and requests installed. Run `python scripts/bright12_inputs.py --download --rebuild` and then `python scripts/score_bright12.py`. This retrieves only data files from the pinned releases. The original GPU agent and external APIs are unnecessary.
