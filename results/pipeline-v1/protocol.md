# Pipeline comparison

Use unchanged archived DeepSeek V4.1 Flash decisions and an E5-small-v2 match margin of 0.06. Compare each current ranking with the same ranking followed by Librarian. Hold candidate lists fixed. Repeat across the original 100 histories at 50% recurrence.

* Twelve tasks use the published reasoning-query DIVER-Retriever-4B ranking and a separate fusion with current original-query retrieval.
* On the 77 development issues compare original-query DIVER-Retriever-4B before and after the archived DIVER-GroupRank-7B reranking, using shortened histories. Promote after reranking. No reproduction of the 32B leaderboard system is assumed.
* Measure nDCG@10, first-passage and two-passage hit rates, Recall@2 and Recall@5. For tasks with reference answers, generate a short response from the first two passages using frozen local FLAN-T5-base with deterministic greedy decoding. Compare token F1 and longest common subsequence F1 with reference text. These are lexical proxies, not factual correctness. Use equal task weights, paired question bootstrap intervals and the same prompts and generation settings for every system. Treat all comparisons as exploratory.
