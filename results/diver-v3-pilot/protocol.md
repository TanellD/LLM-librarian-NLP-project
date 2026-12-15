# Six-question reconstruction pilot

The purpose is to check stage coverage, parsing, runtime and cost before a larger run. Take the six smallest SHA-256 values of "diver-v3-pilot|biology:" plus the BRIGHT question ID (28, 67, 24, 46, 95, 100). Keep all 57,359 biology passages, apply query exclusions and hold answers and judgments out of inference.

Follow [DIVER](https://github.com/AQ-MedAI/Diver/tree/cfdf09ad863540f78a655880ef133c4cb28b3676) with these explicit reconstruction choices.

1. Use the original DIVER-Retriever-4B for initial retrieval, DeepSeek-R1-Distill-Qwen-14B for two rounds of QExpand with five passages, and DIVER-Retriever-4B for final dense retrieval. Use BF16 SDPA with last-token pooling. Use raw document text during expansion and the published document prefix in final retrieval.
2. Combine per-query min-max normalized dense and BM25 scores equally. Use Gensim LuceneBM25Model with k1=0.9 and b=0.4 and an approximate English analyzer (regex, stopwords, stemming). Keep the first 100.
3. Score the same candidates with Qwen2.5-32B-Instruct and DIVER-GroupRank-32B (six shuffles, groups of 20). Combine each with retrieval as in the released Python implementations. Use the repository's pointwise/listwise negative log rank fusion with weights 0.6 and 0.4 for the joint estimate. This last step is an assumption because the v3 shell recipe omits the final merger. Also report both rerankers separately. Record invalid outputs and truncations.
4. Promote after ranking with the frozen Flash history and E5 0.06 rule. Use the existing 100 biology histories populated from all 103 issues. Average recurring and unfamiliar observations separately for each pilot question, then give each condition half weight. Keep the same candidate pool and model outputs on each side.
5. Report paired descriptive results only. No leaderboard claim, significance test, or policy tuning on this pilot. DIVER ends at retrieval. Answer generation is a separate evaluation.
