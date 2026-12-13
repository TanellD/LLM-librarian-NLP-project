# What this experiment can establish

- Repeated probes are correlated. The confidence intervals condition on the histories, choices and labels. Development questions influenced design and method selection. The 230 previously reserved questions were subsequently used in a [separate E5 transfer test](../results/reserved-e5-v1/README.md). They are no longer sealed.
- Synthetic abbreviations can omit important conditions. Relevance is inherited from the full question. Positive labels simulate historical acceptance, making feedback optimistic.
- The supplied-positive comparison originally permitted inserting a passage outside the Llama NV-Embed-Reasoning-3B top 100. Using the same constraint as automated feedback reduces the gain from 9.05 to 6.97. Both conditions are reported.
- A calibrated E5-small-v2 cosine cache scored 61.32 under supplied positives. The original paired advantage of the fixed margin over cosine was 0.81 points with interval −0.24 to +1.89. This leaves the best matching rule open.
- AI votes can disagree with BRIGHT and each other. The assistant had seen some prior human judgments. The two external judges were reused in the expanded-label audit. The pooled diagnostic cannot independently validate the labels.
- The benchmark comparison is against a retriever component. The full agentic baseline, independent human feedback, answer correctness, serving costs and latency need separate tests.
