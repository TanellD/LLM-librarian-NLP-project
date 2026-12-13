# Recurring BRIGHT development workload

The extension pairs each original BRIGHT question with one synthetic earlier request. Both represent the same issue by construction. The earlier versions were written with access to the originals. Median whitespace-delimited lengths are 12 and 91 words respectively.

| Domain | Corpus | Development | Reserved | Earlier per history |
|---|---:|---:|---:|---:|
| Biology | 57,359 | 26 | 77 | 13 |
| Economics | 50,220 | 26 | 77 | 13 |
| Psychology | 52,835 | 25 | 76 | 12 |

## Using the data

[workload.json](workload.json) records the [BRIGHT revision](https://huggingface.co/datasets/xlangai/BRIGHT/tree/8c3fa985016abc6b0e914d82dd01950e0669c0b7), earlier requests by domain and question ID, and 100 ordered histories. Join each key to the original examples by domain and ID to recover later questions. The 77 keys specify the actual development split. Do not pass issue IDs to a semantic matcher. Only earlier requests in a history are available to that replay. Each history stays fixed across its 77 probes. All issues occur in both conditions.

[replay.json](replay.json) contains frozen inputs grouped by domain. Each query record includes its key, positive IDs, one hash-selected resolved ID, the original Llama NV-Embed-Reasoning-3B top 100, the earlier hybrid top 20 for both original and generated wording, three rows of AI votes in session assistant, GPT-6.1 Sol, DeepSeek V4.1 Flash order, and additional two-judge positives for the pooled diagnostic. Passage IDs are domain-local integers shared across queries. These are equality keys for replay. The original passage texts, document names, original questions and human exports are omitted.

Each similarity matrix has later questions as rows and earlier requests as columns in query order. Each control matrix has 100 rows in history order and one column per probe. Entries are zero-based indices into the domain's query array, with −1 for abstention. They freeze the earlier comparison's lexical and semantic choices. The fixed margin is recomputed from similarities.

Respect the underlying dataset terms and cite [Su et al.](https://arxiv.org/abs/2407.12883). These synthetic histories describe an experimental design and cannot estimate real recurrence rates.
