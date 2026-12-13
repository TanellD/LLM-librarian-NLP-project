# LLM Librarian

When a question returns in different words, can a retriever reuse evidence from the first encounter?

We extend [BRIGHT](https://brightbenchmark.github.io/) with **77 paired questions and 100 simulated histories**. Librarian matches an incoming query to an earlier issue and moves one accepted passage to the front when the match is confident. The experiment varies both how often issues recur and how reliably earlier evidence is selected.

## Run the paper replay

From a checkout with Python 3.11, run the following in a virtual environment.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py
python scripts/reproduce_results.py --check
python -m unittest discover -s tests
```

The replay runs offline on CPU after installation. It regenerates the history samples, recomputes the fixed-margin matches, selects evidence, reranks candidates and checks the scores and intervals. Model inference, retrieval and external AI judgments are frozen. No GPU, API keys or full corpus download are needed.

## Results at 50% recurrence

Equal-domain nDCG@10 in points on the three-domain development set. The unchanged [NVIDIA retriever](https://huggingface.co/nvidia/llama-nv-embed-reasoning-3b) scores **53.08**.

| Earlier evidence | Candidate access | Score | Gain | Paired 95% interval |
|---|---|---:|---:|---:|
| A supplied BRIGHT positive per issue | Can insert outside top 100 | 62.13 | +9.05 | +6.15 to +12.21 |
| A supplied BRIGHT positive per issue | Top 100 only | 60.06 | +6.97 | +4.30 to +9.90 |
| First BRIGHT positive in three checks | Top 100 only | 55.65 | +2.57 | +1.10 to +4.28 |
| First passage with two AI Direct votes | Top 100 only | 52.13 | -0.96 | -2.46 to +0.63 |

**What changes the outcome?** With three simulated checks the gain ranges from -0.07 on unfamiliar questions to +5.21 on recurring ones. At 50% recurrence and 20% hypothetical false rejection, increasing false acceptance from 5% to 20% lowers expected gain from 1.73 to 0.88. Automated feedback did not reproduce the oracle gain on the official labels.

```mermaid
flowchart LR
  H[Earlier request] --> S[Historical search]
  S --> V[Review up to three passages]
  V --> M[Issue and optional passage]
  Q[Later question] --> N[NVIDIA top 100]
  Q --> G[E5 match with margin]
  M --> G
  G --> R[Promote or abstain]
  N --> R
```

## Explore the study

- [Dataset and schema](datasets/recurring-bright/README.md) ? [Workload](datasets/recurring-bright/workload.json)
- [Methodology](docs/methodology.md) ? [Reproduction](docs/reproduction.md) ? [Experiment index](experiments/README.md)
- [Numerical results](results/summary.json) ? [Limitations](docs/limitations.md) ? [Earlier experiments](docs/exploratory_findings.md)

These are exploratory retrieval results with synthetic recurrence. The 230 reserved questions were excluded. The NVIDIA comparison uses the encoder alone. It does not establish a BRIGHT leaderboard record or measure generated answers.

## Citation

See [CITATION.cff](CITATION.cff) for this project and cite [Su et al., BRIGHT](https://arxiv.org/abs/2407.12883) when using the underlying benchmark. The course manuscript is kept separately from this repository.
