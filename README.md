# When Does Retrieval Memory Help?

**LLM Librarian** · Davydov Danil · NLP course, Autumn 2026

[Paper · 20 pages](submission/main.pdf) | [Summary · 6 pages](submission/short.pdf) | [Detailed report · 46 pages](submission/detailed.pdf) | [Bibliography](submission/lit.bib) | [Reproduce the results](#run-the-paper-replay)

When a question returns in different words, can a search engine reuse an earlier result? Librarian stores each earlier question with at most one accepted passage. If a later question matches, Librarian can move that passage to first place. A separate rule decides whether to skip reranking.

The [archived v1 paper](https://github.com/TanellD/LLM-librarian-NLP-project/releases/tag/v1) has 16 pages. The current paper adds comparisons with other memory methods and a separate test on 584 questions.

## Results at 50% simulated recurrence

### CQADupStack · 584 held-out questions

Page 16 reports a [prespecified test on 584 new questions](results/cqa-holdout/README.md) from English, Gaming, Physics and Stats at 50% simulated recurrence. The first 914 questions served only for development of this test. I froze Librarian without a similarity gap threshold, with bypass, and a tolerance of 0.10 nDCG@10 points [before scoring](results/cqa-holdout/protocol.md).

- **H1 was inconclusive.** Librarian scored 23.811. Its lower confidence bounds relative to Proximity (+0.237), the ERM adaptation (−0.614) and the mean query update (−0.551) did not all exceed −0.10. The study cannot establish non-inferiority to all three.
- **H2 passed.** Against identical promotion with every request reranked, bypass would save 6.90% [5.31%, 8.66%] of current MiniLM input tokens. The paired quality difference was −0.169 [−0.349, −0.022] points. Both intervals are paired 95% bootstrap intervals. Including new reviews for one sweep raised combined MiniLM input by 94.49% compared with no memory. The results do not establish a reduction in total system cost.

Page 17 separates promotion from bypass in [additional paired comparisons and cost scenarios](results/cqa-holdout/sensitivity.md). Always reranking before promotion gained +0.388 [0.110, 0.696] points over no memory. With bypass the gain was +0.219 [−0.143, 0.579]. These are descriptive 95% intervals. At 50% recurrence, cumulative MiniLM input would fall below the memory-free total on the 15th comparable sweep of an unchanged snapshot. Figure 4 shows how this threshold varies with recurrence.

### CQADupStack · 914 development questions

The [external CQADupStack test](results/cqa/README.md) uses 914 naturally worded issues across eight technical forums, with simulated histories. On a separate BM25 and E5 pipeline, selective reuse raised nDCG@10 from 19.19 to 19.44 (paired gain +0.252, 95% interval +0.074 to +0.461). A secondary control without the matching margin reached 19.85 but promoted evidence from other issues more frequently. Keeping the margin and allowing all 100 candidates scored 19.502. Selective minus unrestricted promotion was −0.059 [−0.217, +0.088]. The evidence supports reuse on this workload while leaving the value of the top-ten restriction uncertain.

Page 13 compares [adaptations of Proximity and Evolving Retrieval Memory](results/cqa-memory/README.md) on those same histories. Fixed Librarian scored 19.443, Proximity lookup 19.441 and the ERM update 19.926. The paired differences, subtracting each alternative from fixed Librarian, were +0.002 [−0.360, +0.822] and −0.483 [−0.891, −0.106] respectively. These 97.5% intervals account for two comparisons. The first is inconclusive and the second favors ERM. Adding the mean historical query vector to the document key scored 20.189. This exploratory comparison measures ranking on previously examined data.

Page 15 adds a [common MiniLM reranker](results/cqa-tokens/README.md) to the forum comparison. Bypass would save 2.50% of MiniLM reranking tokens with the fixed margin and 5.64% without it. Against always reranking with the same promotion, the corresponding paired nDCG@10 changes were +0.053 [−0.009, +0.161] and +0.053 [−0.025, +0.173]. These are exploratory 95% intervals. The exploratory study had no prespecified non-inferiority margin. Charging the full cost of new MiniLM reviews outweighs the avoided tokens over one sweep. The [archive](results/cqa-tokens/summary.json) separates preparation and reranking by model per 1,000 requests.

Page 18 of the primary report examines four examples from the [case archive](results/cqa/README.md#error-analysis). Of 914 CQADupStack questions, 16 improved and 10 declined in at least one simulated history. Nine of the ten losses occurred even when the earlier question matched the correct issue.

### BRIGHT · 1,384 questions

I paired each of the 1,384 [BRIGHT](https://brightbenchmark.github.io/) questions across twelve tasks with a shortened request and a synthetic paraphrase. Of these issues, 77 also have earlier development rewordings. The [dataset card](datasets/recurring-bright/README.md) documents that initial set.

The [top-ten bypass replay](results/group9/cost.md) avoided **18.69% of reranker tokens** across twelve tasks, including development, and **14.09%** on the nine evaluation tasks alone. On all twelve, the nDCG@10 change was −0.264 [−0.689, +0.175] against memory-free fusion and −0.830 [−1.118, −0.541] against always-rerank selective promotion. The latter comparison also changes fallback promotion. All reranking calls ran in the original experiment. The 16.6% cost reduction is a proxy pricing scenario.

The [adaptive promotion study](results/adaptive/README.md) trained on three domains and evaluated on nine others. The fixed top-ten rule scored 31.98 and the learned rule scored 31.80. A prefix lookup given the same feedback and restriction also scored 31.98 on shortened questions.

The same twenty historical candidates led to different outcomes depending on who reviewed them. With reasoning-query DIVER-Retriever-4B, MiniLM reduced nDCG@10 from 32.58 to 32.09. DeepSeek V4.1 Flash raised it to 32.99 ([review comparison](results/flash-diver-full/README.md)).

The following experiments start with DIVER-Retriever-4B-1020, rerank with DIVER-GroupRank-7B and combine both rankings. Every row retains all reranking calls.

| History and policy | Questions | Baseline | Librarian | Paired gain [interval] |
| --- | ---: | ---: | ---: | ---: |
| Shortened, prespecified rule on nine evaluation tasks | 1,077 | 31.55 | 31.83 | +0.285 [-0.027, +0.602] |
| Shortened, exploratory top-ten restriction on nine tasks | 1,077 | 31.55 | 31.98 | +0.433 [+0.009, +0.856] |
| Earlier paraphrases, DIVER search and Flash review | 77 | 50.56 | 50.80 | +0.241 [-0.388, +0.902] |
| New paraphrases used for matching, cached DIVER reviews | 1,384 | 34.89 | 35.35 | +0.464 [+0.134, +0.814] |
| New paraphrases, fresh BM25 search and Flash review | 1,384 | 34.89 | 35.10 | +0.214 [-0.049, +0.494] |

![Paired changes in nDCG@10 for nine-task reranking and paraphrase tests](results/figures/recurring.svg)

The [nine-task primary test](results/group9/README.md) was inconclusive at the nominal 95% level. The exploratory top-ten rule promotes a passage after fusion only if the raw retriever ranked it in the top ten. Its interval adjusts for 17 alternatives chosen after inspection. Across all twelve tasks, including development data, that rule scored **35.45 versus 34.89** on shortened histories.

The [three paraphrase tests](results/paraphrase-check/README.md) use the top-ten restriction and Bonferroni intervals with 95% family coverage. Only the cached-review gain excluded zero after adjustment. The [direct exploratory contrast](results/group9/practical-effects.json) between cached and fresh reviews was +0.250 [−0.021, +0.529], using a nominal 95% interval. These studies reuse the same issues and cannot establish a standard BRIGHT record or superiority over the complete DIVER-v3 pipeline.

The separate [230-question bypass study](results/bypass-validation/README.md) saved 35.22% of reranking calls in replay but missed its quality target. The subsequent [top-three bypass test](results/group9/efficiency-plan.md) saved 10.51% on the nine additional tasks, below the 20% target.

## Experiment guide

Page 19 of the paper outlines [ten possible extensions](experiments/README.md#possible-extensions), including memory size, multiple phrasings per issue, changing constraints and stale evidence. The study designs specify what to vary, what to hold fixed and how to measure the outcome.

Two [completed exploratory comparisons](results/paired-controls/README.md) separate the effect of skipping GroupRank from changing the promotion rule and compare MiniLM with storing the first BM25 result under both matching rules. Both use archived rankings at 50% simulated recurrence.

The [review-order and bypass controls](results/review-controls-v1/README.md) compare all five-review subsets, test confirmation of the first choice, and measure how often raw rank can justify skipping GroupRank-7B.

The [missing evidence experiment](results/discovery-v1/README.md) checks whether varied historical requests uncover relevant passages outside the current DIVER top 100. Five BM25 searches and one deeper search could each help eight of 239 questions with no listed positive in that ranking.

The [experience study](results/experience-v1/README.md) compares zero through ten offline reviews at six recurrence rates. It includes paired retrieval results, simulated error dependence, reranker bypass and instructions for generating the question-by-method dataset.

The [six-question DIVER-v3 pilot](results/diver-v3-pilot/README.md) ran both expansion rounds, hybrid retrieval and two 32B rerankers. One promotion reduced nDCG@10. The pilot measures feasibility and cannot establish a general effect.

The [pipeline comparison](results/pipeline-v1/README.md) follows the 0.06 matching margin through retrieval, a smaller reranking study and an extractive reader. More questions received a relevant passage in the top two. Answer overlap showed no clear improvement.

The [selective promotion study](results/promotion-v1/README.md) tests when to act on Flash feedback. Raising the match margin to 0.06 improved the two-ranking fusion control from 33.39 to 33.80 on the same twelve tasks in an exploratory replay.

The [paired Pro pilot](results/pro-diver-pilot/README.md) compares Flash and routed DeepSeek V4 Pro on identical historical passages. Neither replacing Flash nor adding a second review established a retrieval gain over Flash alone.

The [DeepSeek V4.1 Flash pilot](results/flash-diver-pilot/README.md) compares offline reviews of the same 2,400 DIVER candidates on 120 historical requests. It reports a direct pilot replay separately from a projection to full histories.

The [offline MiniLM review](results/diver-review-v1/README.md) tests the top 20 historical DIVER candidates on 1,384 shortened BRIGHT questions across 12 tasks. It compares observed selections with the [simulated feedback thresholds](results/diver12-v1/precision.md).

The [matched index comparison](results/matched-index-v1/README.md) tests how the same historical sources transfer across 77 development and 230 previously reserved questions, including controls with equal access to historical passages.

The [document enrichment experiment](results/index-memory-v1/README.md) evaluates full-corpus key updates, multiple representations and a single-batch adaptation of Evolving Retrieval Memory with two frozen encoders.

The [12-task DIVER comparison](results/diver12-v1/README.md) tests historical DIVER rankings on full repeats, shortened requests and 77 paraphrases. At 50% recurrence, the average change was +0.30 points on full repeats and −0.27 on shortened requests. The full-repeat result trailed exact caching.

![DIVER score changes by BRIGHT task and historical wording](results/figures/paired12.svg)

The [selective reuse experiment](results/reuse-gate-v1/README.md) tests whether predicting the value of historical rankings beats using them at random at the same frequency.

The [historical retriever comparison](results/dense-history-v1/README.md) varies request wording while the [expansion replay](results/diver-skip-v1/README.md) tests whether cached rankings can reduce inference.

The [matching controls](results/prefix-v1/README.md) compare abbreviated requests with the earlier reworded workload.

The [candidate-depth and full-repeat controls](results/history20-v1/README.md) separate feedback quality from the effect of combining two DIVER rankings.

## Data and evaluation splits

The [BRIGHT dataset card](https://huggingface.co/datasets/xlangai/BRIGHT) lists CC BY 4.0. The [development manifest](datasets/recurring-bright/README.md) covers 77 questions. These and 230 initially reserved questions make up the 307 issues used for later policy development. Nine other tasks add 1,077 questions, bringing the total to 1,384. Their retrieval scores and reviews were available when the primary reranking comparison was fixed. The [paraphrase replay](results/paraphrase-check/README.md) covers the twelve-task workload.

The [BEIR CQADupStack card](https://huggingface.co/datasets/BeIR/cqadupstack) lists CC BY-SA 4.0. The [external protocol](results/cqa/protocol.md) describes filtering by linked post IDs and the eight forums. Duplicate labels define issues and scoring targets. The automatic reviewer uses only earlier text and candidate passages. The [held-out protocol](results/cqa-holdout/protocol.md) covers the other four forums.

## Run the paper replay

From a checkout with Python 3.11, run the following in a virtual environment.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py
python scripts/reproduce_results.py --check
python scripts/diver_group_results.py --check
python scripts/score_diver.py --check
python scripts/score_flash_full.py --check
python scripts/bypass_validate.py --check
python scripts/group9.py --check
python scripts/para_score.py --check
python scripts/adaptive.py --check
python scripts/cqa_replay.py --check
python scripts/cqa_cases.py --check
python scripts/practical_effects.py --check
python scripts/paired_controls.py --check
python scripts/cqa_memory.py --check
python scripts/cqa_tokens.py --check
python scripts/cqa_holdout.py --check
python scripts/cqa_sensitivity.py --check
python -m unittest discover -s tests
```

The replay runs offline on CPU after installation. It regenerates the history samples, recomputes the fixed-margin matches, selects evidence, reranks candidates and checks the scores and intervals. Model inference, retrieval and external AI judgments are frozen. No GPU, API keys or full corpus download are needed.

### Optional paid reviews

To collect new judgments, set both `LIBRARIAN_API_ORIGIN` (an HTTPS origin such as `https://api.example.org`) and `LIBRARIAN_API_KEY` in the same environment or in the local, ignored `.env` file. The [API configuration](scripts/review_api.py) specifies `/api/pricing` and `/v1/chat/completions`. Paid runs require the expected pricing schema and matching model and rate checks. The offline replay above skips these requests.

## Earlier development results at 50% recurrence

Equal-domain nDCG@10 in points on the three-domain development set. The baseline encodes the original question with [NVIDIA Llama NV-Embed-Reasoning-3B](https://huggingface.co/nvidia/llama-nv-embed-reasoning-3b) and ranks documents by dot product. It scores **53.08**. The charts abbreviate this baseline as **Reasoning-3B**.

| Earlier evidence | Candidate access | Score | Gain | Paired 95% interval |
|---|---|---:|---:|---:|
| A supplied BRIGHT positive per issue | Can insert outside top 100 | 62.13 | +9.05 | +6.15 to +12.21 |
| A supplied BRIGHT positive per issue | Top 100 only | 60.06 | +6.97 | +4.30 to +9.90 |
| First BRIGHT positive in three checks | Top 100 only | 55.65 | +2.57 | +1.10 to +4.28 |
| First passage with two AI Direct votes | Top 100 only | 52.13 | -0.96 | -2.46 to +0.63 |

![Change in nDCG by evidence source at 50% recurrence, with paired 95% intervals](results/figures/evidence.svg)

**What changes the outcome?** With three simulated checks the gain ranges from -0.07 on unfamiliar questions to +5.21 on recurring ones. At 50% recurrence and 20% hypothetical false rejection, increasing false acceptance from 5% to 20% lowers expected gain from 1.73 to 0.88. Automated feedback did not reproduce the oracle gain on the official labels.

![The gain increases from -0.07 to +5.21 points as recurrence increases](results/figures/recurrence.svg)

![At 20% false rejection and 50% recurrence, higher false acceptance reduces the expected gain](results/figures/feedback.svg)

## Retrieval and review

The historical search combines BM25 and [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2) with [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114). The [method description](docs/methodology.md) lists the model identifiers, review rule and cache controls.

```mermaid
flowchart LR
  H[Earlier request] --> S[Historical search]
  S --> V[Review up to three passages]
  V --> M[Issue and optional passage]
  Q[Later question] --> N[Reasoning-3B top 100]
  Q --> G[E5-small-v2 match with margin]
  M --> G
  G --> R[Promote or abstain]
  N --> R
```

## Does the gain transfer to DIVER?

In the [offline DeepSeek Flash comparison](results/flash12-v1/README.md) on all twelve tasks, Flash improved on MiniLM by 0.29 points but remained 0.17 below DIVER alone. A control that reduced MiniLM interventions to the same rate scored similarly. Run `python scripts/score_flash12.py --check` for the offline replay.

In the [repeated-encounter test](results/encounters-v1/README.md), automatic Librarian rose from 32.12 after one encounter to 32.42 after ten. DIVER alone scored 32.58. A control that randomly reduced the original intervention rate scored 32.41. Run `python scripts/score_encounters.py --check` to replay the five depths.

**All 12 BRIGHT tasks, 1,384 recurring-workload probes.** [DIVER-Retriever-4B with GPT-4 reasoning queries versus the same rankings with automatic Librarian](results/bright12-v1/README.md) scored **32.58 versus 32.12** at 50% recurrence. The paired change was −0.46 points [−0.65, −0.27]. Simulated label-guided review reached 33.06. This extension uses abbreviated requests, BM25 historical search and MiniLM review. Run `python scripts/score_bright12.py --check` to reproduce the comparison.

The [paired automatic comparison](results/diver-paired-v1/README.md) tests DIVER with and without Librarian on identical rankings. On 307 original questions, the corpus-only variant changed Diver-Retriever-4B-1020 from 41.29 to 41.23. The recurring method changed the encoder by +0.47 and the 7B reranked version by −0.07. None demonstrates a leaderboard win. Run `python scripts/diver_paired.py --check`.

At 50% recurrence, three simulated label-guided checks improved [Diver-Retriever-4B-1020](https://huggingface.co/AQ-MedAI/Diver-Retriever-4B-1020) by **3.04 points** and its [GroupRank-7B](https://huggingface.co/AQ-MedAI/Diver-GroupRank-7B) reranking by **2.32 points**. Automatic feedback gave +0.47 and −0.07 points respectively. Both automatic intervals include zero. The [component experiment](results/diver-v1/README.md) uses original queries and the same 77 development issues. The full DIVER-v3 leaderboard result covers a different pipeline and workload.

![Paired gains from Librarian across three rankings and three feedback sources](results/figures/diver.svg)

## Can the full question improve automatic feedback?

The [automatic feedback study](results/reliability-v1/README.md) compared rechecking one accepted passage with keeping three historical candidates until the next question arrives. In an exploratory follow-up on 230 previously opened questions, selecting among three with MiniLM raised E5-small-v2 from 6.17 to 6.82 (+0.65, paired 95% interval +0.13 to +1.38). DIVER 4B lost 0.33 points under the same policy. Reproduce the comparisons with `python scripts/score_reliability.py --check`.

## Does a larger historical candidate set help?

The [four follow-up experiments](results/sequence-v1/README.md) tested diversified search, delayed selection, GroupRank verification and an uncertainty rule. Mixing E5 and BM25 title results raised E5-small-v2 from 6.17 to 6.93 but lowered DIVER 4B by 0.67 points on the same 230 questions. The extra gain for E5 over keeping three passages was uncertain. The GroupRank comparison reuses frozen scores for 77 questions. Run `python scripts/score_sequence.py --check` for the offline replay.

![Paired changes in nDCG with six mixed historical candidates](results/figures/sequence.svg)

## Can history recover missing evidence?

The [outside-top-100 study](results/outside-v1/README.md) found that the six saved historical passages could cover eight of E5's 151 complete misses and one of DIVER's 25 on the 230 title histories. Automatic insertion recovered one for E5 and none for DIVER. Allowing insertion reduced the gain from promoting existing E5 candidates from +0.76 to +0.37 points. Run `python scripts/score_outside.py --check` to replay the comparisons.

## Where should historical feedback enter retrieval?

The [candidate, query and document experiments](results/interventions-v1/README.md) tested three alternatives to first-place insertion. On 230 E5 title histories, query expansion added 0.55 nDCG@10 points and document enrichment added 0.28. Both intervals include zero. Without a repeated title, query expansion improved recall@100 by 1.20 points, with an uncertain advantage over feedback from the current leader. Run `python scripts/score_interventions.py --check`.

## Can Librarian skip the full agent?

The [offline routing experiment](results/agent-routing-v1/README.md) uses memory to decide whether to serve the local ranking. Requiring an AI-reviewed passage to match the current first result would bypass 5.07% of agent sessions. On this fixed replay the maximum possible overall loss is 0.41 nDCG points, even against perfect results on every bypassed request. A broader overlap rule could bypass 26.39%, with unknown quality relative to the agent. These are potential session reductions. Full Claude Opus 4.5 traces and net dollar savings are unavailable.

Run `python scripts/agent_routing.py --check` to verify the routing analysis.

## Explore the study

- [Dataset and schema](datasets/recurring-bright/README.md) | [Workload](datasets/recurring-bright/workload.json)
- [Methodology](docs/methodology.md) | [Reproduction](docs/reproduction.md) | [Experiment index](experiments/README.md)
- [Numerical results](results/summary.json) | [Limitations](docs/limitations.md) | [Earlier experiments](docs/exploratory_findings.md)

These are exploratory retrieval results with synthetic recurrence. The development replay excludes all 230 reserved questions. A [separate transfer test](results/reserved-e5-v1/README.md) subsequently opened those questions and found a +0.04 point change with E5-small-v2 and automatic MiniLM review (95% interval -0.10 to +0.20). The baseline uses the encoder alone. NVIDIA's [agentic BRIGHT submission](https://github.com/NVIDIA/NeMo-Retriever/blob/main/retrieval-bench/submissions/bright_agentic.md) is a separate system. It does not establish a BRIGHT leaderboard record or measure generated answers.

## Benchmark scope and authorship

See the [BRIGHT comparison and paid-run estimate](docs/leaderboard-and-cost.md) for the published full agent results and conditions for a comparable run.

I am the sole author. I developed the ideas, read and double-checked the sources, and checked the experimental results. I used GPT-6.1 Sol via Codex and DeepSeek for source discovery, GPT-6.1 Sol for programming assistance, and GPT-6.3 Astra for report finalization and reproducibility checks. Codex also assisted with revisions and direct paired comparisons. The experimental judges are described separately in the [methodology](docs/methodology.md).

## Citation and paper sources

See [CITATION.cff](CITATION.cff) for this project and cite [Su et al., BRIGHT](https://arxiv.org/abs/2407.12883) when using the underlying benchmark.

From `submission/`, build the [paper](submission/main.tex) with `pdflatex main`, `bibtex main` and two more runs of `pdflatex main`. For the [summary](submission/short.tex) or [detailed report](submission/detailed.tex), replace `main` with `short` or `detailed` in all four commands.

The repository includes the figure PDFs. To regenerate them, run the following scripts from the repository root.

| Figures | Script | Matplotlib version used |
|---|---|---|
| Policy and recurrence weights | `python scripts/plot_paper.py` | 3.9.4 |
| Reranking and recurrence | `python scripts/plot_recurring.py` | 3.9.4 |
| Figure 4, token costs across repeated sweeps | `python scripts/plot_cqa_sensitivity.py` | 3.10.1 |
