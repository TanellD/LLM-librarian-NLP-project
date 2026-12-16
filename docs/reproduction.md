# Reproducing the paper

Use Python 3.11 with the pinned NumPy version. Run from the repository root. The scripts use the local src directory directly. Editable installation with `python -m pip install -e .` is optional.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py
python scripts/reproduce_results.py --check
python scripts/group9.py --check
python scripts/para_score.py --check
python -m unittest discover -s tests -v
```

The [nine-task replay](../results/group9/README.md) verifies the additional GroupRank outputs and recomputes the nine-task and descriptive twelve-task comparisons. The [paraphrase replay](../results/paraphrase-check/README.md) checks all three wording conditions with archived decisions. Both run offline. To rebuild Figure 1, install Matplotlib and run `python scripts/plot_recurring.py`. The PDF figure is already included for LaTeX builds.

The dataset check regenerates all histories in memory and compares their order with the committed manifest. The second command after installation recomputes the 27 comparisons in [summary.json](../results/summary.json), including percentile intervals. The expected snapshot is read only after scoring. To save a separate report use `python scripts/reproduce_results.py --output runs.json`.

For a new sweep, edit [study.json](../configs/study.json) and run without --check. The margin changes the Librarian matcher. Existing baseline decisions stay frozen. The traffic list controls recurrence sensitivity. Each pair in errors specifies false acceptance then false rejection.

## Reproduction boundary

The offline package begins at the stored rankings, similarities, control decisions and AI labels. It does not rerun GPU encoding, generate historical explanations, refit calibrated baselines or call judges. The original NVIDIA Llama NV-Embed-Reasoning-3B checkpoint revision was ca4de70043881020b683a6556ce1d73fa7702345. The E5-small-v2 revision was ffb93f3bd4047442299a41ebb6fa998a38507c52. The workload contains development keys only.

The original supplied-positive experiment allowed outside-pool insertion. This replay adds a matched restricted comparison. Its calculation is separate from the 26 historical comparisons. Results are rounded to six decimal places after scoring.

## Rebuild the figures

Install the optional plotting dependency with `python -m pip install matplotlib==3.9.4`. Run `python scripts/plot_results.py` to regenerate the SVGs from results/summary.json. Add `--paper` to also write vector PDFs to submission/figures. The points use the stored paired estimates and intervals. The lines and shaded bands connect the measured settings.

## Separate E5 transfer experiment

The [230-question study](../results/reserved-e5-v1/README.md) requires additional local inputs. It does not change the original replay snapshot.
