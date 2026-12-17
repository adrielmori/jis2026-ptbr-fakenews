# Reproduce the JIS experiments

The stored results correspond to the manuscript version that uses the inherited labels, splits and selected hyperparameters. The in-distribution benchmark (P1) uses the original test and validation splits. The leave-one-dataset-out evaluation (P2) holds out one corpus at a time and pools all splits of the other nine. The volume-balanced variant repeats the evaluation with five stratified subsamples per holdout. Calibration and triage use four selected pipelines under P1 and P2.

From the repository root, use Python 3.12, Git LFS and a Bash shell. Git Bash works on Windows.

```bash
git lfs pull
bash extension/run_all.sh
```

The runner installs `requirements.txt` in `extension/.venv`. Use `--no-venv` and `PYTHON=/path/to/python` to run with an environment that already has the dependencies. CUDA accelerates the RBF-SVM kernel calculation when available. The reference runs took 11–15 hours. Timings are in [logs/timings.csv](logs/timings.csv), and protocol choices are in [DECISIONS.md](DECISIONS.md).

| Step | Script | Main inputs or outputs |
| --- | --- | --- |
| Input checks | `check_integrity.py` | Stored embeddings and split metadata, selected hyperparameters and integrity report |
| P1 refit | `reproduce_table4.py` | Refit against the original benchmark, per-item refit predictions |
| P2 and volume-balanced P2 | `run_lodo.py` | Held-out and balanced predictions, per-corpus and per-pipeline CSVs, Friedman and post-hoc tests |
| Calibration and triage | `run_calibration.py` | Per-item probabilities, calibration metrics, reliability bins, selective curves and triage summary |
| Error analysis | `run_errors.py` | Selected pipeline, errors by item ID, rates by corpus and class, UMAP coordinates |
| Tables and figures | `make_tables.py`, `make_figures.py`, `make_baseline_figures.py` | LaTeX and plots from the saved results and the inherited P1 artifacts |

The [manuscript index](FIGURES.md) points to the saved artifacts for each reported result. The figure scripts also generate PNG previews and exploratory plots. LODO caches and execution logs are generated locally. The row identifiers in the error reports can be joined to corpora obtained from their original sources. See [corpus metadata and sources](data/README.md).

## Manuscript checks

- The class-level averages in manuscript Table 3 match whitespace token counts from the URL-free text to two decimal places. Figure 1 uses the same whitespace counts. The Table 3 caption attributes the counts to the BERTimbau tokenizer. The saved values are in [corpus_lengths_by_class.csv](results/baseline/corpus_lengths_by_class.csv).
- The saved model-zoo figures use the available scored items per model. The saved McNemar tests use the available intersection for each pair and give 714 of 861 Holm-adjusted rejections, including 316 classical versus zero-shot pairs. The intersection across all 42 models contains 5,752 items and gives 712 of 861 rejections when used for every pair. Section 5.1.1 describes a single common set for all comparisons. The difference can be checked from [per-item predictions](../codes/results/analysis_outputs_models/test/test_standardized_predictions_per_sample.csv) and [the pairwise test results](results/baseline/pairwise_mcnemar_holm.csv).
