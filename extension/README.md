# Reproduce the JIS experiments

This package provides the original manuscript experiments and the revised P2 and P3 experiments for reviewers D and E. The in-distribution benchmark (P1) uses the original splits. Revised P2 uses nested, corpus-grouped hyperparameter selection; revised P3 selects triage thresholds exclusively on validation data. All downstream analyses use the frozen embeddings and inherited labels.

## Data access and environment

The [revision snapshot](https://github.com/adrielmori/jis2026-ptbr-fakenews/tree/jis2027-review-p2-p3) contains the code and the per-item and aggregate outputs for the completed revisions. The repository includes the 12 embedding matrices through Git LFS, aligned item IDs, corpus labels, corpus metadata and fixed P1 split metadata. The downstream reproduction requires these assets, Python 3.12, and the packages pinned in [requirements.txt](requirements.txt). The public metadata cover 45,277 items (41,873 embedded items from ten corpora; BOATOSBR is descriptive only).

The downstream inputs do not require acquisition of the original texts. To reconstruct the corpora or extract embeddings again from raw text, obtain the source datasets under their respective authors' licensing and access conditions, and prepare the formats documented in [the corpus source notes](data/README.md) and `codes/00-dataset-create.ipynb`. The notebook records the inherited mappings and text fields; the exact prepared versions and raw-text reconstruction have not been independently verified for every corpus. IDs join the released predictions to the metadata. Access to Git LFS objects requires a working Git LFS installation and network access or a local object cache. No human-subject data were collected in these computational experiments.

See the [corpus sources, licensing and redistributed artifacts table](../README.md#corpus-sources-licensing-and-redistributed-artifacts) for each corpus's source-text terms, the encoder licenses, and the status and scope of the redistributed embeddings, metadata and predictions.

From the repository root:

```bash
git checkout jis2027-review-p2-p3
git lfs pull
python -m venv .venv
# Activate the environment: .venv/Scripts/activate (Git Bash on Windows),
# or .venv/bin/activate (Linux/macOS), using source.
python -m pip install -r extension/requirements.txt
```

## Revised P2: nested leave-one-dataset-out

All 320 encoder × classifier × target-corpus combinations have been completed. Each target corpus is held out in full. The nine remaining corpora supply three inner GroupKFold splits for selecting hyperparameters by mean macro-F1, using the original grid. Each scaler is fitted within its training split. The chosen pipeline is refitted on all nine sources. Model seed: 42. GroupKFold is deterministic; equal scores use the first candidate in ParameterGrid order.

```bash
python resultados_locais/p2/iniciar_p2.py --mode cpu --jobs 8 --svc-backend gpu
python resultados_locais/p2/iniciar_p2.py --mode svc --svc-backend gpu
python resultados_locais/p2/consolidar.py --cache 1af8a2263ef9e680
```

Run the first two commands in separate sessions concurrently or sequentially, and consolidate once both finish. With no CUDA device, use `--svc-backend cpu` in both commands. Use the cache identifier printed by the runner (it depends on the input hashes, package versions and backend); the example above is the reference identifier. The reference run used eight CPU workers, an accelerated float64 RBF Gram matrix and approximately 99 hours of wall-clock time. Intermediate checkpoints are generated locally beneath `resultados_locais/p2/cache/`.

| Released P2 output | Purpose |
| --- | --- |
| [Report](../resultados_locais/p2/relatorio.md) | Protocol, comparisons, statistics and limitations |
| [Predictions](../resultados_locais/p2/predicoes_revisadas.parquet) | Per-item gold labels, predictions, scores and selected parameters |
| [Inner search](../resultados_locais/p2/busca_interna.csv) and [fold plan](../resultados_locais/p2/divisoes.csv) | Candidate-level scores and corpus membership |
| [Corpus comparisons](../resultados_locais/p2/comparacao_por_corpus.csv) and [pipeline/corpus comparisons](../resultados_locais/p2/comparacao_por_pipeline_e_corpus.csv) | Historical vs. revised metrics on the same test items |
| [Overlap check](../resultados_locais/p2/sobreposicao_resumo.csv) | Identical embedding groups and cross-corpus ID checks |
| [CPU manifest](../resultados_locais/p2/manifesto_cpu.json) and [SVC manifest](../resultados_locais/p2/manifesto_svc.json) | Versions, input hashes and search configuration |
| [Figures](../resultados_locais/p2/figuras/) | Comparisons by corpus and pipeline |

Mean macro-F1 over the 320 paired combinations is 0.44814 in the original P2 and 0.44844 in the revised P2. The volume-balanced variant remains the historical experiment; a nested version of that variant has not been executed.

## Revised P3: prospective selective classification

All 44 pipeline × evaluation-fold combinations have been completed (four P1 pipelines and four pipelines × ten P2 holdouts). For P1, the original training split is used to fit the classifier and the validation split is divided equally between calibration and threshold selection. For each cross-corpus fold, the nine source corpora are split 70/15/15 into training, calibration and threshold-selection sets, stratified by corpus and label. Hyperparameter selection uses three corpus-grouped inner folds restricted to the 70% training portion. All splits and model seeds use 42. The calibrators are Platt scaling and isotonic regression; uncalibrated scores are included.

```bash
python resultados_locais/p3/executar.py
```

The runner automatically uses the GPU kernel implementation when available and otherwise falls back to CPU. It first completes P1 and then the cross-corpus folds, writing local checkpoints and regenerating the summary at both milestones. The reference run took about 96 minutes. The threshold grid is 0.50–0.99 in steps of 0.01; a validation threshold must achieve macro-F1 0.90 or 0.95 with at least 30 accepted items and both true classes represented. Test decisions use the frozen threshold; a failed validation selection routes all items to human review. Coverage and macro-F1 intervals use 1,000 item bootstrap resamples (seed 42) with thresholds fixed. Sweeps of the test scores are retained as diagnostic curves. The manuscript's historical 94.54% coverage was selected retrospectively on the test data.

| Released P3 output | Purpose |
| --- | --- |
| [Report](../resultados_locais/p3/relatorio.md) | Revised protocol, historical comparison and interpretation |
| [Calibration comparison](../resultados_locais/p3/comparacao_calibracao.csv) and [calibration effects](../resultados_locais/p3/efeito_calibracao.csv) | Table 13 inputs and changes relative to raw scores |
| [Aggregate triage comparison](../resultados_locais/p3/comparacao_triagem.csv) and [per-corpus comparison](../resultados_locais/p3/comparacao_triagem_por_corpus.csv) | Tables 14–15 inputs and comparison with historical operating points |
| [Triage results](../resultados_locais/p3/triagem.csv) and [frozen thresholds](../resultados_locais/p3/limiares_congelados.csv) | Coverage, class support, errors, referrals, confidence intervals and selection failures |
| [Scores](../resultados_locais/p3/escores.parquet), [split membership](../resultados_locais/p3/particoes.parquet), [inner CV membership](../resultados_locais/p3/cv_ids.parquet) and [test decisions](../resultados_locais/p3/decisoes_teste.parquet) | Item-level audit of partitions, predictions and triage policy |
| [Manifest](../resultados_locais/p3/manifesto.json) and [figures](../resultados_locais/p3/figuras/) | Configuration, hashes, reliability and risk–coverage PDFs |

## Historical manuscript experiments

The following workflow reproduces the original P1, P2 and P3 results, including the retrospective threshold selection and the volume-balanced P2 protocol. It writes the legacy tables and figures to the configured extension directories. The revised results are stored separately under the linked directories above.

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
