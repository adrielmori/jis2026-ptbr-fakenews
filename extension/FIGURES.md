# JIS 2027 manuscript artifacts

The links follow the figure and table numbering of the manuscript. The plotting scripts generate separate PDFs for the individual panels of Figures 10–12. Tables 1–2 are the related-work comparison and the description of the protocols in the manuscript.

## Figures

| Manuscript | Saved PDF |
| --- | --- |
| 1. Corpora and document lengths | [Corpus overview](figures/baseline/fig_b01_corpus_overview.pdf) |
| 2. Train, validation and test splits | [Split composition](figures/baseline/fig_b02_split_composition.pdf) |
| 3. P1 encoder and classifier results | [Validation and test heatmaps](figures/baseline/fig_b03_table4_heatmaps.pdf) |
| 4. Encoder versus classifier spread | [Per-corpus spread](figures/baseline/fig_b12_embedding_vs_classifier_spread.pdf) |
| 5. Ranking of classical and zero-shot models | [Ranking and bootstrap intervals](figures/baseline/fig_b05_model_ranking_ci.pdf) |
| 6. Class-wise F1 and MCC | [Per-class F1 and MCC](figures/baseline/fig_b06_class_f1_mcc.pdf) |
| 7. P1 versus P2 by corpus | [Transfer gap by corpus](figures/fig_indist_vs_lodo_by_corpus.pdf) |
| 8. P1 versus P2 by pipeline and corpus | [Transfer gap heatmap](figures/fig_lodo_delta_heatmap.pdf) |
| 9. Full and volume-balanced P2 | [Comparison by corpus](figures/fig_lodo_balanced_vs_full.pdf) |
| 10. Reliability | [P1](figures/fig_reliability_indist.pdf), [P2](figures/fig_reliability_lodo.pdf) |
| 11. Risk and coverage | [P1](figures/fig_risk_coverage_indist.pdf), [P2](figures/fig_risk_coverage_lodo.pdf) |
| 12. Coverage and covered macro-F1 for Albertina-900M with RBF-SVM | [P1](figures/fig_coverage_f1_indist_albertina_ptbr_900m__svc_rbf.pdf), [P2](figures/fig_coverage_f1_lodo_albertina_ptbr_900m__svc_rbf.pdf) |
| 13. Coverage at macro-F1 ≥ 0.90 | [Coverage by corpus and pipeline](figures/fig_triage_coverage_90.pdf) |
| 14. UMAP and P2 errors | [Facets by corpus](figures/fig_umap_small_multiples.pdf) |

## Tables

| Manuscript | Data or LaTeX source |
| --- | --- |
| 3. Corpus counts and document lengths by class | [Counts and means](results/baseline/corpus_lengths_by_class.csv) |
| 4–5. Best P1 configuration per encoder and encoder averages | [P1 model results](../codes/results/classical_models/classical_models_results.csv) |
| 6. P1 mean corpus macro-F1 by encoder and classifier | [P1 test matrix](../codes/results/classical_models/statistical_tests/test_classifier_embedding_mean_macro_f1.csv) |
| 7. P1 results by corpus | [P1 per-corpus test matrix](../codes/results/classical_models/statistical_tests/test_macro_f1_by_dataset_model.csv) |
| 8. P1 Friedman and post-hoc tests | [P1 test statistics](tables/baseline/tab_b04_friedman_holm_test.tex) |
| 9. P2 transfer gap by corpus | [Transfer gap summary](tables/tab_lodo_by_dataset.tex) |
| 10. P2 mean corpus macro-F1 by encoder and classifier | [P2 results matrix](tables/tab_lodo_by_pipeline.tex) |
| 11. Full and volume-balanced P2 | [Balanced results](results/lodo/lodo_balanced_by_dataset.csv) |
| 12. P2 Friedman and post-hoc tests | [P2 test statistics](tables/tab_lodo_stats.tex) |
| 13. Calibration under P1 and P2 | [Calibration metrics](results/calibration/calibration_metrics.csv) |
| 14–15. Selective classification and per-corpus triage | [Thresholds, coverage and intervals](results/calibration/triage_summary.csv) |
| 16. High-confidence errors | [Rates by corpus and class](results/errors/high_confidence_error_rates.csv) |
