# Repository layout

| Path | Role in the manuscript |
| --- | --- |
| `codes/*.ipynb` | Original dataset preparation, embedding extraction, training and analysis source |
| `codes/results/embeddings/` | Precomputed train, validation and test matrices (Git LFS) and item metadata |
| `codes/results/classical_models/` | Original P1 per-item predictions, selected hyperparameters and corpus-level statistics |
| `codes/results/analysis_outputs_models/` | Original classical and zero-shot P1 benchmark predictions and summaries |
| `extension/data/` | Split IDs, corpus labels, document lengths and source references |
| `extension/results/` | Saved P1 refit, P2, calibration, selective classification and error analysis artifacts |
| `extension/figures/` | PDFs corresponding to the manuscript figures |
| `extension/tables/` | LaTeX exports of the saved results |

See the [manuscript index](FIGURES.md) for links by table and figure number.
