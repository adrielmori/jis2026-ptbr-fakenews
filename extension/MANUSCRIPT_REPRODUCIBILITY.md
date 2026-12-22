# Suggested manuscript wording — revision snapshot

Use the revision snapshot at [jis2027-review-p2-p3](https://github.com/adrielmori/jis2026-ptbr-fakenews/tree/jis2027-review-p2-p3), which identifies the commit containing the complete P2 and P3 revision package. This is draft replacement text for the editable manuscript.

## Section 4.2 — Reproducibility

The reference implementation, frozen embeddings, aligned corpus and split metadata, selected hyperparameters, per-item predictions, and aggregate results are available in the revision snapshot of the JIS reproducibility repository (https://github.com/adrielmori/jis2026-ptbr-fakenews/tree/jis2027-review-p2-p3). The snapshot includes the original experiments and the revised P2 (nested corpus-grouped hyperparameter selection) and P3 (validation-selected operating thresholds). The README documents the Python environment, Git LFS requirements, commands, random seeds, data sources, and input and output paths for each protocol. The revised results include inner validation scores, partition assignments or group plans, frozen thresholds, test metrics, and figures. The downstream experiments can be reproduced from the stored embeddings and metadata. Reconstructing the original text collection or extracting new embeddings requires obtaining the source corpora under their respective access and licensing conditions.

## Declarations — Data and code availability

The code, frozen embeddings (Git LFS), corpus and split metadata, per-instance predictions and summarized results for the revised experiments are available at https://github.com/adrielmori/jis2026-ptbr-fakenews/tree/jis2027-review-p2-p3. The README links the original and revised outputs and describes the computational environment and access conditions. The raw corpora should be obtained from the original sources cited in the repository, according to the applicable terms of use. The study is computational and did not recruit human participants.
