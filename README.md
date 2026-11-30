# Automated Weather Observing System — Lucknow Airport Dual-Axis LSTM

This repository contains Jupyter notebooks for exploring a data-preparation and LSTM forecasting workflow for Lucknow Airport. The notebooks focus on the **VERVIS (vertical visibility)** target and include ingestion, quality checks, feature preparation, model experiments, and evaluation.

## Model architecture

![Dual-Axis LSTM architecture with a shared learned representation and classification and regression heads](assets/dual-axis-lstm-architecture.png)

## Repository contents

- `data/` — directory structure for local input data. Data files are not committed; add authorized source files locally before running the notebooks.
- `notebooks/` — the project workflow, from raw-file consolidation through model evaluation and experiments.
- `artifacts/` — directory structure for locally generated checkpoints, scalers, reports, and experiment outputs. Artifact files are not committed.
- `file_full_form.md` — explanations of selected sensor fields and aviation terms.

## Notebook sequence

1. `00_HIS_to_CSV_Consolidation.ipynb` — consolidate raw HIS data into CSV files.
2. `01_Data_Ingestion_and_QC.ipynb` — ingest and quality-check the observations.
3. `02_Feature_Engineering_and_Split.ipynb` — prepare model features and data splits.
4. `03_LSTM_Training_and_Tuning.ipynb` — train and tune LSTM models.
5. `04_Evaluation_and_Inference.ipynb` — evaluate models and run inference.
6. `05_Overfitting_Improvement_Experiments.ipynb` — run experiments intended to improve generalization.

Open the notebooks in sequence in a Jupyter environment. Review any data and output paths in a notebook before running it. The data and artifact files are intentionally excluded from Git, so provide the required inputs locally and run earlier notebooks to generate outputs needed by later steps.

## Data and use

The raw files contain airport weather sensor observations. Follow the terms that apply to the original data source when using or redistributing those files. Model outputs are experimental and are not intended for operational aviation decisions.

## License

Original project materials are licensed under the MIT License; see [`LICENSE`](LICENSE). Any third-party data or materials remain subject to their applicable source terms.
