
# Automated Weather Observing System — Lucknow Airport Dual-Axis LSTM

This repository contains Jupyter notebooks for exploring a data-preparation and LSTM forecasting workflow for Lucknow Airport. The notebooks focus on **VERVIS (vertical visibility)** and include ingestion, quality checks, feature preparation, model experiments, evaluation, and overfitting-reduction experiments.

## Model architecture

![Dual-Axis LSTM architecture with a shared learned representation and classification and regression heads](assets/dual-axis-lstm-architecture.png)

## Dataset overview

The processed dataset contains **3,129,732 observations** distributed across chronological training, validation, and test splits.

| Split | Observations | VERVIS-active targets | VERVIS-inactive targets | Active prevalence |
|---|---:|---:|---:|---:|
| Train | 2,223,202 | 45,299 | 2,177,903 | ~2.04% |
| Validation | 529,920 | 2,714 | 527,206 | ~0.51% |
| Test | 376,610 | 27,571 | 349,039 | ~7.32% |
| **Total** | **3,129,732** | **75,584** | **3,054,148** | **~2.41%** |

### Chronological split

The dataset is split chronologically to keep validation and test periods later than the training period.

| Split | Date range |
|---|---|
| Train | 17 June 2024 – 31 July 2025 |
| Validation | 1 August 2025 – 31 October 2025 |
| Test | 1 November 2025 – 5 January 2026 |

## Model evaluation

The handwritten evaluation summary reports the following classification results:

| Metric | Reported value |
|---|---:|
| Classification accuracy | **96.24%** |
| True positives (TP) | 20,714 |
| True negatives (TN) | 339,925 |
| False positives (FP) | 7,321 |
| False negatives (FN) | 6,751 |

### VERVIS regression performance

For active VERVIS predictions, the LSTM regression head achieved the following errors:

| Metric | LSTM |
|---|---:|
| Mean Absolute Error (MAE) | **537.4 ft** |
| Root Mean Squared Error (RMSE) | **861.1 ft** |

The regression metrics measure the prediction error in vertical visibility height (feet), evaluated on active VERVIS samples.

> **Data-count note:** The handwritten confusion-matrix counts sum to 374,711, which is 1,899 fewer than the listed test split size (376,610). Also, TP + FN = 27,465, which is 106 fewer than the test active-target count (27,571). The accuracy above is the value recorded in the handwritten summary; these count discrepancies should be reconciled against the evaluation notebook/output before treating the metrics as final.

## Overfitting-reduction experiments

Experiments were conducted to investigate generalization by modifying model capacity and regularization.

| Experiment | Hidden size | Dropout | Weight decay | Best validation PR-AUC |
|---|---:|---:|---:|---:|
| Original baseline | 128 | 0.2 | 0.0001 | 0.017519 |
| Increased dropout | 128 | 0.4 | 0.0001 | 0.017008 |
| Increased weight decay | 128 | 0.2 | 0.001 | 0.016078 |
| Reduced hidden size | 64 | 0.2 | 0.0001 | 0.019015 |
| Reduced size + increased dropout | 64 | 0.4 | 0.0001 | **0.019578** |

The best experiment so far—**hidden size 64 with dropout 0.4**—improved validation PR-AUC by approximately **11.75% relative to the original baseline**. These results are from experiments and should be verified across additional random seeds before drawing firm conclusions. The test split should remain reserved for final evaluation.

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
