
# Lucknow Airport Cloud-Base Prediction (RWY27)

This repository contains a Jupyter notebook workflow for preparing weather observations and forecasting cloud-base activity and height at Lucknow Airport runway 27 (RWY27). It covers data ingestion and quality checks, feature preparation, LSTM training, evaluation, inference, and MAE-improvement experiments.

## Model architecture

![Dual-Axis LSTM architecture with a shared learned representation and classification and regression heads](assets/dual-axis-lstm-architecture.png)

## Cloud-base forecasting (RWY27)

The CloudBase workflow forecasts the activity and height of **BASE1, BASE2, and BASE3** 30 minutes ahead. Inputs are sampled every 15 seconds; the model uses 120 input steps. Heights are represented in feet (up to 25,000 ft). The data split is chronological, and the imputer and scaler are fitted on the training split only.

The merged cloud-base source timeline contains **3,129,852 rows**. Sensor observations are aligned to the cloud timeline using the nearest timestamp within 15 seconds.

| Split | Rows | Share |
|---|---:|---:|
| Train | 2,150,169 | 68.70% |
| Validation | 489,837 | 15.65% |
| Test | 489,726 | 15.65% |

Target times are split chronologically. The source observations span 17 June 2024 to 5 January 2026; the train/validation boundary is 19 July 2025 and the validation/test boundary is 12 October 2025.


### Notebook 03: trained checkpoint and validation

The standard CloudBase checkpoint was selected using mean validation PR-AUC across the three layers. Its best mean validation PR-AUC was **0.69467** (BASE1: 0.97388; BASE2: 0.74018; BASE3: 0.36993). Notebook 04 selected per-layer activity thresholds by maximizing F1 on validation data only. The table includes the validation confusion counts:

| Layer | Threshold | Precision | Recall | F1 | True positive | False positive | False negative |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE1 | 0.67 | 0.9256 | 0.9039 | 0.9146 | 265,053 | 21,313 | 28,166 |
| BASE2 | 0.80 | 0.6390 | 0.8212 | 0.7188 | 119,687 | 67,605 | 26,051 |
| BASE3 | 0.90 | 0.3535 | 0.6467 | 0.4571 | 29,579 | 54,096 | 16,160 |

### Notebook 04: held-out test results

The thresholds above were applied to the held-out test split. Classification metrics below compare the model with a persistence baseline, which carries the current layer activity forward. PR-AUC and ROC-AUC summarize ranking over thresholds; precision, recall, and F1 use the listed model thresholds. Active counts are observed active-layer targets in the test set.

| Layer | Positive support | Prevalence | Model PR-AUC | Model ROC-AUC | Model precision | Model recall | Model F1 | Persistence PR-AUC | Persistence ROC-AUC | Persistence precision | Persistence recall | Persistence F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE1 | 120,274 | 24.6551% | 0.9039 | 0.9409 | 0.8968 | 0.7689 | 0.8280 | 0.7328 | 0.8881 | 0.8314 | 0.8314 | 0.8314 |
| BASE2 | 22,453 | 4.6027% | 0.5498 | 0.9482 | 0.6144 | 0.4627 | 0.5278 | 0.3434 | 0.7740 | 0.5687 | 0.5689 | 0.5688 |
| BASE3 | 4,376 | 0.8970% | 0.2246 | 0.9650 | 0.3789 | 0.2073 | 0.2679 | 0.1191 | 0.6652 | 0.3364 | 0.3364 | 0.3364 |

Confusion counts for both classifiers are shown below. TN is derived from the **489,726** test rows; the saved metrics report stores TP, FP, and FN directly.

| Layer | Model TP | Model FP | Model FN | Model TN | Persistence TP | Persistence FP | Persistence FN | Persistence TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE1 | 92,478 | 10,637 | 27,796 | 358,815 | 100,001 | 20,274 | 20,273 | 349,178 |
| BASE2 | 10,388 | 6,520 | 12,065 | 460,753 | 12,773 | 9,687 | 9,680 | 457,586 |
| BASE3 | 907 | 1,487 | 3,469 | 483,863 | 1,472 | 2,904 | 2,904 | 482,446 |

Height errors are reported in two ways. **Active-cloud MAE/RMSE** scores height only when the observed layer is active. **Operational-height MAE/RMSE** also includes inactive layers, represented as 25,000 ft. The comparison is against persistence:

| Layer | Active-height MAE: model / persistence | Active-height RMSE: model / persistence | Operational-height MAE: model / persistence | Operational-height RMSE: model / persistence |
|---|---:|---:|---:|---:|
| BASE1 | 3,865.8 ft (1,178.3 m) / 2,828.0 ft (862.0 m) | 5,555.5 ft (1,693.3 m) / 7,098.2 ft (2,163.5 m) | 1,721.9 ft (524.8 m) / 1,239.8 ft (377.9 m) | 5,083.6 ft (1,549.5 m) / 4,822.3 ft (1,469.8 m) |
| BASE2 | 3,239.4 ft (987.4 m) / 8,929.3 ft (2,721.7 m) | 4,467.8 ft (1,361.8 m) / 13,206.9 ft (4,025.5 m) | 736.0 ft (224.3 m) / 777.1 ft (236.9 m) | 3,731.9 ft (1,137.5 m) / 3,962.0 ft (1,207.6 m) |
| BASE3 | 2,952.2 ft (899.8 m) / 12,690.9 ft (3,868.2 m) | 3,568.4 ft (1,087.7 m) / 15,780.8 ft (4,810.0 m) | 191.0 ft (58.2 m) / 222.9 ft (67.9 m) | 1,909.7 ft (582.1 m) / 2,096.2 ft (638.9 m) |

The model has higher PR-AUC than persistence for every layer, but F1 at the selected thresholds is lower than persistence for BASE1–BASE3. Active-height MAE is also higher than persistence for BASE1, while operational-height MAE is lower than persistence for BASE2 and BASE3 but higher for BASE1. These different outcomes should be considered together; one metric alone does not establish operational readiness.

### Notebook 05: MAE improvement experiment

Notebook 05 tested MSE and Huber regression losses, different regression-loss weights, and additional BASE3 regression weighting. Each configuration trained for 7 epochs. The validation summary below reports the best macro PR-AUC and lowest macro active-height MAE observed in each run; those two best values need not occur at the same epoch.

| Experiment | Height loss | Regression weight | BASE3 regression multiplier | Best validation macro PR-AUC | Lowest validation macro active-height MAE |
|---|---|---:|---:|---:|---:|
| `mse_reference` | MSE | 2 | 1 | 0.6932 | 3,543.7 ft |
| `huber_weight_2` | Huber | 2 | 1 | 0.6945 | 3,111.6 ft |
| `huber_weight_4` | Huber | 4 | 1 | 0.6930 | 3,068.6 ft |
| `huber_base3_regression_weight_3` | Huber | 2 | 3 | 0.6952 | 3,198.9 ft |

The selected configuration was `huber_weight_4` at epoch 1: macro active-height MAE **3,068.6 ft**, with macro PR-AUC **0.6930**. This met the experiment’s PR-AUC guard: the selected value was within 0.02 of the grid-best 0.6952. The test split was held out during selection.

The table compares the selected experiment with the Notebook 03 checkpoint on the **same strictly time-aligned test windows** (15-second input cadence and target within 15 seconds of the intended 30-minute offset). MAE and RMSE are conditional on the observed layer being active:

| Layer | Active samples | Notebook 03 MAE | Experiment MAE | MAE reduction | Notebook 03 RMSE | Experiment RMSE |
|---|---:|---:|---:|---:|---:|---:|
| BASE1 | 117,036 | 3,851.9 ft (1,174.1 m) | 3,230.4 ft (984.6 m) | 16.1% | 5,566.6 ft (1,696.7 m) | 5,770.7 ft (1,758.9 m) |
| BASE2 | 22,036 | 3,190.0 ft (972.3 m) | 2,603.8 ft (793.6 m) | 18.4% | 4,423.2 ft (1,348.2 m) | 4,292.5 ft (1,308.4 m) |
| BASE3 | 4,376 | 2,952.2 ft (899.8 m) | 2,043.3 ft (622.8 m) | 30.8% | 3,568.4 ft (1,087.7 m) | 2,849.0 ft (868.4 m) |

On these matched windows, macro PR-AUC increased from **0.5617** for the Notebook 03 checkpoint to **0.5717** for the experiment. BASE1 MAE improved while its RMSE increased, indicating that its larger errors did not improve. Notebook 04's full test evaluation uses different windows/counts, so its values should not be directly compared with this experiment table. The experiment checkpoint is saved separately and does not replace the Notebook 03 checkpoint.

> **Reproducibility note:** the saved CloudBase test report identifies Lucknow RWY27, but Notebook 04 warns that cached cell outputs may be stale. Rerun the workflow and confirm the generated report before relying on notebook-displayed outputs for a new evaluation.

The reported height units use **1 ft = 0.3048 m**. Full-precision evaluation summaries are saved in `artifacts/reports/cloudbase_test_metrics.json` and `artifacts/cloudbase_mae_experiments/20261210_234636/final_test_metrics.json`; the row-level test predictions are in `artifacts/reports/cloudbase_test_predictions.csv`. These generated artifacts are excluded from Git by the repository's ignore rules.

## Repository contents

- `data/` — directory structure for local CloudBase inputs and generated train/validation/test data. Dataset files are not committed; add authorized source data locally before running the notebooks.
- `notebooks/` — the CloudBase workflow, from HIS consolidation through model evaluation and MAE experiments.
- `artifacts/` — directory structure for generated CloudBase checkpoints, scalers, reports, and experiment outputs. Generated artifacts are not committed.
- `CLOUD_BASE_Prediction_Instructions.md` — project-specific instructions for the CloudBase workflow.

## Notebook sequence

1. `00_CloudBase_HIS_to_CSV.ipynb` — consolidate CloudBase HIS data into CSV files.
2. `01_CloudBase_Ingestion_and_QC.ipynb` — ingest and quality-check RWY27 observations.
3. `02_CloudBase_Feature_Engineering.ipynb` — prepare features and chronological train/validation/test splits.
4. `03_CloudBase_LSTM_Training.ipynb` — train the BASE1–BASE3 dual-head LSTM checkpoint.
5. `04_CloudBase_Evaluation_and_Inference.ipynb` — select thresholds using validation data, evaluate on test data, and run inference.
6. `05_CloudBase_MAE_Improvement_Experiments.ipynb` — compare height-loss experiments and evaluate the selected experiment on aligned test windows.

Run the relevant workflow notebooks in sequence in a Jupyter environment. Review data and output paths before running them. Data and generated artifact files are intentionally excluded from Git; provide authorized inputs locally and run earlier notebooks to generate outputs needed by later steps.

## Data and intended use

The raw files contain airport weather observations. Follow the terms that apply to the original data source when using or redistributing those files. Model outputs are experimental and are not intended for operational aviation decisions.

## License

Original project materials are licensed under the MIT License; see [`LICENSE`](LICENSE). Any third-party data or materials remain subject to their applicable source terms.
