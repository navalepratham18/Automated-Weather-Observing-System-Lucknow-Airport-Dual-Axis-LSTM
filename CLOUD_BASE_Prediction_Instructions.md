# Complete Implementation Guide: Dual-Head LSTM Pipeline for 3-Layer Cloud Base Forecasting (`BASE1`, `BASE2`, `BASE3`)

This document provides complete, end-to-end instructions to build five Jupyter notebooks that adapt the Guwahati Airport (Runway 02) **Dual-Head LSTM** pipeline to predict **`BASE1 (FT)`, `BASE2 (FT)`, and `BASE3 (FT)`** **30 minutes (120 time steps at 15s cadence) into the future**. BASE4 remains in the raw/preprocessing data, but is excluded from both the model inputs and outputs because the processed targets contain no active BASE4 examples.

---

## 1. Domain Logic & Problem Formulation

### A. Why Dual-Head LSTM for Cloud Layers?

In Vaisala ceilometer logs (`CLOUD_RWY02_*.his`), cloud base heights (`BASE1`–`BASE4`) are **conditional, ordered variables** (`BASE1 <= BASE2 <= BASE3 <= BASE4`). This model forecasts only BASE1–BASE3; BASE4 is not modeled because its processed targets have no active examples:
* When a cloud layer exists, `BASEk (FT)` reports its height (`< 25,000 ft`).
* When no cloud layer exists at level $k$ (clear sky at that altitude), `BASEk (FT)` is blank (`NaN`).
* When fog or heavy precipitation obscures the sky, `VERVIS (FT)` is reported instead of distinct cloud bases.

To model both **cloud layer occurrence** and **cloud base altitude** without distorting gradients, the Dual-Head LSTM outputs **6 values per 120-step input window** (2 outputs per modeled cloud layer $k \in \{1, 2, 3\}$ at $t + 30\text{ min}$):
1. **Classification Head (`logits`, shape `[batch, 3]`):** Predicts the probability $p_k \in [0, 1]$ that a distinct cloud layer $k$ (`< 25,000 ft`) is present at $t + 30\text{ min}$.
2. **Regression Head (`predicted_heights`, shape `[batch, 3]`):** Predicts the normalized height $\hat{y}_k \in [0, 1]$ (`height_ft / 25000.0`), trained via **Per-Layer Masked MSE Loss** (loss is computed only on samples where layer $k$ is actually active at $t + 30\text{ min}$).
3. **Operational Clear-Sky Default (`25,000 ft`):** During evaluation and inference, when $p_k < \text{threshold}_k$ (no cloud layer $k$ predicted) and no `VERVIS` obscuration is active, `BASEk` is assigned **`25,000.0 ft`** (clear sky).

---

### B. Rule 1: Sensor-ON Clear-Sky `25,000 ft` Imputation for Missing `BASE1–4`
Missing values in `BASE1`–`BASE4` have two completely different physical meanings depending on sensor health:
1. **Sensor OFF / Unhealthy (`cloud_sensor_on == 0`):** Leave `BASE1`–`BASE4` as `NaN` (handled later by `SimpleImputer`). Never fill sensor outages with `25,000 ft`.
2. **Sensor ON (`cloud_sensor_on == 1`) and `BASEk (FT)` is Missing:**
   * **Clear-Sky Qualification:** If `VERVIS (FT)` is `NaN` (no fog/vertical obscuration), `DETSTAT == 0` (ceilometer reports no significant cloud detected), `OCTAk` is `NaN` or `0`, `RAIN INTENSITY (MM/H) <= 0`, and `VISIBILITY 10A >= 5000 m`, then the sky at level $k$ is confirmed clear $\rightarrow$ fill missing `BASEk (FT)` with **`25000.0` ft** (`basek_scaled = 1.0`, `basek_active = 0.0`).
   * **Obscured / Non-Clear Qualification:** If `VERVIS (FT)` is active (fog/heavy rain blocking the laser) or `DETSTAT != 0`, leave `BASEk (FT)` as `NaN` (`basek_active = 0.0`) rather than falsely labeling fog as a `25,000 ft` clear sky.

---

### C. Rule 2: Relationship & Missing-Value Handling for `OCTA1–4`
* **Physical Pairing:** `OCTAk` (`0–8` oktas) is the sky coverage fraction specifically paired 1-to-1 with `BASEk (FT)` for $k \in \{1, 2, 3, 4\}$.
* **Why `OCTA1–4` Are Essential:** When a lower layer has `OCTA1 = 7` or `8` (broken/overcast), the lower cloud deck physically blocks the ceilometer laser from detecting higher layers (`BASE2`–`BASE4`). Including `OCTA1–4` teaches the LSTM whether upper layers disappeared due to *clearing skies* or *laser attenuation by a lower overcast deck*.
* **How to Handle Missing `OCTAk` ($k \in \{1, 2, 3, 4\}$):**
  1. **Sensor OFF (`cloud_sensor_on == 0`):** Leave `OCTAk` as `NaN` (handled by `SimpleImputer`).
  2. **Sensor ON (`cloud_sensor_on == 1`) and `BASEk (FT)` is Missing (no cloud at layer $k$):** Fill `OCTAk` with **`0.0`** (0 oktas = clear at layer $k$).
  3. **Sensor ON (`cloud_sensor_on == 1`) and `BASEk (FT)` is Present (`< 25,000 ft`):** Forward-fill `OCTAk` up to `20` steps (5 minutes) within continuous time segments to bridge sky-condition startup lag; if still `NaN` at the start of a segment, fill with **`1.0`** (minimum non-zero okta) so the model never sees a cloud height with `0` oktas.

---

## 2. Strict Feature Selection (Only Correlating Features)

Do **not** include non-correlating runway/hardware columns (`RVR`, `MOR`, `BLINS`, `CROSSARM TEMP`, `FDALARM`, `QFE`, `QFF`, `CW2A`, `HW2A`, `TYPE1–4`, `INSTANT 1ST/2ND/3RD CLOUD`).

### A. Raw Columns to Extract from `.his` Files (4 Sensors Only; Drop `vis`)
* **`cloud` (`CLOUD_RWY02_*.his`):** `CREATEDATE`, `SITE`, `VERVIS (FT)`, `ST`, `DETSTAT`, `CLOUDBASE (FT)`, `BASE1 (FT)`, `BASE2 (FT)`, `BASE3 (FT)`, `BASE4 (FT)`, `OCTA1`, `OCTA2`, `OCTA3`, `OCTA4`, `STATUS`, `CLOUD DATA A`, `CLOUD DATA B`
* **`ptu` (`PTU_RWY02_*.his`):** `CREATEDATE`, `PAINS (HPA)`, `QNH AERODROME (HPA)`, `TEMP (°C)`, `RH (%)`, `DEWPOINT (°C)`
* **`pw` (`PW_RWY02_*.his`):** `CREATEDATE`, `VISIBILITY 10A`, `WMOINS`, `RAIN INTENSITY (MM/H)`, `BACKGROUND LUMINANCE (CD/M²)`
* **`wind` (`WIND_RWY02_KT_*.his`):** `CREATEDATE`, `WS2A (KT)`, `WS10A (KT)`, `WD2A`, `GUST_SPEED (KT)`

### B. Exact 39 Input Features Locked for Training

| Group | Feature Names | Count | Meteorological Role |
| :--- | :--- | :---: | :--- |
| **Cloud Layer State** | `base1_active`, `base2_active`, `base3_active`, `base4_active` | 4 | Flags active cloud layer (`< 25,000 ft`) vs. clear sky (`25,000 ft`) |
| **Cloud Altitudes** | `base1_scaled`, `base2_scaled`, `base3_scaled`, `base4_scaled`, `cloudbase_scaled` | 5 | Normalized heights in `[0, 1]` (`1.0` = `25,000 ft` clear sky) |
| **Cloud Cover & Obscuration** | `OCTA1`, `OCTA2`, `OCTA3`, `OCTA4`, `total_oktas`, `vervis_active`, `cloud_sensor_on` | 7 | Layer coverage, laser beam blocking, fog obscuration, sensor state |
| **Thermodynamics & LCL** | `TEMP (°C)`, `DEWPOINT (°C)`, `RH (%)`, `PAINS (HPA)`, `QNH AERODROME (HPA)`, `dewpoint_spread`, `lcl_ft`, `lcl_diff_15m`, `lcl_diff_30m`, `rh_diff_15m`, `pressure_diff_30m` | 11 | Lifting Condensation Level (`400 * spread`), saturation deficit & tendency |
| **Wind & Turbulence** | `WS2A (KT)`, `WS10A (KT)`, `GUST_SPEED (KT)`, `wind_sin`, `wind_cos` | 5 | Boundary-layer mixing & Brahmaputra valley orographic lift |
| **Weather & Radiation** | `VISIBILITY 10A`, `RAIN INTENSITY (MM/H)`, `BACKGROUND LUMINANCE (CD/M²)`, `is_wmo_precip` | 4 | Sub-cloud evaporation/lowering & daytime solar convection |
| **Cyclical Time** | `sin_tod`, `cos_tod`, `sin_doy`, `cos_doy` | 4 | Diurnal convective lifting & monsoon seasonality |
| **Total** | | **40** | *(Exact list locked in `feature_cols.json`)* |

---

## 3. Step-by-Step Notebook Creation Guide

Create five new notebooks in your project directory:
1. `00_CloudBase_HIS_to_CSV.ipynb`
2. `01_CloudBase_Ingestion_and_QC.ipynb`
3. `02_CloudBase_Feature_Engineering.ipynb`
4. `03_CloudBase_LSTM_Training.ipynb`
5. `04_CloudBase_Evaluation_and_Inference.ipynb`

---

### Notebook 1: `00_CloudBase_HIS_to_CSV.ipynb`
Clone `00_HIS_to_CSV_Consolidation.ipynb` and apply these exact edits:

1. **Update Output Folder & Sensor List:**
   ```python
   RAW_CSV_DIR = PROJECT_ROOT / "data" / "raw_csv_cloudbase"
   RAW_CSV_DIR.mkdir(parents=True, exist_ok=True)

   SENSOR_FILE_PREFIXES = {
       "cloud": "CLOUD_RWY02_*.his",
       "ptu": "PTU_RWY02_*.his",
       "pw": "PW_RWY02_*.his",
       "wind": "WIND_RWY02_KT_*.his",
   }
   ```
2. **Set `selected_raw_columns` (Strictly Correlating Columns):**
   ```python
   selected_raw_columns = {
       "cloud": [
           "CREATEDATE", "SITE", "VERVIS (FT)", "ST", "DETSTAT",
           "CLOUDBASE (FT)", "BASE1 (FT)", "BASE2 (FT)", "BASE3 (FT)", "BASE4 (FT)",
           "OCTA1", "OCTA2", "OCTA3", "OCTA4",
           "STATUS", "CLOUD DATA A", "CLOUD DATA B",
       ],
       "ptu": [
           "CREATEDATE", "PAINS (HPA)", "QNH AERODROME (HPA)",
           "TEMP (°C)", "RH (%)", "DEWPOINT (°C)",
       ],
       "pw": [
           "CREATEDATE", "VISIBILITY 10A", "WMOINS",
           "RAIN INTENSITY (MM/H)", "BACKGROUND LUMINANCE (CD/M²)",
       ],
       "wind": [
           "CREATEDATE", "WS2A (KT)", "WS10A (KT)", "WD2A", "GUST_SPEED (KT)",
       ],
   }
   ```
3. Run all cells and confirm `cloud_rwy02.csv`, `ptu_rwy02.csv`, `pw_rwy02.csv`, and `wind_rwy02.csv` are written.

---

### Notebook 2: `01_CloudBase_Ingestion_and_QC.ipynb`
Clone `01_Data_Ingestion_and_QC.ipynb` and apply these exact edits:

1. **Update File Paths:**
   ```python
   RAW_CSV_DIR = PROJECT_ROOT / "data" / "raw_csv_cloudbase"
   INTERIM_DIR = PROJECT_ROOT / "data" / "interim_cloudbase"
   INTERIM_DIR.mkdir(parents=True, exist_ok=True)
   INTERIM_PATH = INTERIM_DIR / "01_cloudbase_merged.parquet"
   METADATA_PATH = INTERIM_DIR / "01_cloudbase_metadata.json"
   ```
2. **Preserve `cloud_sensor_on` & Never Forward-Fill `BASE1–4`:**
   In the `load-cloud-and-qc` cell:
   ```python
   height_cols = ["BASE1 (FT)", "BASE2 (FT)", "BASE3 (FT)", "BASE4 (FT)", "CLOUDBASE (FT)", "VERVIS (FT)"]
   for col in height_cols:
       cloud_df[col] = pd.to_numeric(cloud_df[col], errors="coerce").astype(np.float32)

   # Record exact sensor ON/OFF status before masking unhealthy rows
   cloud_df["cloud_sensor_on"] = healthy.astype(np.float32)

   # Mask all sensor readings when ceilometer is OFF / unhealthy
   cloud_feature_columns = [
       c for c in cloud_df.columns
       if c not in {"CREATEDATE", "SITE", "ST_cloud", "STATUS", "CLOUD DATA A", "CLOUD DATA B", "cloud_sensor_on"}
   ]
   cloud_df.loc[~healthy, cloud_feature_columns] = np.nan

   # Short-gap forward fill ONLY for DETSTAT and OCTA1-4 (up to 4 steps = 60s), NEVER cloud base heights
   qc_fill_cols = ["DETSTAT", "OCTA1", "OCTA2", "OCTA3", "OCTA4"]
   gap_group = cloud_df["CREATEDATE"].diff().gt(pd.Timedelta(seconds=15)).cumsum()
   cloud_df.loc[~healthy, qc_fill_cols] = (
cloud_df.groupby(gap_group, sort=False)[qc_fill_cols].ffill(limit=4).loc[~healthy, qc_fill_cols]
)
```
3. **Merge Only `("pw", "ptu", "wind")` & Save `MAX_CLOUD_SCALE = 25000.0`:**
* Remove `"vis"` from the sensor merge loop.
* Print summary statistics for `BASE1 (FT)` through `BASE4 (FT)` and write `MAX_CLOUD_SCALE = 25000.0` into `01_cloudbase_metadata.json`.

---

### Notebook 3: `02_CloudBase_Feature_Engineering.ipynb`
Clone `02_Feature_Engineering_and_Split.ipynb` and apply these exact edits:

1. **Update Paths & Load `MAX_CLOUD_SCALE`:**
```python
INTERIM_PATH = PROJECT_ROOT / "data" / "interim_cloudbase" / "01_cloudbase_merged.parquet"
METADATA_PATH = PROJECT_ROOT / "data" / "interim_cloudbase" / "01_cloudbase_metadata.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_cloudbase"
SCALER_DIR = PROJECT_ROOT / "artifacts" / "scalers_cloudbase"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
SCALER_DIR.mkdir(parents=True, exist_ok=True)

MAX_CLOUD_SCALE = np.float32(metadata.get("max_cloud_scale", 25000.0))
```
2. Apply Sensor-ON Clear-Sky 25,000 ft Rule & Missing OCTA1–4 Rule:
```python
sensor_on = merged["cloud_sensor_on"] == 1.0
no_obscuration = merged["VERVIS (FT)"].isna()
clear_detstat = merged["DETSTAT"] == 0
no_precip = merged["RAIN INTENSITY (MM/H)"].fillna(0.0) <= 0.0
good_vis = merged["VISIBILITY 10A"].fillna(10000.0) >= 5000.0

# True when sensor is ON and corroborating meteorological evidence confirms clear sky
clear_sky_condition = sensor_on & no_obscuration & clear_detstat & no_precip & good_vis

gap_group = merged["CREATEDATE"].diff().gt(pd.Timedelta(seconds=15)).cumsum()

for k in (1, 2, 3, 4):
    raw_col = f"BASE{k} (FT)"
    octa_col = f"OCTA{k}"

    # --- A. Missing OCTAk Handling ---
    # 1. Sensor ON + no cloud at layer k -> 0.0 oktas
    no_layer_k = sensor_on & merged[raw_col].isna()
    merged.loc[no_layer_k, octa_col] = merged.loc[no_layer_k, octa_col].fillna(np.float32(0.0))

    # 2. Sensor ON + cloud layer k present -> short ffill (up to 5 min) then 1.0 okta fallback
    has_layer_k = sensor_on & merged[raw_col].notna()
    ffilled_octa = merged.groupby(gap_group, sort=False)[octa_col].ffill(limit=20)
    merged.loc[has_layer_k & merged[octa_col].isna(), octa_col] = ffilled_octa
    merged.loc[has_layer_k & merged[octa_col].isna(), octa_col] = np.float32(1.0)
    merged[octa_col] = merged[octa_col].clip(0.0, 8.0).astype(np.float32)

    # --- B. Cloud Layer Presence & Clear-Sky 25,000 ft Imputation ---
    layer_clear = clear_sky_condition & (merged[octa_col] == 0.0)
    merged[f"base{k}_active"] = (
        merged[raw_col].notna() & (merged[raw_col] < MAX_CLOUD_SCALE)
    ).astype(np.float32)

    filled_base = merged[raw_col].copy()
    filled_base.loc[filled_base.isna() & layer_clear] = MAX_CLOUD_SCALE
    merged[f"base{k}_filled_ft"] = filled_base.astype(np.float32)
    merged[f"base{k}_scaled"] = (filled_base.fillna(0.0) / MAX_CLOUD_SCALE).clip(0.0, 1.0).astype(np.float32)

# Same clear-sky 25,000 ft rule for CLOUDBASE (FT)
cb_filled = merged["CLOUDBASE (FT)"].copy()
cb_filled.loc[cb_filled.isna() & clear_sky_condition] = MAX_CLOUD_SCALE
merged["cloudbase_scaled"] = (cb_filled.fillna(0.0) / MAX_CLOUD_SCALE).clip(0.0, 1.0).astype(np.float32)

okta_cols = ["OCTA1", "OCTA2", "OCTA3", "OCTA4"]
merged["total_oktas"] = merged[okta_cols].sum(axis=1, min_count=4).clip(0.0, 8.0).astype(np.float32)
merged["vervis_active"] = merged["VERVIS (FT)"].notna().astype(np.float32)
```
3. Compute Thermodynamics (LCL), Wind, Weather & Cyclical Time Features:
```python
merged["dewpoint_spread"] = merged["TEMP (°C)"] - merged["DEWPOINT (°C)"]
merged["lcl_ft"] = (np.float32(400.0) * merged["dewpoint_spread"]).clip(lower=0.0)

g = merged.groupby(gap_group, sort=False)
merged["lcl_diff_15m"] = g["lcl_ft"].diff(60)
merged["lcl_diff_30m"] = g["lcl_ft"].diff(120)
merged["rh_diff_15m"] = g["RH (%)"].diff(60)
merged["pressure_diff_30m"] = g["PAINS (HPA)"].diff(120)
del g, gap_group

merged["wind_sin"] = np.sin(np.deg2rad(merged["WD2A"])).astype(np.float32)
merged["wind_cos"] = np.cos(np.deg2rad(merged["WD2A"])).astype(np.float32)
merged["is_wmo_precip"] = merged["WMOINS"].between(50, 99).astype(np.float32)

dt = merged["CREATEDATE"]
sec = dt.dt.hour * 3600 + dt.dt.minute * 60 + dt.dt.second
merged["sin_tod"] = np.sin(2 * np.pi * sec / 86400.0).astype(np.float32)
merged["cos_tod"] = np.cos(2 * np.pi * sec / 86400.0).astype(np.float32)
merged["sin_doy"] = np.sin(2 * np.pi * dt.dt.dayofyear / 365.25).astype(np.float32)
merged["cos_doy"] = np.cos(2 * np.pi * dt.dt.dayofyear / 365.25).astype(np.float32)
```
4. Create the 8 Future Targets (FORECAST_STEPS = 120):
```python
for k in (1, 2, 3, 4):
    future_active = merged[f"base{k}_active"].shift(-FORECAST_STEPS)
    future_height = merged[f"base{k}_filled_ft"].shift(-FORECAST_STEPS)
    merged[f"target_base{k}_active"] = future_active.fillna(0.0).astype(np.float32)
    merged[f"target_base{k}_height"] = (future_height.fillna(0.0) / MAX_CLOUD_SCALE).clip(0.0, 1.0).astype(np.float32)

merged["TARGET_TIME"] = dt.shift(-FORECAST_STEPS)
merged = merged.loc[merged["TARGET_TIME"].notna()].reset_index(drop=True)
```
5. Lock Exact feature_cols (40 Features), Split Chronologically (70/15/15) & Scale:
```python
feature_cols = [
    "base1_active", "base1_scaled",
    "base2_active", "base2_scaled",
    "base3_active", "base3_scaled",
    "base4_active", "base4_scaled",
    "cloudbase_scaled",
    "OCTA1", "OCTA2", "OCTA3", "OCTA4", "total_oktas",
    "vervis_active", "cloud_sensor_on",
    "TEMP (°C)", "DEWPOINT (°C)", "RH (%)", "PAINS (HPA)", "QNH AERODROME (HPA)",
    "dewpoint_spread", "lcl_ft", "lcl_diff_15m", "lcl_diff_30m", "rh_diff_15m", "pressure_diff_30m",
    "WS2A (KT)", "WS10A (KT)", "GUST_SPEED (KT)", "wind_sin", "wind_cos",
    "VISIBILITY 10A", "RAIN INTENSITY (MM/H)", "BACKGROUND LUMINANCE (CD/M²)", "is_wmo_precip",
    "sin_tod", "cos_tod", "sin_doy", "cos_doy",
]

```
	• Fit SimpleImputer(strategy="median") and RobustScaler() only on train_df[feature_cols], transform train, val, and test, and save 02_train.parquet, 02_val.parquet, 02_test.parquet, robust_scaler.joblib, median_imputer.joblib, and feature_cols.json.

Notebook 4: 03_CloudBase_LSTM_Training.ipynb

The processed data has no active BASE4 targets, so train this checkpoint for BASE1–BASE3 only. Keep the 40-feature preprocessing artifact unchanged, but remove `base4_active` and `base4_scaled` from the model input list in this notebook, leaving 38 inputs. Update the training model to three cloud outputs:
1. Update Paths:
	• Read from PROJECT_ROOT / "data" / "processed_cloudbase" and save model artifacts to PROJECT_ROOT / "artifacts" / "models_cloudbase".
2. Update LazyCloudBaseDataset:
```python
ACTIVE_COLS = [f"target_base{k}_active" for k in (1, 2, 3)]
HEIGHT_COLS = [f"target_base{k}_height" for k in (1, 2, 3)]

```
	• Load target_active as shape (N, 3) and target_height as shape (N, 3).
3. Update CloudBaseDualHeadLSTM (3 Outputs per Head):
```python
class CloudBaseDualHeadLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.classification_head = nn.Linear(hidden_size, 3)
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, sequence):
        recurrent_output, _ = self.lstm(sequence)
        final_state = self.layer_norm(recurrent_output[:, -1, :])
        logits = self.classification_head(final_state)         # (B, 3)
        predicted_heights = self.regression_head(final_state)  # (B, 3)
        return logits, predicted_heights
```
4. Per-Layer pos_weight (Shape (3,)) & Per-Layer Masked MSE Loss:
```python
pos_counts = train_active_selected.sum(axis=0)        # shape (3,)
neg_counts = len(train_active_selected) - pos_counts  # shape (3,)
raw_pos_weights = neg_counts / np.maximum(pos_counts, 1.0)
POS_WEIGHT = torch.tensor(np.minimum(raw_pos_weights, 50.0), dtype=torch.float32, device=DEVICE)

def multi_layer_dual_head_loss(logits, predicted_heights, active, target_heights, pos_weight):
    cls_loss = nn.functional.binary_cross_entropy_with_logits(
        logits.float(), active.float(), pos_weight=pos_weight, reduction="mean"
    )

    active_mask = active.bool()
    sq_err = (predicted_heights.float() - target_heights.float()).square()
    layer_mses = []
    for k in range(3):
        mask_k = active_mask[:, k]
        if mask_k.any():
            layer_mses.append(sq_err[mask_k, k].mean())
    reg_loss = torch.stack(layer_mses).mean() if layer_mses else torch.tensor(0.0, device=logits.device)

    total_loss = cls_loss + 2.0 * reg_loss
    return total_loss, cls_loss, reg_loss
```
5. Checkpoint Selection:
	• Compute average_precision_score(y_true[:, k], y_score[:, k]) for BASE1–BASE3, each of which has both active and inactive targets in the training and validation windows. Select checkpoints using the mean macro PR-AUC across these three layers. BASE4 is not an output of this training model because it has no active training examples.

Notebook 5: 04_CloudBase_Evaluation_and_Inference.ipynb

Clone 04_Evaluation_and_Inference.ipynb and update for the three outputs of Notebook 03. Use the checkpoint's 38 `feature_cols` and three output layers; a four-output evaluation model is incompatible.
1. Per-Layer Threshold Optimization (Validation Split Only):
	• Find optimal F1 thresholds OPERATIONAL_THRESHOLDS = [t1, t2, t3] independently on 02_val.parquet and save to cloudbase_operational_thresholds.json.
2. Physical Post-Processing (Monotonic Ordering + 25,000 ft Clear-Sky Default):
	• For each sample and layer $k \in {1, 2, 3}$:
		• Raw predicted height: $\hat{h}_k = \text{predicted_heights}[k] \times 25000.0$.
		• Layer active flag: $\text{active}_k = (\text{prob}_k \ge t_k)$.
		• When active_k == False, set operational height to 25000.0 ft (clear sky).
		• Across active layers, enforce $\hat{h}_1 \le \hat{h}_2 \le \hat{h}_3$ via np.maximum.accumulate.
3. Held-Out Test Evaluation vs. Persistence Baseline:
	• Report per-layer (BASE1–BASE3):
		• Classification: PR-AUC, ROC-AUC, Precision, Recall, F1 vs. current persistence (base{k}_active).
		• Active Cloud Regression (ft): MAE and RMSE on samples where target_base{k}_active == 1 vs. persistence (base{k}_scaled * 25000.0).
		• Overall Operational Height (ft): MAE/RMSE including clear-sky 25,000 ft predictions.
	• Plot a 3-panel stacked 24-hour forecast comparison (BASE1 top $\rightarrow$ BASE3 bottom).
4. Inference Function predict_cloud_bases_next_30_minutes(scaled_feature_window):
```python
def predict_cloud_bases_next_30_minutes(scaled_feature_window):
    # Validates shape (120, 38), clips to [-20, 20], runs best_cloudbase_lstm.pt
    ...
    # Enforce monotonic heights for active layers and 25,000 ft default for clear layers
    raw_ft = heights_scaled * MAX_CLOUD_SCALE
    active_flags = probs >= np.array(OPERATIONAL_THRESHOLDS)
    operational_ft = np.where(active_flags, raw_ft, MAX_CLOUD_SCALE)
    operational_ft = np.maximum.accumulate(operational_ft)

    output = {}
    for idx, k in enumerate((1, 2, 3)):
        output[f"base{k}_probability"] = float(probs[idx])
        output[f"base{k}_cloud_present"] = bool(active_flags[idx])
        output[f"base{k}_predicted_ft"] = float(operational_ft[idx])
    return output

```
4. Verification Checklist

• 00_CloudBase_HIS_to_CSV.ipynb creates 4 CSVs (cloud, ptu, pw, wind) and excludes vis.
• 01_CloudBase_Ingestion_and_QC.ipynb saves cloud_sensor_on and never forward-fills BASE1–4.
• 02_CloudBase_Feature_Engineering.ipynb fills missing BASE1–4 with 25,000 ft only when cloud_sensor_on == 1 and clear-sky checks pass, handles missing OCTA1–4, and locks all 40 features.
• 03_CloudBase_LSTM_Training.ipynb trains (batch, 3) dual heads using 38 inputs (excluding `base4_active` and `base4_scaled`) and BASE1–BASE3 targets.
• 04_CloudBase_Evaluation_and_Inference.ipynb must use the matching (120, 38) input and three outputs, report BASE1–BASE3 metrics, and output 25,000 ft when no cloud layer is predicted.
