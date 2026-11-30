# BUSINESS & TECHNICAL REQUIREMENTS SPECIFICATION (BTRS)
## Project Title: 30-Minute Ahead Cloud Vertical Visibility (`VERVIS`) Forecasting System
**Target Location:** Chaudhary Charan Singh International Airport (ICAO: VILK), Lucknow — Runway 27 (RWY 27)  
**Raw Data Format:** Daily-Split Vaisala AviMet History (`.his`) Files across 5 Sensor Subsystems (`cloud`, `pw`, `ptu`, `vis`, `wind`)  
**Temporal Coverage:** June 1, 2024 – January 31, 2026 (19 Months, ~580 Days, ~3.3 Million Rows at 15s Resolution)  
**Sampling Frequency:** 15-Second Intervals (`Δt = 15s`)  
**Forecast Horizon:** 30 Minutes Ahead (`T + 120` time steps)  
**Execution Environment:** Jupyter Notebook (`ipykernel`) inside Conda Environment `weather_pipe`  
**Hardware Target:** Intel Core i5-13450HX CPU | 16 GB System RAM | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)  

---

## 1. EXECUTIVE SUMMARY & BUSINESS PROBLEM STATEMENT

### 1.1 Operational Context
Chaudhary Charan Singh International Airport (VILK), located in the Indo-Gangetic Plain, experiences severe seasonal visibility collapses. During winter (December–February), intense nocturnal radiative cooling under calm winds produces dense radiation fog, causing sudden drops in Runway Visual Range (RVR) and Vertical Visibility (`VERVIS`). During the monsoon season (July–September), convective squalls and heavy rainfall similarly obscure vertical visibility.

### 1.2 Operational Objective
Automated Weather Observing Systems (AWOS) report current telemetry every 15 seconds. Air Traffic Control (ATC) and Instrument Landing System (ILS CAT-III) operations require **30-minute advance forecasts (`T + 120` steps)** of both:
1. **Sky Obscuration Onset Probability** (whether vertical visibility will become restricted 30 minutes ahead), and
2. **Expected Vertical Visibility Height (`VERVIS` in feet)** during obscuration events.

### 1.3 Core Modeling Challenge (Zero-Inflation & Mutually Exclusive Targets)
In airport ceilometer logs (`cloud` table), **`VERVIS (FT)` is mutually exclusive with clear skies and measurable cloud layers**:
* When the sky is clear (`DETSTAT = 0`) or distinct cloud bases exist (`DETSTAT ∈ {1, 2, 3}`), `VERVIS (FT)` is **legitimately `NaN` / blank**.
* `VERVIS (FT)` is populated **only** when the sky is completely obscured from the surface upward (`DETSTAT = 4`), such as during dense fog or heavy precipitation.
* Imputing `NaN` with `0` would falsely label every clear-sky day as `0 ft` visibility (dense ground fog). Dropping `NaN` rows would destroy temporal continuity and prevent the LSTM from learning the *onset* of fog from clear conditions.

### 1.4 Dual-Head LSTM Architecture
To preserve continuous 15-second sequences while predicting sparse obscuration heights, the system implements a **Two-Head Multi-Sensor LSTM**:
* **Head 1 (Classification — Obscuration Probability):** Outputs logits $z_{t+120}$ for $P(\text{Obscuration}_{t+120} = 1 \mid X_{t-119:t})$.
* **Head 2 (Masked Regression — Vertical Visibility Height):** Outputs normalized height $\hat{y}_{t+120} \in$ trained via a **masked MSE loss** that computes height error *only* on active obscuration rows (`target_active == 1`), while backpropagating classification gradients across all rows.

### Alternative Baseline (Option B: Single Regression with Physical Cap)
If benchmarking a single-output regression LSTM against the Dual-Head architecture:
1. **Target Imputation:** On verified healthy rows (`ST == 'OK'` and `DETSTAT != 4`), fill missing `VERVIS (FT)` values with `25000.0` ft (ceilometer maximum vertical range). Drop or mask any rows where `ST`/`STATUS` indicates a sensor fault so faults are never imputed as `25000.0` ft.
2. **Scaling:** Normalize target by `25000.0` (`target_vervis_capped = vervis_capped.shift(-120) / 25000.0`).
3. **Architecture & Loss:** Use a single linear/sigmoid output head trained with `nn.HuberLoss(delta=0.05)` (Huber loss is mandatory over MSE so `25,000 ft` clear-sky variance does not drown out `100–500 ft` fog errors).


---

## 2. SYSTEM ARCHITECTURE & NOTEBOOK WORKFLOW STRUCTURE

Organize the project into five sequential Jupyter Notebooks so each stage reads/writes compressed intermediate files—preventing 16 GB RAM exhaustion across the ~2,900 daily `.his` files:

```text
vilk_rwy27_vervis_forecasting/
├── data/
│   ├── raw_his/                         # Immutable daily .his files (~580 days x 5 sensors)
│   ├── raw_csv/                         # Consolidated single-sensor CSVs (cloud_rwy27.csv, etc.)
│   ├── interim/                         # 01_merged_vilk_rwy27.parquet (~350 MB on disk)
│   └── processed/                       # 02_train.parquet, 02_val.parquet, 02_test.parquet
├── notebooks/
│   ├── 00_HIS_to_CSV_Consolidation.ipynb       # Parse ~2,900 daily .his files -> 5 Runway 27 CSVs
│   ├── 01_Data_Ingestion_and_QC.ipynb          # QC flags (DETSTAT/ST), merge_asof, save Parquet
│   ├── 02_Feature_Engineering_and_Split.ipynb  # Meteorological features, targets, split, RobustScaler
│   ├── 03_LSTM_Training_and_Tuning.ipynb       # Lazy Dataset, Dual-Head LSTM, FP16 GPU training
│   └── 04_Evaluation_and_Inference.ipynb       # Winter 2025-26 test evaluation, PR curves, inference
├── artifacts/
│   ├── checkpoints/                     # best_vervis_lstm.pt
│   ├── scalers/                         # robust_scaler.joblib & feature_cols.json
│   └── reports/                         # Evaluation plots & threshold calibration CSVs
└── instructions.md                      # This Business & Technical Requirements Document
```

---

## 3. HARDWARE, 16 GB RAM & `weather_pipe` ENVIRONMENT SETUP

### 3.1 Registering `weather_pipe` in Jupyter Notebook
Activate your existing `weather_pipe` Conda environment and install PyTorch (CUDA-enabled) plus Jupyter kernel bindings:

```bash
conda activate weather_pipe
pip install torch torchvision torchaudio --index-url https://pytorch.org
pip install pandas numpy pyarrow fastparquet scikit-learn scipy joblib matplotlib seaborn tqdm ipykernel jupyterlab
python -m ipykernel install --user --name=weather_pipe --display-name "Python (weather_pipe)"
```

When opening any `.ipynb` file in Jupyter Lab or VS Code, select the kernel **`Python (weather_pipe)`** in the top-right corner.

### 3.2 Strict 16 GB RAM & Jupyter Notebook Memory Rules
With ~2,900 daily `.his` files (~3.3 million 15-second rows) and 16 GB system RAM (of which Windows/OS consumes ~4–5 GB, leaving **~11 GB usable RAM**), adhere to these mandatory rules in every notebook:
1. **Stream Daily `.his` Files Incrementally:** Never load all 2,900 `.his` files into a Python list of DataFrames at once. Read one daily `.his` file, filter for Runway 27, select `selected_raw_columns`, append directly to the sensor's master `.csv` on disk, and discard from RAM (`< 100 MB` peak RAM).
2. **Never Pre-Build 3D Sliding Windows:** Creating a 3D array of shape `(3,300,000, 120, 35)` in `float32` requires **55.4 GB RAM** and will crash the kernel. Use the **Zero-Copy `LazyVervisDataset`** which holds a single 2D tensor (`~420 MB`) and slices windows on the fly.
3. **Downcast All Numeric Columns Immediately:** Convert all `float64` columns to `float32` and `int64` to `int32` immediately after loading. This cuts DataFrame RAM usage by **50%**.
4. **Explicit Garbage Collection Between Cells:** Delete intermediate DataFrames and invoke `gc.collect()` after every merge or transformation:
   ```python
   import gc
   del temp_df
   gc.collect()
   ```
5. **Set `num_workers=0` in PyTorch `DataLoader`:** On Windows inside Jupyter Notebook, `num_workers > 0` uses `spawn`, which duplicates the entire Python process and dataset tensors across CPU cores—exhausting 16 GB RAM and causing `BrokenPipeError`. Because `LazyVervisDataset` slices directly from an in-memory PyTorch tensor, **`num_workers=0` + `pin_memory=True`** runs with zero multiprocessing overhead and saturates your RTX 4050 cleanly.
6. **GPU VRAM Management (RTX 4050 — 6 GB):** Use `torch.amp.autocast('cuda', dtype=torch.float16)` and `batch_size=512`. Peak VRAM usage remains under **1.5 GB**.

---

## 4. DATA DICTIONARY & MULTI-SENSOR SCHEMA (`selected_raw_columns`)

### 4.1 Exact Raw Column Selection Dictionary
Only the following columns are extracted during `.his` to `.csv` consolidation:

```python
selected_raw_columns = {
    "pw": [
        "CREATEDATE", "SITE", "VISIBILITY 1A", "VISIBILITY 10A", "WXNWS",
        "WMOINS", "WMO15A", "RAIN INTENSITY (MM/H)", "RAIN SUM (MM)",
        "SNOW SUM (MM)", "BACKGROUND LUMINANCE (CD/M²)", "ST",
    ],
    "ptu": [
        "CREATEDATE", "SITE", "PAINS (HPA)", "ST", "QNH AERODROME (HPA)",
        "TREND", "TENDENCY", "TEMP (°C)", "ST.1", "RH (%)", "DEWPOINT (°C)",
    ],
    "vis": [
        "CREATEDATE", "SITE", "RVR_1A", "ST", "RVR_10A", "MOR_1A",
        "MOR_10A", "VIS1A", "VIS10A", "BLINS",
    ],
    "wind": [
        "CREATEDATE", "SITE", "WS2A (KT)", "ST", "WS10A (KT)",
        "WD2A", "WD10A", "GUST_SPEED (KT)",
    ],
    "cloud": [
        "CREATEDATE", "SITE", "VERVIS (FT)", "ST", "DETSTAT",
        "CLOUDBASE (FT)", "BASE1 (FT)", "BASE2 (FT)", "BASE3 (FT)",
        "BASE4 (FT)", "OCTA1", "OCTA2", "OCTA3", "OCTA4", "TYPE1",
        "TYPE2", "TYPE3", "TYPE4", "STATUS", "CLOUD DATA",
    ],
}
```

### 4.2 Sensor Column Rules & Physical Semantics
* **Ceilometer (`cloud`):**
  * `VERVIS (FT)`: **Target Variable.** Populated during sky obscuration (`DETSTAT == 4`); `NaN` during clear/cloudy skies.
  * `ST`, `STATUS`: Hardware health flags. Used to filter out faulty sensor rows, then dropped.
  * `DETSTAT`: `0` = Clear sky, `1–3` = Cloud layers detected, `4` = Sky obscured (fog/heavy precip), `5+` = Sensor fault/dirty window.
  * `CLOUDBASE (FT)`, `BASE1`–`BASE4 (FT)`: Cloud layer heights. Fill `NaN` (when healthy) with `25000.0` ft (sensor max range)—**never `0`**.
  * `OCTA1`–`OCTA4`: Sky coverage (`0–8` oktas). Fill `NaN` with `0.0`.
  * `TYPE1`–`TYPE4`: Cloud genus (`CB`, `TCU`, `ST`, etc.). Extract binary convective flag (`CB`/`TCU`), then drop raw strings.
  * `CLOUD DATA`: Raw METAR string (`NCD`, `CLR`, `VV002`, `///`). Used to audit `///` sensor dropouts, then dropped.
* **Present Weather (`pw`):** `VISIBILITY 1A/10A`, WMO codes (`WXNWS`, `WMOINS`, `WMO15A`), `RAIN INTENSITY (MM/H)`, `RAIN SUM (MM)`, and `BACKGROUND LUMINANCE (CD/M²)` (captures dusk/dawn radiative cooling onset). *(Drop `SNOW SUM (MM)` if constant zero at Lucknow).*
• Thermodynamics (ptu): TEMP (°C), DEWPOINT (°C), RH (%), PAINS (HPA), QNH AERODROME (HPA), TREND, TENDENCY. (Note: ST.1 is pandas' automatic rename for the second ST column in raw .his logs).
• Visibility / RVR (vis): RVR_1A, RVR_10A, MOR_1A, MOR_10A, VIS1A, VIS10A, BLINS.
• Wind (wind): WS2A (KT), WS10A (KT), WD2A, WD10A, GUST_SPEED (KT).

5. NOTEBOOK 0: DAILY .his TO .csv CONSOLIDATION (00_HIS_to_CSV_Consolidation.ipynb)


Cell 0.1 — Header & Delimiter Auto-Detection

Vaisala AviMet .his files are plain-text delimited files containing metadata lines above the column header row (CREATEDATE). Implement find_header_and_sep(filepath):
• Scan the first 30 lines of each .his file for the line containing both "CREATEDATE" and "SITE".
• Auto-detect delimiter: "\t" if tab is present, ";" if semicolon is present, else ",".
• Return (header_row_index, sep).

Cell 0.2 — Daily File Grouping & Streaming Consolidation

Instead of outputting ~2,900 separate CSVs, stream all daily .his files per sensor into 5 consolidated Runway 27 CSV files (cloud_rwy27.csv, pw_rwy27.csv, ptu_rwy27.csv, vis_rwy27.csv, wind_rwy27.csv):
1. Recursively discover all *.his files in data/raw_his/ sorted chronologically by filename.
2. Group files by sensor type (cloud, pw, ptu, vis, wind) via filename or parent folder name.
3. For each daily .his file:
	• Read via pd.read_csv(filepath, sep=sep, skiprows=header_row, encoding="utf-8", encoding_errors="replace", low_memory=False).
	• Strip whitespace from column names: df_day.columns = [c.strip() for c in df_day.columns].
	• Filter strictly for Lucknow Runway 27: df_day = df_day[df_day["SITE"].astype(str).str.contains("27", na=False)].
	• Align schema safely using df_day = df_day.reindex(columns=selected_raw_columns[sensor]) (automatically preserves "ST" and "ST.1" in ptu and fills missing daily columns with NaN).
	• Append directly to data/raw_csv/{sensor}_rwy27.csv (mode="w" on first file, mode="a" thereafter).
4. Run gc.collect() after finishing each sensor group.

6. NOTEBOOK 1: DATA INGESTION & QUALITY CONTROL (01_Data_Ingestion_and_QC.ipynb)


Cell 1.1 — Load Consolidated CSVs & Deduplicate Timestamps

1. Load each of the 5 CSVs from data/raw_csv/ one at a time, downcasting floats to float32.
2. Parse CREATEDATE = pd.to_datetime(df["CREATEDATE"], errors="coerce"), drop NaT, sort ascending, and run .drop_duplicates("CREATEDATE", keep="last") (removes duplicate rows at midnight daily file boundaries).
3. Rename "ST" to f"ST_{sensor}" (and "ST.1" to "ST_ptu_1") so status columns never collide during merging.

Cell 1.2 — Ceilometer Health Audit (Clear Sky vs. Faulty Sensor)

1. Identify healthy ceilometer rows:
	• DETSTAT is in {0, 1, 2, 3, 4}
	• ST_cloud and STATUS are not error flags (ERR, ALARM, FAIL, MISSING)
	• CLOUD DATA is not "///" when DETSTAT is null
2. For rows failing health checks:
	• Set sensor feature values to NaN so broken sensor readings are never treated as clear skies.
	• Forward-fill brief dropouts up to limit=4 rows ($\le 60\text{ seconds}$). Leave longer outages as NaN so LazyVervisDataset excludes windows spanning outages.

Cell 1.3 — Multi-Sensor Timeline Alignment (merge_asof)

Align pw, ptu, vis, and wind onto the cloud master timeline using a 15-second nearest-neighbor tolerance (handles 1–3 second clock drift across independent AWOS instruments):
```python
merged = cloud_df

for name, sensor_df in [("pw", pw_df), ("ptu", ptu_df), ("vis", vis_df), ("wind", wind_df)]:
    sensor_df = sensor_df.drop(columns=["SITE"], errors="ignore")
    merged = pd.merge_asof(
        merged,
        sensor_df,
        on="CREATEDATE",
        direction="nearest",
        tolerance=pd.Timedelta("15s"),
    )
    del sensor_df
    gc.collect()
``` 

Cell 1.4 — Target Unit Audit & Save Interim Parquet

1. Run print(merged["VERVIS (FT)"].dropna().describe(percentiles=[0.01, 0.5, 0.95, 0.99, 0.999])).
2. Confirm whether VERVIS (FT) is recorded in feet or meters and record the maximum ceiling cap (e.g., 2000.0 ft or 2500.0 ft) as MAX_VERVIS_SCALE.
3. Save to data/interim/01_merged_vilk_rwy27.parquet with compression="snappy". Restart kernel or run gc.collect().

7. NOTEBOOK 2: FEATURE ENGINEERING & CHRONOLOGICAL SPLIT (02_Feature_Engineering_and_Split.ipynb)


Cell 2.1 — Meteorological & Radiation Fog Feature Engineering

Compute strictly causal (backward-looking) features tailored to Lucknow Runway 27:
1. Dewpoint Depression & Cooling Rates:
	• dewpoint_spread = TEMP (°C) - DEWPOINT (°C)
	• spread_diff_15m = dewpoint_spread.diff(60) (60 steps = 15 mins)
	• spread_diff_30m = dewpoint_spread.diff(120) (120 steps = 30 mins)
	• temp_diff_15m = TEMP (°C).diff(60)
2. Visibility & RVR Collapse Gradients:
	• rvr_diff_10m = RVR_1A.diff(40)
	• mor_diff_10m = MOR_1A.diff(40)
	• vis_ratio = VIS1A / (VIS10A + 1.0)
3. Wind Vector & Stagnation Indicators:
	• wind_sin = np.sin(np.deg2rad(WD2A))
	• wind_cos = np.cos(np.deg2rad(WD2A))
	• is_calm_wind = (WS2A (KT) < 3.0).astype(np.float32)
4. Cloud Layer Imputation & WMO Weather Flags:
	• Fill NaN in CLOUDBASE (FT) and BASE1–BASE4 (FT) with 25000.0 (only on rows where DETSTAT is valid).
	• Fill NaN in OCTA1–OCTA4 with 0.0; compute total_oktas = (OCTA1 + OCTA2 + OCTA3 + OCTA4).clip(0, 8).
	• Create has_convective = 1.0 if "CB" or "TCU" is in TYPE1–TYPE4, else 0.0.
	• Create is_wmo_fog = WMOINS.between(40, 49).astype(np.float32) and is_wmo_precip = WMOINS.between(50, 99).astype(np.float32).
5. Cyclical Diurnal & Annual Time Features:
	• sec_day = dt.hour * 3600 + dt.minute * 60 + dt.second
	• sin_tod = np.sin(2 * np.pi * sec_day / 86400.0), cos_tod = np.cos(2 * np.pi * sec_day / 86400.0)
	• sin_doy = np.sin(2 * np.pi * dt.dayofyear / 365.25), cos_doy = np.cos(2 * np.pi * dt.dayofyear / 365.25)

Cell 2.2 — Target Alignment (T + 120 Steps = 30 Minutes Ahead)

1. vervis_active = merged["VERVIS (FT)"].notna().astype(np.float32)
2. vervis_clean = merged["VERVIS (FT)"].fillna(0.0).astype(np.float32)
3. Shift targets 120 steps backward so row $t$ aligns with ground truth at $t + 30\text{ minutes}$:
	• target_active = vervis_active.shift(-120)
	• target_vervis = vervis_clean.shift(-120) / MAX_VERVIS_SCALE
4. Drop string/diagnostic columns (SITE, STATUS, CLOUD DATA, TYPE1–TYPE4, ST_*, TREND, TENDENCY) and cast all remaining numeric features to np.float32.

Cell 2.3 — Chronological Split & RobustScaler Fitting

Partition strictly by date (never random shuffle):
• Train (2024-06-01 to 2025-07-31): 14 months (covers 2024 monsoon, 2024–25 winter fog, 2025 summer).
• Validation (2025-08-01 to 2025-10-31): 3 months (2025 monsoon & post-monsoon transition).
• Test (2025-11-01 to 2026-01-31): 3 months (full 2025–2026 peak winter fog season).
Fit RobustScaler() only on train_df[feature_cols], transform train, val, and test, save artifacts/scalers/robust_scaler.joblib and feature_cols.json, and export 02_train.parquet, 02_val.parquet, and 02_test.parquet.

8. NOTEBOOK 3: PYTORCH MODEL & FP16 TRAINING (03_LSTM_Training_and_Tuning.ipynb)


Cell 3.1 — Zero-Copy LazyVervisDataset (16 GB RAM Safe)

• Stores X (float32 tensor, ~420 MB), target_active, and target_vervis once in RAM.
• Precomputes valid_indices where timestamps[i + 239] - timestamps[i] <= 3630 seconds (ensuring zero sensor-outage gaps inside the 30-min lookback + 30-min forecast horizon).
• Applies stride = 4 (1-minute step) on train_ds for fast ~15-second epochs on the RTX 4050, and stride = 1 on val_ds.
• Uses DataLoader(..., batch_size=512, num_workers=0, pin_memory=True).

Cell 3.2 — Dual-Head LSTM & Masked Loss Function

• Architecture (VervisLSTM):
	• 2-layer LSTM (input_size=len(feature_cols), hidden_size=128, num_layers=2, dropout=0.2, batch_first=True)
	• LayerNorm(128) on final timestep hidden vector out[:, -1, :]
	• Classification Head: Linear(128, 1) $\to$ logits
	• Regression Head: Sequential(Linear(128, 64), GELU(), Linear(64, 1), Sigmoid()) $\to$ pred_vervis_scaled
• Masked Loss:
	• BCEWithLogitsLoss(pos_weight=pos_weight) on logits vs. target_active (where pos_weight = min(num_neg / num_pos, 50.0)).
	• Masked MSE: ((pred_vervis - target_vervis) ** 2 * target_active).sum() / (target_active.sum() + 1e-6).
	• Total Loss = cls_loss + 2.0 * masked_mse.

Cell 3.3 — RTX 4050 Mixed Precision (FP16) Training Loop

• Optimizer: AdamW(lr=1e-3, weight_decay=1e-4)
• Scheduler: ReduceLROnPlateau(mode="max", factor=0.5, patience=2) tracking Validation PR-AUC
• Gradient Clipping: clip_grad_norm_(model.parameters(), max_norm=1.0)
• Run for up to 25 epochs with Early Stopping (patience=5), saving best model checkpoint (artifacts/checkpoints/best_vervis_lstm.pt) whenever Validation PR-AUC reaches a new maximum.

9. NOTEBOOK 4: EVALUATION & OPERATIONAL INFERENCE (04_Evaluation_and_Inference.ipynb)


Cell 4.1 — Held-Out Winter 2025–2026 Test Evaluation

Load best_vervis_lstm.pt and evaluate on 02_test.parquet (Nov 2025 – Jan 2026):
1. Classification Performance: Compute PR-AUC, ROC-AUC, and plot Precision-Recall vs. Threshold $\tau \in [0.1, 0.9]$ to select optimal operational threshold $\tau^*$.
2. Height Regression Accuracy (Active Events Only): Filter target_active == 1 and compute MAE (ft) and RMSE (ft) in actual feet (pred * MAX_VERVIS_SCALE).
3. Persistence Baseline Comparison: Compare against $\hat{y}_{t+120} = y_t$ to verify superior 30-minute lead-time detection of fog onset.
4. Episode Visualization: Plot a 24-hour dense winter fog episode at Lucknow Runway 27 showing actual VERVIS (FT), predicted obscuration probability, and predicted VERVIS (FT) 30 minutes ahead.

10. TROUBLESHOOTING MATRIX (DAILY .his + JUPYTER + 16 GB RAM + WINDOWS)


Symptom	Cause	Fix
Daily .his file fails with ParserError	Metadata header lines vary by 1–2 lines on certain days	Always use find_header_and_sep(filepath) dynamically on every daily .his file rather than hardcoding skiprows
Duplicate timestamps at midnight (00:00:00)	Daily .his files overlap by 1 record at day rollover	Run .drop_duplicates("CREATEDATE", keep="last") after concatenating daily logs
Jupyter Kernel Dies ("Dead Kernel")	RAM exceeded 16 GB during pd.concat or window creation	Stream .his to CSV on disk; never pre-stack 3D windows; downcast to float32; run gc.collect()
DataLoader Hangs or Freezes Cell	num_workers > 0 inside Jupyter Notebook on Windows	Set num_workers=0 in all DataLoader instances
CUDA out of memory on RTX 4050	Validation run without torch.no_grad() or batch_size too high	Wrap validation in with torch.no_grad(): and keep batch_size=512 with autocast
NaN Loss on Epoch 1	Unclipped extreme outlier in raw .his sensor log (e.g., 99999 or -999)	Clip all numeric inputs to physical bounds (or [-20, 20] post-scaling) before feeding to LSTM

