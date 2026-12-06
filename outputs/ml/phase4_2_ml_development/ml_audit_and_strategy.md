# SLEEPWATCH AI — Phase 4.2: Comprehensive ML Audit & Development Strategy

**Date:** `2026-12-06`  
**Preceding Gate:** Phase 4.1.10 (`STAGE A CLOSED — LIMITED TECHNICAL PILOT`; `Stage B: HOLD / NOT AUTHORIZED`)  
**Audit Mode:** Strictly read-only inspection (no model training, no code modifications, no dataset or threshold changes, no Stage A pilot data used for ML training)  
**Deliverable Target:** Practical, academically defensible ML development and runtime strategy to complete the SLEEPWATCH AI final project

---

## Executive Recommendation Summary

1. **Primary Reality Check:** On **UTA-RLDD Fold1 alone (`12` participants, `36` videos, `702` Schema `V2.1` windows)** without pre-session neutral calibration, **no model family can reliably achieve high cross-subject accuracy**, because between-participant (`avg_ear` $\eta^2 = 0.7936$) and between-session ($\eta^2 = 0.9832$) baseline shifts overwhelm pooled class differences ($\eta^2 = 0.0315$).
2. **Recommended Practical ML Path (`Phase 4.2 Implementation`):** Execute a disciplined, **two-part final-project ML milestone**:
   - **Part A — Calibration-Independent Pipeline & Model Benchmark Upgrade (Offline Scientific Rigor):** Introduce a cleaned, **scale-invariant & de-correlated feature set** (e.g., `V2.2` keeping normalized dispersion/ratio/asymmetry cues while removing raw absolute EAR copies that encode subject identity and collinearity), evaluate **lightweight scikit-learn candidates** (`LogisticRegression` / Ordinal decomposition, regularized shallow `RandomForestClassifier`, `ExtraTreesClassifier`, and missingness-aware `HistGradientBoostingClassifier`) against `DummyClassifier` majority/stratified baselines under strict **participant-disjoint CV** (including `12`-fold Leave-One-Participant-Out + `5`-fold `StratifiedGroupKFold`, plus **official UTA-RLDD Folds 2–5** if ingested externally).
   - **Part B — Runtime Safety, Latency & Parity Hardening:** Keep **`RuleClassifier` strictly primary** (`POSSIBLE_SLEEP` safety & alerts untouched), keep **`MLPredictor` strictly secondary and opt-in** (`ml_enabled = False` by default or experimental side-by-side display), fix verified code bugs (`ZeroBlinkDurationImputer` pickle schema drift, single-pass `predict_proba` latency, `~1 Hz` throttling in `MonitoringService`, conservative majority-vote tie-breaking in `evaluate.py`, and `--split-json` CLI alignment), and maintain strict `UNKNOWN` refusal whenever sufficiency or required calibration fails.
3. **Explicit Non-Goals:** Reject deep learning (insufficient independent subjects, severe memorization risk, prohibitive live CPU cost), reject Stage A pilot data as supervised training labels, reject threshold tuning on Fold1, and do **not** claim clinical or population-level validity.

---

## 1. Current Architecture

### 1.1 ML Modules & Scripts Inspected

| Layer | Module / Script | Role & Key Contracts Verified |
|---|---|---|
| **Config & Thresholds** | [config.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/config.py) | Frozen `CalibrationQualityConfig` (`min_ear=0.18`, `max_ear_std=0.06`), `TemporalConfig` (`default_ear_close_threshold=0.21`, `ear_close_ratio=0.62`, `window_duration_ms=30_000`), and `MLConfig` (`feature_schema_version="1.0"`, `window_step_ms=10_000`, `min_valid_observation_ms=10_000`). |
| **Manifest & Labels** | [dataset_manifest.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/dataset_manifest.py), [label_mapping.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/label_mapping.py), [build_dataset_manifest.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/scripts/build_dataset_manifest.py) | Scans `UTA-RLDD` (`Fold1`..`Fold5` aware, rejects unlabeled/blank participant dirs). Maps `UTA-RLDD` (`Alert -> ALERT`, `Low Vigilant -> SLIGHTLY_DROWSY`, `Drowsy -> HIGHLY_DROWSY`), `YawDD` (`yawn_behavior` only — blocked from drowsiness training), and `NTHU-DDD` (`binary_drowsiness`). Explicitly excludes `POSSIBLE_SLEEP`. |
| **Feature Extraction & Schemas** | [feature_builder.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/feature_builder.py), [window_analyzer.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/temporal/window_analyzer.py), [extract_ml_features.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/scripts/extract_ml_features.py) | Shared frame-to-window extractor (`TemporalAnalysisPipeline` + `build_feature_vector()`). Supports **V1.0 (`22` full / `17` core)**, **V2.0 (`19` full / `14` core, unused on disk)**, and **V2.1 (`26` full / `13` calibration-independent + `13` baseline-dependent)**. Uses half-open `(cutoff_ms, now_ms]` windows, `clip_interval_to_window()`, timestamp deduplication, and opt-in `--target-fps 15`. |
| **Calibration Protocol** | [calibration.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/calibration.py) | `NeutralCalibrator` with 5 states (`NOT_STARTED`..`INSUFFICIENT_DATA`), `3.5x MAD` outlier trimming, `CalibrationProgress` (`min(time, sample)`), and separated accepted-anchor vs pose-oscillation tracking. |
| **Preprocessing & Splits** | [preprocessing.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/preprocessing.py), [data_splitter.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/data_splitter.py), [validation.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/validation.py) | `prepare_unbaseline_dataset()` strips metadata (`ALL_METADATA_COLUMNS`) & baseline-dependent cols, applies row-local `ZeroBlinkDurationImputer`. `data_splitter.py` enforces participant-disjoint splits (`StratifiedGroupKFold`, `GroupShuffleSplit`, `create_official_fold_split`) via `assert_disjoint_groups()`. `validate_v21_dataset()` audits provenance and observation-aware missingness. |
| **Training, Eval & Compare** | [train.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/train.py), [phase4_5_experiment.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/phase4_5_experiment.py), [evaluate.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/evaluate.py), [compare.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/compare.py) | Fixed sklearn `Pipeline`s (`ZeroBlinkDurationImputer -> SimpleImputer(median, keep_empty_features=True) -> [StandardScaler for LR] -> Classifier`). Trains balanced `LogisticRegression` & `RandomForestClassifier`, logs fold CV, OOF window metrics, OOF video mean-probability & majority-vote metrics, permutation importance, and SHA-256 verification. |
| **Artifacts & Runtime Inference** | [model_manager.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/model_manager.py), [predictor.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/predictor.py), [monitor_service.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/dashboard/monitor_service.py), [session_store.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/dashboard/session_store.py), [app.js](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/dashboard/web/app.js) | Top-level `models/ml/` stores V1 (`17`-feature) bundles (`MLConfig` defaults to `schema="1.0"`). `models/ml/experiments/phase4_5_v2_1/` holds isolated V2.1 (`13`-feature) bundles unreachable by runtime discovery. `MonitoringService` runs `RuleClassifier` as primary (`alertness_state`, alerts, charts) and opt-in `MLPredictor` (`ml_enabled=False` default) strictly read-only alongside it. |
| **Automated Verification** | `tests/test_phase4_*.py`, `tests/test_phase5_dashboard.py`, `tests/test_phase6_validation.py` | Full `pytest` suite (`120 passed`, `0 failed`, `0 skipped` confirmed after Phase 4.1.10). Installed `.venv` ML stack: `scikit-learn 1.9.1`, `scipy 1.17.1`, `mediapipe 1.2.3`, `cv2 5.0.0` (`lightgbm`, `xgboost`, `catboost`, `torch` are **not** installed). |

---

## 2. Dataset Audit (`UTA-RLDD Fold1` & Derived CSVs)

> **Scope & Segregation Rules:** The workspace holds **UTA-RLDD Fold1 only** (`Fold1/`, `Fold1_part1.zip`, `Fold1_part2.zip` under `data/raw/uta_rldd/`). It is **only a partial subset (`12` of `60` official participants, `36` of `180` videos)** and MUST never be described as the complete UTA-RLDD dataset. Stage A calibration pilot telemetry (`outputs/calibration_pilot/`, `6` recordings across `4` IDs / `3–4` biological subjects) is unlabeled `neutral_natural_blink` instrumentation data and is **strictly excluded from supervised ML training**.

### 2.1 Dataset Scale, Classes & Missingness (`V1` vs `V2.1`)

| Audit Dimension | V1 CSV ([uta_rldd_features.csv](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/data/processed/uta_rldd_features.csv)) | V2.1 CSV ([uta_rldd_features_v2_1.csv](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/data/processed/uta_rldd_features_v2_1.csv)) |
|---|---|---|
| **Participants / Videos (`session_id`, `sample_id`)** | `12` (`01`–`12`) / `36` (`3` per subject) | `12` (`01`–`12`) / `36` (`3` per subject) |
| **Total Extracted Windows (`30s` non-overlapping)** | `704` (`step = 30,000 ms`, `median = 30,011 ms`) | `702` (`step = 30,000 ms`, `median = 30,014.5 ms`; `01_10` & `07_0` dropped `20 -> 19` at 15 FPS edge) |
| **Extraction Sampling Rate (`target_fps`)** | `null` (Native `15.03–30.17 FPS`; `616,732` frames) | `15.0` FPS (downsampled uniformly with duplicate guard) |
| **Window Class Balance (`A / SD / HD`)** | `239 (33.95%) / 234 (33.24%) / 231 (32.81%)` | `238 (33.90%) / 234 (33.33%) / 230 (32.76%)` |
| **Video Class Balance (`A / SD / HD`)** | `12 / 12 / 12` (`33.33%` majority baseline) | `12 / 12 / 12` (`33.33%` majority baseline) |
| **Calibration Status & Fallbacks** | `baseline_calibrated=False`; fixed fallbacks (`EAR 0.21`, `MAR 0.35`, `0°` pitch) active | `calibration_status='uncalibrated_no_baseline'` (`702/702`); fixed ML fallbacks disabled |
| **Missing (`NaN`) Columns** | `relative_*` (`5` cols: `704/704`); `avg_blink_duration_ms` (`464/704` where `blink_count == 0`) | All `13` `BASELINE_DEPENDENT_FEATURES_V2_1` (`702/702`); **`0` unexpected/missing NaNs across `13` cal-independent cols** |
| **RuleClassifier Diagnostic (`POSSIBLE_SLEEP` count)** | `POSSIBLE_SLEEP=441 (62.6%)`, `ALERT=241`, `HD=12`, `SD=10` | `POSSIBLE_SLEEP=438 (62.4%)`, `ALERT=242`, `HD=14`, `SD=8` |

### 2.2 Label Inheritance & Weak Supervision
- Each ~7–11 minute (`14–23` window) video assigns a single whole-clip label (`Alert`, `Low Vigilant`, `Drowsy`) identically to every `30s` window (`label_granularity = "video_level_weak_label"`).
- Inside `HIGHLY_DROWSY` recordings, Phase 3 `RuleClassifier` averages `1.58` state transitions/video (`phase4_6_generalization_audit/window_strategy_analysis.md`), and within-video `avg_ear` shows **`lag-1 r = 0.9895`** (`early=0.2472`, `mid=0.2477`, `late=0.2441`). Because videos are already drowsy at `t = 0` (`w0 avg_ear: HD=0.2520 < ALERT=0.2903 < SD=0.3222`) yet fluctuate intermittently, propagating one video label to `30s` windows injects structural label noise (making **video-level aggregation** the canonical label-aligned target while window-level scores remain noisy diagnostics).

### 2.3 Correlation, Redundancy & Participant Bias (`13` Calibration-Independent V2.1 Features)

Verified directly across `uta_rldd_features_v2_1.csv` (`n = 702`) and [generalization_audit.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_6_generalization_audit/generalization_audit.md):

- **Extreme Collinearity Cluster (`|r| >= 0.88`):**
  - `avg_ear` ↔ `left_ear` (`r = 0.9971`), `avg_ear` ↔ `right_ear` (`r = 0.9970`), `right_ear` ↔ `ear_p90` (`r = 0.9908`), `left_ear` ↔ `right_ear` (`r = 0.9883`), `avg_ear` ↔ `ear_p90` (`r = 0.9874`), `left_ear` ↔ `ear_p90` (`r = 0.9784`), `avg_ear`/`left`/`right` ↔ `ear_p10` (`r = 0.9342–0.9501`), `ear_p10` ↔ `ear_p90` (`r = 0.8985`). Including all 5 in Linear/Logistic models inflates coefficients across redundant copies; in Random Forest it dilutes feature selection and permutation importance while inflating Gini scores.
  - `measurement_coverage_ratio` ↔ `missing_face_percentage` (`r = -0.8852`; `680/702` windows sit at `1.0` coverage, while `11/702` windows `< 0.99` drive `3.89x` `ear_std` and `5.65x` `mar_std` spikes).
  - **Scale Confounding (`r = +0.7765`):** `ear_std` correlates strongly with `ear_p90` (`r = +0.7765`) and `avg_ear` (`r = +0.6821`). Wide-eyed `ALERT` users (`avg_ear > 0.40`) exhibit high raw `ear_std` (`0.0788`), whereas narrow-aperture or continuously closed users (`avg_ear < 0.17`, `306` windows spanning `106 ALERT`, `86 SD`, `114 HD`) show low `ear_std` (`~0.0218`).

- **Participant & Session Identity Dominance (From `feature_bias_analysis.csv`):**
  - **Absolute EAR Features (`avg_ear`, `left_ear`, `right_ear`, `ear_p10`, `ear_p90`):** **Mean Participant $\eta^2 = 0.7791$** (`0.7434–0.7993`), **Session $\eta^2 = 0.9425–0.9843$**, vs **Pooled Class $\eta^2 = 0.0346$** (`14.3x–29.3x` subject bias). Same-person cross-session camera changes shift EAR up to `3.2x` (`P07`: `0.1463` → `0.4718` → `0.1433`; `P03`: `0.1679` → `0.3388` → `0.3128`), inverting pooled class averages (`SLIGHTLY_DROWSY` EAR `0.3040` > `ALERT` `0.2792`).
  - **Distributional Variability (`ear_std`, `ear_iqr`):** Moderate identity bias ($\eta^2 = 0.4365 / 0.2556$ vs class `0.0311 / 0.0144`), confounded by raw aperture scale and non-monotonic U-shaped blink vs fixed-closure behavior (`P09 HIGHLY_DROWSY` stays half-shut with `ear_std = 0.0246`, `ear_p10_to_p90_ratio = 0.8464` -> LR `0.0968` accuracy).
  - **Normalized Shape Signal (`ear_p10_to_p90_ratio`):** Cuts participant $\eta^2$ sharply to `0.2099` and achieves the **highest pooled class $\eta^2 = 0.0846$** (`11/12` subjects lower in `HD` than `ALERT`).
  - **Mouth & Pitch (`avg_mar`, `mar_std`, `pitch_std`):** Low pooled class separation (`class eta2 = 0.0168, 0.0055, 0.00033` — pooled `pitch_std` means are virtually identical: `1.993°`, `2.069°`, `1.995°`).
  - **Calibration-Dependent Counterfactual Signal:** Retrospective non-causal participant centering (`x - mean_p(x)`) boosts `ear_p10` class $\eta^2$ **3.4x** (`0.0520 -> 0.1751`) and `avg_ear` **4.0x** (`0.0315 -> 0.1269`) — proving true within-subject signal is masked by baseline offset rather than absent.

### 2.4 Data Leakage, Artifacts & Feature Separation
- **Calibration-Dependent vs Calibration-Independent Separation (Cleanly Enforced in V2.1):** Uncalibrated Fold1 excludes all 13 behavioral-threshold & baseline-relative metrics (`relative_*`, `perclos`, blinks, yawns, head nods). In contrast, **V1 kept uncalibrated thresholded metrics + `valid_measurement_count`**, introducing:
  1. **Framerate Class/Subject Leakage (`valid_measurement_count`):** Video FPS spans `15.03–30.17 FPS`; `P04`, `P06`, and `P11` changed FPS between their own `Alert`, `Low Vigilant`, and `Drowsy` recordings (`P11`: `29.94` vs `15.03` vs `17.16 FPS`), giving `valid_measurement_count` `eta2_part = 0.5976` (`38.10x` pid/class ratio) and strong spurious LR weights (`-0.784`).
  2. **Pre-Phase 4.1.1 Unclipped Closure Carryover:** `425/704` V1 windows had `max_eye_closure_duration_ms > 30,000 ms` (`max = 690,717 ms`, `80.25x` pid/class ratio) and `73/704` had `active_head_down_ms > 30,000 ms` (`max = 300,087 ms`).
  3. **Fixed `0.21` Threshold Saturation:** `6/12` `ALERT` clips (`01, 02, 03, 07, 09, 10`) have mean EAR `< 0.21` (`0.1435–0.1886`), registering `90%–100%` `PERCLOS` and `0` blinks even while `ALERT` (`r = -0.958` artificial collinearity between `avg_ear` and `perclos`).

---

## 3. Historical Experiment Comparison (`V1` vs `V2.1`)

Preserving every historical evaluation metric cleanly from [fold1_cv_evaluation.json](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/fold1_cv_evaluation.json) and [evaluation.json](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_5_v2_1/evaluation.json) (`5`-fold `StratifiedGroupKFold(random_state=42)`):

### 3.1 Consolidated Performance Comparison

| Model & Setting | Scope / Split | Win Acc | Win Bal Acc | Win Macro F1 | Vid Acc (Mean-Prob) | Vid Macro F1 | `HD` Recall (Win / Vid) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Majority-Class Baseline (`ALERT`)** | Fold1 V1 (`704`w / `36`v) | `0.3395` | `0.3333` | `0.1689` | `0.3333` | `0.1667` | `0.0000 / 0.0000` |
| **Majority-Class Baseline (`ALERT`)** | Fold1 V2.1 (`702`w / `36`v) | `0.3390` | `0.3333` | `0.1688` | `0.3333` | `0.1667` | `0.0000 / 0.0000` |
| **Phase 3 `RuleClassifier` (`POSSIBLE_SLEEP->HD`)** | Fold1 V2.1 Diagnostic (`702`w) | `0.3604` | `0.3628` | `0.2865` | — | — | `0.7435` *(160/238 ALERT FP)* / — |
| **`logistic_regression` (V1, 17 feat)** | Fold1 V1 SGKF (`704`w / `36`v) | **`0.4403`** | **`0.4397`** | **`0.4409`** | **`0.4722`** | **`0.4735`** | `0.4199 / 0.5000` |
| **`random_forest` (V1, 17 feat)** | Fold1 V1 SGKF (`704`w / `36`v) | `0.3409` | `0.3401` | `0.3328` | `0.4167` | `0.3956` | **`0.1991 / 0.1667`** |
| **`logistic_regression` (V2.1, 13 feat)** | Primary V2.1 SGKF (`702`w / `36`v) | `0.3362` | `0.3359` | `0.3299` | `0.2778` | `0.2703` | `0.3826 / 0.3333` |
| **`logistic_regression` (V2.1 Matched Split)** | Matched V1 Fold Groupings (`702`w) | `0.3647` | `0.3646` | `0.3509` | `0.3889` | `0.3704` | `0.4565 / 0.5000` |
| **`random_forest` (V2.1, 13 feat)** | Primary V2.1 SGKF (`702`w / `36`v) | `0.3205` | `0.3202` | `0.3210` | `0.4167` | `0.4182` | `0.2913 / 0.4167` |
| **`random_forest` (V2.1 Matched Split)** | Matched V1 Fold Groupings (`702`w) | `0.3604` | `0.3598` | `0.3604` | `0.4167` | `0.4181` | `0.2957 / 0.3333` |

*(Secondary Majority-Vote Video Metrics: V1 `LR` `0.5000` Acc / `0.4960` F1; V1 `RF` `0.3889` / `0.3590`; V2.1 Primary `LR` `0.3056` / `0.2910`; V2.1 Primary `RF` `0.3889` / `0.3821`; V2.1 Matched `RF` `0.4444` Acc / `0.4439` F1.)*

### 3.2 Confusion Matrices (`[ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY]`) & Per-Class Breakdown

- **V1 `logistic_regression`:**
  - Window (`704`): `[[125, 12, 102], [68, 88, 78], [74, 60, 97]]` (`ALERT` P/R `0.4682/0.5230`, `SLIGHT` `0.5500/0.3761`, `HD` `0.3502/0.4199` — `74/231` critical `HD->ALERT` misses).
  - Video Mean-Prob (`36`): `[[6, 1, 5], [3, 5, 4], [3, 3, 6]]` (`ALERT` `0.5000/0.5000`, `SLIGHT` `0.5556/0.4167`, `HD` `0.4000/0.5000`).
- **V1 `random_forest`:**
  - Window (`704`): `[[88, 111, 40], [64, 106, 64], [66, 119, 46]]` (`HD` collapses: `0.3067/0.1991`, `119/231` pushed to `SLIGHTLY_DROWSY`).
  - Video Mean-Prob (`36`): `[[6, 5, 1], [3, 7, 2], [3, 7, 2]]` (`HD` precision `0.4000`, recall **`0.1667`**).
- **V2.1 Primary `logistic_regression`:**
  - Window (`702`): `[[104, 67, 67], [103, 44, 87], [64, 78, 88]]` (`SLIGHTLY_DROWSY` collapses: `0.2328/0.1880`; `64/230` `HD->ALERT`).
  - Video Mean-Prob (`36`): `[[5, 4, 3], [5, 1, 6], [3, 5, 4]]` (`SLIGHTLY_DROWSY` `0.1000/0.0833`; `ALERT` `0.3846/0.4167`; `HD` `0.3077/0.3333`).
- **V2.1 Primary `random_forest`:**
  - Window (`702`): `[[84, 98, 56], [77, 74, 83], [66, 97, 67]]` (`ALERT` `0.3700/0.3529`, `SLIGHT` `0.2751/0.3162`, `HD` `0.3252/0.2913`).
  - Video Mean-Prob (`36`): `[[6, 4, 2], [5, 4, 3], [2, 5, 5]]` (`ALERT` `0.4615/0.5000`, `SLIGHT` `0.3077/0.3333`, `HD` `0.5000/0.4167`).

---

## 4. Methodological Problems & Reliability Findings

1. **Evaluation Mechanics Are Clean & Reproducible:** Both V1 and V2.1 verify **zero participant overlap** between train/val folds, **per-fold `SimpleImputer` / `StandardScaler` fitting**, exact `0.0` recalculation delta, and proper separation of video-level vs window-level evaluation.
2. **Why Historical V1 Results Overstate Honest Generalization & Cannot Compare Directly to V2.1:**
   - V1 (`0.4722` LR Video Acc) is inflated/confounded by `valid_measurement_count` framerate leakage, unclipped `>30s` carryover timers (`425/704` rows), and `0.21` EAR threshold saturation.
   - Switching `uta_rldd_features.csv` (`704` rows, native FPS, 17 features) to `uta_rldd_features_v2_1.csv` (`702` rows, 15 FPS, 13 features) altered `StratifiedGroupKFold(random_state=42)` participant assignments (`V1: [04,06,11],[01,07,12],...` vs `V2.1: [05,06,11],[01,04,12],...`). With only `2–3` participants (`6–9` videos) per validation fold, swapping 1–2 participants alone swung `LR` Video Acc from `0.2778` to `0.3889` (`+11.1 pp` on exact same V2.1 features!).
3. **Zero Validated Cross-Subject Separation Today:** Uncalibrated V2.1 models sit near 3-class chance (`0.27–0.42` Video Acc; negative held-out LR permutation importance on `left_ear=-0.0571`, `avg_ear=-0.0284`, RF on `avg_mar=-0.0372`).
4. **Code & Engineering Defects Discovered:**
   - **Pickled `ZeroBlinkDurationImputer` Attribute Drift ([preprocessing.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/preprocessing.py)):** Saved V1 `model.joblib` objects predate `blink_rate_col` in `__init__`; calling `.get_params()` or `clone()` raises `AttributeError: 'ZeroBlinkDurationImputer' object has no attribute 'blink_rate_col'` (runtime `.predict()` still succeeds via `blink_count_col` first).
   - **V1 Train–Serve Skew & FPS Fragility ([deployment_compatibility_audit.json](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/audit/deployment_compatibility_audit.json)):** V1 trained uncalibrated (`0.21`) at 20–30 FPS, whereas runtime runs with calibrated `neutral_baseline.json` (`0.2309` close threshold) and webcam ~13–24 FPS (`2 FPS` live test yields `97.9%` false `HIGHLY_DROWSY` on open eyes due to `valid_measurement_count`).
   - **Runtime RF CPU Bottleneck ([predictor.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/ml/predictor.py), [monitor_service.py](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/src/sleepwatch/dashboard/monitor_service.py)):** Executes both `predict()` and `predict_proba()` (400 trees/frame) on **every frame** (`36.49 ms/frame`, `87.6%` of a 24 FPS budget).
   - **Calibration `min_ear = 0.18` Rejects Healthy Narrow-Aperture Users:** Rejects `6/12` Fold1 `ALERT` clips (`0.1435–0.1679`) and `22/36` proxy opening segments (`phase4_2` / `phase4_6`).
   - **Secondary Utility Issues:** `evaluate.py` breaks majority-vote ties optimistically toward `ALERT`; `scripts/evaluate_ml.py` & `scripts/compare_classifiers.py` default `--split-json` points to non-existent `baseline_evaluation_split_assignments.json` (`test_groups`) instead of CV `folds`.

---

## 5. Feature Strategy

### 5.1 Immediate Calibration-Independent Representation (Achievable With Existing Pipeline Infrastructure)
Without paired neutral calibration clips, absolute EAR levels (`avg_ear`, `left_ear`, `right_ear`, `ear_p10`, `ear_p90`) act predominantly as subject/camera-angle fingerprints ($\eta^2=0.78$) rather than fatigue detectors ($\eta^2=0.03$). A disciplined derived-feature experiment (`Schema V2.2` / controlled ablation without altering existing frozen schemas) should test **scale-normalized & de-correlated invariants computed cleanly from existing V2.1 or cached features**:
1. **Drop Raw Collinear Identity Proxies from Linear Models:** Remove raw `left_ear`, `right_ear`, `ear_p90`, and optionally test removing uncalibrated `avg_ear` vs retaining minimal de-correlated sets so linear weights do not fit extreme subject clusters (`0.14` vs `0.54`).
2. **Normalize Amplitude-Dependent Dispersion & Quantiles:**
   - Keep `ear_p10_to_p90_ratio` (strongest pooled invariant: $\eta^2_{\text{class}} = 0.0846$, `11/12` `HD < ALERT`).
   - Add scale-normalized spread: `ear_cv = ear_std / avg_ear`, `ear_rel_iqr = ear_iqr / max(ear_p90, eps)` (or `ear_iqr / ear_p50`), and normalized depth `1.0 - ear_p10_to_p90_ratio` so wide-eyed (`0.54`) and narrow-eyed (`0.15`) blink excursions sit on a comparable `[0, 1]` scale.
   - Add normalized bilateral eye asymmetry `|left_ear - right_ear| / avg_ear` (removing absolute scale while flagging asymmetric occlusion/pose skew).
3. **Observation Quality & Confound Hygiene:** Keep `measurement_coverage_ratio` (`<= 30s` time-integrated; never `valid_measurement_count`), optionally flag/weight windows `< 0.98` coverage where `mar_std` / `ear_std` spike `3–5.6x`, and retain `avg_mar`, `mar_std`, `pitch_std` strictly for non-linear tree/boosting interactions (never assuming linear monotonicity).
4. **Causal Temporal Context (Only When Safe):** Avoid adjacent 30s `x_t - x_{t-1}` differencing (`r = 0.9895` erases tonic drowsiness) and avoid opening-window (`w0`) normalization on UTA-RLDD (`w0` already drowsy). Keep within-window distributional dynamics (plus optional future frame-level blink-kinematic / closure-bout quantiles if re-extracted).

### 5.2 Calibration-Dependent Path (Future Calibrated Data Prerequisite)
Full `26`-feature Schema `V2.1` (`perclos`, `relative_ear_to_baseline`, `blink_rate_per_min`, `prolonged_closure_count`, `head_nod_rate_per_min`, `active_head_down_ms`) unlocks a **3–4x stronger** within-subject class signal (`centered ear_p10 eta2 = 0.1751`), **strictly gated behind paired pre-session `dedicated_calibration` datasets with revised scale-invariant `CalibrationQualityConfig` gates**. Never train calibrated models using UTA-RLDD opening proxies or `0.21` defaults.

---

## 6. Model Candidate Comparison

All feasible candidates already exist in `scikit-learn 1.9.1` (zero heavy dependency risk). **Deep learning (CNNs/LSTMs/Transformers) is explicitly rejected**: with `12`–`60` subjects and coarse weak video labels, deep networks overfit subject textures/angles, violate real-time CPU budgets alongside MediaPipe, and cannot conjure missing baseline geometry.

| Model Candidate | Mechanics & Regularization Needed | Sufficiency on UTA-RLDD Fold1 (`N=12`) | Strengths / Weaknesses for This Project | Verdict |
|---|---|---|---|---|
| **`DummyClassifier`** (`most_frequent` / `stratified`) | Reference zero-skill floor | Always required | Establishes true balanced/macro-F1 chance floor (`0.169–0.333`). | **Mandatory Benchmark** |
| **`LogisticRegression`** (`C`-regularized L2/ElasticNet, class-balanced) | Low-variance linear boundary; requires de-correlated scale-invariant inputs (`V2.2`) | Best suited parameter count for `N=12..60`; fails cleanly if raw EAR offsets dominate | Fast (`~2–3 ms`), monotonic probabilities, transparent coefficients; misses U-shaped closed-vs-open variance interactions unless ratios/non-linear features capture them. | **Recommended Core Baseline (+ Ordinal Variant)** |
| **Ordinal Two-Stage LR / Linear Classifier** | Binary Model 1: `ALERT` vs `{SD, HD}`; Model 2: `SLIGHTLY` vs `HIGHLY_DROWSY` | Well suited to `12`–`60` ordered classes (`0 < 5 < 10`) | Respects ordered severity, minimizes catastrophic `HIGHLY_DROWSY -> ALERT` jumps vs unordered 3-way softmax. | **Recommended Primary Exploratory Formulation** |
| **`RandomForestClassifier`** (Regularized: `max_depth=4..6`, `min_samples_leaf=10..20`, `class_weight="balanced_subsample"`) | Ensemble variance smoothing; shallow constrained trees prevent subject memorization | Unconstrained trees overfit `12` subjects (`5.5 MB`, `36 ms` CPU); constrained shallow RF fits cleanly | Captures non-linear interactions (`ratio` + `pitch_std` + `mar_std`); immune to monotonic scaling; requires depth/leaf caps for `<5 ms` inference. | **Recommended Non-Linear Comparator (Bounded)** |
| **`ExtraTreesClassifier`** (Constrained: `max_depth=4..6`, `min_samples_leaf=10..20`) | Randomized split thresholds further reduce variance across small subject groups | Better bias/variance trade-off than greedy RF on `12`–`60` subjects with correlated features | Less sensitive to individual outlier participants (`P04/P06/P11` split dominance), fast training/inference in `sklearn`. | **Recommended Strong Non-Linear Candidate** |
| **`HistGradientBoostingClassifier`** (`max_depth=3..4`, `min_samples_leaf=20..30`, `l2_regularization>=1.0`, `max_iter=50..150`) | Native `NaN` handling, shallow additive trees, L2 shrinkage | High overfitting risk on `N=12` unless aggressively regularized (`depth<=3`); stronger once `N>=48–60` | Handles missing `avg_blink_duration_ms` or optional calibrated features natively without `SimpleImputer` artifacts; prone to fitting noise on weak labels if unregularized. | **Secondary Regularized Comparator (Strictly Shallow)** |
| **Deep Neural Nets / Temporal CNNs / XGBoost / LightGBM** | High-capacity architectures or unbundled external GBDT libraries | **Severely insufficient** (`12` subjects / `36` videos; external GBDTs not installed in `.venv`) | Massive overfitting, weak scientific defensibility, latency overhead, unnecessary dependency complexity. | **Rejected / Not Justified** |

---

## 7. Recommended Final ML Approach

To complete the SLEEPWATCH AI final project rigorously without stalling on clinical multi-month Stage B collection:

1. **Scope Choice:** Deliver a **Dual-Track Hybrid Architecture** where **Phase 3 `RuleClassifier` remains the primary real-time safety & state classifier**, while **ML serves as an experimental, interpretable, secondary advisory benchmark** evaluated honestly on real video benchmarks.
2. **Primary ML Track (`Calibration-Independent De-Correlated Tabular Pipeline`):**
   - Construct an isolated **scale-invariant & de-correlated feature extractor/selector (`V2.2` derived cleanly from verified V2.1/window definitions)**: remove absolute subject-identifying EAR copies for linear models while keeping `ear_p10_to_p90_ratio`, normalized dispersion (`ear_cv`, `ear_iqr_to_p90`), normalized eye asymmetry, `avg_mar`, `mar_std`, `pitch_std`, and `measurement_coverage_ratio` (`2`-tier ablation vs full 13-feature V2.1 baseline so every delta is proven transparently).
   - Compare **Ordered/Ordinal Logistic Regression**, **Multinomial Regularized Logistic Regression**, **Constrained `ExtraTreesClassifier`**, **Constrained `RandomForestClassifier`**, and **Shallow Regularized `HistGradientBoostingClassifier`** strictly against **`DummyClassifier`** and **Phase 3 `RuleClassifier`**, with **Zero hyperparameter chasing on Fold1** (pre-specified conservative regularization defaults).
3. **Optional Dataset Strength Multiplier (Without Modifying Labels or Training on Pilot Data):**
   - If **official UTA-RLDD Folds 2–5** are downloaded/extracted by the user (`60` participants, `180` videos total), evaluate on the **official 5-fold UTA-RLDD participant protocol** (`48 train / 12 test` per fold), shrinking test-fold quantization noise from `±11–17%` down to `~±2.8%`. If only **Fold1 (`N=12`)** remains local, use **Leave-One-Participant-Out CV (`12` folds)** alongside **`5`-fold `StratifiedGroupKFold`** so small-fold boundary noise is quantified transparently.
4. **Never Overclaim:** Report honest `Macro F1`, `Balanced Accuracy`, `HIGHLY_DROWSY` recall, and confusion matrices even if calibration-independent accuracy remains near chance or modest on uncalibrated Fold1. In an academic capstone/thesis, **diagnosing and bounding the generalization limit transparently scores higher scientifically than inflating CV metrics with leakage**.

---

## 8. Training & Validation Protocol

| Protocol Requirement | Concrete Enforced Specification |
|---|---|
| **Grouping & Splitting** | Strict `participant_id` disjointness verified by `assert_disjoint_groups()`. If `Folds 1–5` exist: official `5`-fold protocol (`test_fold=1..5`). On `Fold1`-only (`N=12`): report both **12-fold Leave-One-Participant-Out (`LOPO`)** and **5-fold `StratifiedGroupKFold` (`random_state=42`)**, plus participant-level dispersion across all `12` subjects. |
| **Fold-Local Preprocessing** | All imputers (`ZeroBlinkDurationImputer`, `SimpleImputer(median)`), scalers (`StandardScaler`), and feature projections live inside `sklearn.pipeline.Pipeline` cloned cleanly per training fold (`zero` pre-split statistics). Fix `ZeroBlinkDurationImputer` `__setstate__` / attributes before re-saving new artifacts. |
| **Class Weights & Imbalance** | Maintain balanced weighting (`class_weight="balanced"` / `"balanced_subsample"` or sample weights) and evaluate ordinal penalty behavior specifically on **`HIGHLY_DROWSY -> ALERT` critical false negatives**. |
| **Primary vs Diagnostic Granularity** | **Video-level (`session_id`) Mean-Probability OOF** = **Primary benchmark metric** matching native UTA-RLDD label granularity; conservative tie-breaker (`HIGHLY_DROWSY > SLIGHTLY_DROWSY > ALERT`) in majority-vote secondary check. **Window-level OOF** (`30s` non-overlapping) = diagnostic metric with explicit weak-label disclaimer. |
| **Required Baselines & Metrics** | Report `DummyClassifier (most_frequent)` + `DummyClassifier (stratified)` + `RuleClassifier` alongside every ML candidate. Mandatory metrics: **Accuracy**, **Balanced Accuracy**, **Macro F1**, **Per-Class Precision/Recall/F1 (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`)**, **`HIGHLY_DROWSY -> ALERT` FN count/rate**, **Confusion Matrices**, **Inference latency (`ms/call`)**, and **per-fold Mean ± Std** (plus participant min/max/IQR across all subjects). |
| **Calibration Integrity & Leakage Guard** | Never pass Stage A `calibration_pilot` captures into ML training/testing. Never feed `w0` opening UTA-RLDD frames as verified neutral baselines. Separate any future calibrated `26`-feature runs in isolated experiment directories under strict parity (`Phase 4.1.7`). |

---

## 9. Runtime Integration Plan

Preserve SLEEPWATCH AI's safe live architecture while cleanly fixing verified bottlenecks in the next implementation phase:

1. **Authoritative Hierarchy Preserved:**
   - **`RuleClassifier` stays Primary:** Drives `alertness_state`, timeline alerts, hysteresis escalation, `UNKNOWN` dropout protection, and sustained-closure `POSSIBLE_SLEEP` safety warnings.
   - **`MLPredictor` stays Secondary / Advisory (`ml_enabled = False` default):** Displayed cleanly in `#experimentalMlRow` and saved in `summary`/`timeline` fields solely as an experimental side-by-side signal with `EXPERIMENTAL_NOTICE`, never overriding `RuleClassifier` or generating autonomous safety alarms.
2. **Schema & Artifact Hygiene:**
   - Decide cleanly during Phase 4.2 implementation whether validated `V2.1` or `V2.2` calibration-independent models replace legacy V1 (`valid_measurement_count`-leaked) bundles in `models/ml/` (updating `MLConfig.feature_schema_version` intentionally with regression tests) OR remain selectable via explicit experimental model registry without silently mixing `1.0` (`17`-feat) vs `2.1`/`2.2` bundles (`FeatureSchemaError` guard already prevents silent mixing).
   - Keep `V1` runtime backwards-compatibility tests passing if V1 metadata remains supported, and add backward-safe `__setstate__` default for `blink_rate_col` in `ZeroBlinkDurationImputer`.
3. **Real-Time Latency & Throttling Fixes:**
   - Inside `MLPredictor.predict_from_feature_dict()`, execute **`predict_proba()` once** and derive `predicted_label` via `classes_[argmax]` when `predict_proba` exists (eliminating the `2x` double tree traversal in RF).
   - Inside `MonitoringService._run_loop()`, evaluate `MLPredictor` at **`~1 Hz` (every `1,000 ms`, aligned cleanly with `sample_log_interval_ms`)** rather than on every raw frame (`~13–30 FPS`), caching the latest `MLPredictionResult` for UI polling (`get_state_snapshot()`). Combined with constrained tree depths and single-pass `predict_proba()`, this cuts tree evaluations in half per call and shifts evaluation from every frame to once per second (expected to reduce live ML CPU overhead substantially below `36.491 ms/frame`).
4. **Uncalibrated / Missing-Data Safety Preserved:**
   - Keep `<10s` (`coverage_ratio < 0.333`) window sufficiency guards, finite-EAR checks, and strict calibrated-model `UNKNOWN` refusal whenever a baseline-conditioned bundle runs without `ACCEPTED` calibration.

---

## 10. Exact Next Implementation Steps (Actionable Phase 4.2b Plan)

Execute strictly in order **after approval of this audit strategy**:

1. **Step 1 — Fix Small Verified Infrastructure & Parity Bugs (Zero ML Performance Tuning):**
   - Add `__setstate__` fallback (`blink_rate_col = "blink_rate_per_min"`) in `ZeroBlinkDurationImputer` (`preprocessing.py`).
   - Fix `MLPredictor.predict_from_feature_dict()` single-pass `predict_proba` argmax derivation + update `MonitoringService._run_loop()` to throttle ML inference to `1,000 ms` (`~1 Hz`).
   - Change `evaluate_oof_video_aggregation()` (`evaluate.py`) majority-vote tie-breaker to conservative severity order (`HIGHLY_DROWSY > SLIGHTLY_DROWSY > ALERT`) and fix `--split-json` / `--cv-oof` handling in `scripts/evaluate_ml.py` and `scripts/compare_classifiers.py` with regression tests.
2. **Step 2 — External Benchmark Check (`Optional User Action`):**
   - Confirm whether full **UTA-RLDD Folds 2–5** can be placed under `data/raw/uta_rldd/` and extracted via `--schema-version 2.1 --target-fps 15`. If unavailable or out of time budget, lock scope explicitly as **UTA-RLDD Fold1 (`N=12`, `36` videos)** and run LOPO (`12`-fold) + `5`-fold SGKF cleanly.
3. **Step 3 — Define & Test Schema `V2.2` Scale-Invariant Feature Set + Multi-Model Comparison Script:**
   - Implement clean scale-invariant ratio/asymmetry feature helpers (keeping frozen `V1`, `V2.0`, and `V2.1` contracts untouched) + pre-registered model comparison suite (`Dummy` baselines, `LogisticRegression`, `OrdinalLogistic` wrapper, constrained `RandomForest`, `ExtraTrees`, and shallow `HistGradientBoostingClassifier`) in an isolated Phase 4.2 experiment module & CLI script (`outputs/ml/phase4_2_ml_development/`, `models/ml/experiments/phase4_2/`).
4. **Step 4 — Evaluate Model Trade-offs & Runtime Candidate Promotion Decision:**
   - Compare all candidates on participant-disjoint CV (Window + Video OOF, `HIGHLY_DROWSY -> ALERT` error cost, fold stability, live latency). Only promote a new bundle to `models/ml/` if it demonstrably clears chance/Dummy baselines cleanly without FPS/subject leakage; otherwise document it cleanly as an exploratory research model alongside authoritative `RuleClassifier`.
5. **Step 5 — Final Automated & End-to-End Verification:**
   - Update/extend unit + integration tests (`pytest`), run `scripts/benchmark_pipeline.py` with live ML enabled at `~1 Hz` to verify `<5%` added CPU overhead, and freeze final artifacts for Phase 5/report integration.

---

## 11. Expected Limitations & Academic Reporting Guidance

### Required Limitations to Disclose Openly
- **Partial Public Dataset Scope:** Current processed features cover **UTA-RLDD Fold1 (`12` subjects, `36` videos)** only — **NOT** the complete 60-participant UTA-RLDD benchmark unless Folds 2–5 are added later.
- **Weak Video-Level Supervision:** `30s` windows inherit whole-video class labels (`Alert`, `Low Vigilant`, `Drowsy`) rather than frame-accurate medical or KSS labels.
- **Automotive-to-Meeting Domain Gap:** UTA-RLDD captures drivers in cars rather than seated laptop workers (where speech MAR bursts, reading downward pitch, and laptop camera geometry differ, as also observed descriptively in Stage A `P003`).
- **Expected Modest Uncalibrated Accuracy:** Without personal baseline normalization across camera angles (`session eta2 = 0.9832`), cross-subject calibration-independent models face a real physical ceiling; **do not expect or promise high >80–90% accuracy on participant-disjoint Fold1**.
- **Stage A Pilot Isolation & Non-Clinical Boundary:** The `6` Stage A recordings (`P001`–`P004`, `3–4` biological volunteers) remain instrumentation telemetry only, never mixed into ML training, and SLEEPWATCH AI carries **zero clinical or safety certification validity**.

### Academic Reporting Standards
- Lead with **both** official baselines (`Majority/Dummy` & `RuleClassifier`), **Balanced Accuracy / Macro F1**, **Confusion Matrices**, and **`HIGHLY_DROWSY -> ALERT` false negative counts** rather than cherry-picking raw Accuracy.
- Contrast **V1 (uncalibrated + leaked FPS/carryover timers)** vs **V2.1/V2.2 (clean calibration-independent)** honestly, explaining *why* clean de-leaked models initially score lower or near chance on 12 uncalibrated subjects and how personal neutral calibration resolves the bottleneck conceptually (`Phase 4.1.6` centered $\eta^2$ diagnostic vs `Stage A` hardware insights).

---

## Final Recommendation for Next Implementation Phase

Proceed next to **Phase 4.2b — ML Runtime Hardening & Scale-Invariant Benchmark Implementation**:
1. Apply the surgical runtime/infrastructure bugfixes (`ZeroBlinkDurationImputer` `__setstate__`, single-pass `predict_proba`, `~1 Hz` live ML throttling in `MonitoringService`, conservative tie-break in `evaluate.py`).
2. Run the controlled **multi-model comparison** (`Dummy`, regularized `LogisticRegression` / Ordinal, constrained `RandomForest`, `ExtraTrees`, shallow `HistGradientBoostingClassifier`) over **de-correlated scale-invariant features** using strict participant-disjoint CV (plus LOPO on Fold1 or official 5-fold CV if UTA-RLDD Folds 2–5 are provided), maintaining strict read-only preservation of UTA-RLDD Folds and zero use of Stage A pilot captures for training.
