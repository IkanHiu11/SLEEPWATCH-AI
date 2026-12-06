# SLEEPWATCH AI — Phase 4.2c: V2.2 Feature Engineering Experiment Report

**Date:** 2026-12-06  
**Scope:** Isolated offline V2.2 feature engineering & participant-grouped evaluation on UTA-RLDD Fold1 (`V2.1` derived)  
**Status:** COMPLETED — Offline research experiment only (`130 passed, 0 failed` in full pytest suite; zero production runtime, schema, model, dataset, or calibration changes)

---

## 1. Executive Summary

We designed and evaluated an isolated **Schema `V2.2` (`2.2-experimental`)** calibration-independent feature representation on **UTA-RLDD Fold1 (`12` participants, `36` videos, `702` correlated 30s windows)** to test whether scale-normalized and de-correlated eye/mouth/quality features improve participant-disjoint classification over the **13-feature `V2.1` independent baseline**.

We compared three pre-specified feature configurations across five constrained `scikit-learn` candidates (`Dummy most_frequent`, `Dummy stratified`, regularized L2 `LogisticRegression(C=0.5)`, depth-constrained `RandomForest(max_depth=4, min_samples_leaf=10)`, and complexity-constrained `ExtraTrees(max_depth=4, min_samples_leaf=10)`) under two `5`-fold `StratifiedGroupKFold` partitions plus `12`-fold Leave-One-Participant-Out (`LOPO`) cross-validation.

**Primary Empirical Findings:**
1. **Linear Models Benefit Consistently From Removing Collinear Absolute EAR:** Removing raw subject-identifying EAR copies (`avg_ear`, `left_ear`, `right_ear`, `ear_p10`, `ear_p90`) and unnormalized `ear_std` / `ear_iqr` improved regularized `LogisticRegression` across all three protocols:
   - `sgkf_v21_primary` (`36` videos): Video Mean-Prob Accuracy **`0.2778` → `0.4167`** (`+13.9 pp`) and Macro F1 **`0.2703` → `0.3761`** (`+10.6 pp`) on `Config C`.
   - `sgkf_fold1_canonical` (`36` videos): Video Accuracy **`0.3611` → `0.4444`** (`+8.3 pp`) and Macro F1 **`0.3465` → `0.4219`** (`+7.5 pp`) on `Config C`.
   - `lopo_supplementary` (`12` participant folds): Video Accuracy **`0.3333` → `0.4167`** and Macro F1 **`0.3084` → `0.3802`** on `Config B` (`0.3889` / `0.3626` on `Config C`).
2. **Overall Multi-Class Performance Does NOT Consistently Surpass `V2.1`:** Despite higher raw accuracy in select configurations (`0.4722` RF on `Config B` primary SGKF, `0.4722` ET on `Config C` primary SGKF), **V2.2 does NOT produce a consistent cross-model or cross-protocol improvement over `V2.1`**:
   - In `sgkf_fold1_canonical`, `V2.1` (`Config A`) Constrained Random Forest (`0.5000` Video Acc / **`0.4943` Macro F1**) outperforms every `V2.2` configuration (`0.4372` highest `V2.2` Macro F1).
   - In `12`-fold `LOPO`, `V2.1` (`Config A`) Constrained ExtraTrees (`0.4444` Acc / **`0.4448` Macro F1**) and Constrained Random Forest (`0.4444` Acc / `0.4410` Macro F1) still lead `V2.2` (`0.4264` highest `V2.2` Macro F1).
   - Across `V2.2`, intermediate class **`SLIGHTLY_DROWSY` recall collapses sharply (`0.000–0.167`)** and critical **`HIGHLY_DROWSY → ALERT` misses** worsen on `sgkf_v21_primary` (`4–6/12` in `V2.2` vs `2/12` in `V2.1` RF/ET).
3. **Decision:** Retain **`V2.1` as the existing offline experimental reference** and keep `RuleClassifier` strictly primary (`ml_enabled = False`) in production. Document `V2.2` normalized features (`ear_cv`, `ear_p10_to_p90_ratio`, `normalized_eye_asymmetry`) as informative de-correlated inputs for linear models and next-phase representation design, while recognizing that **uncalibrated Fold1 (`N=12`)** hits a physical offset ceiling rather than a mere feature-algebra bottleneck.

---

## 2. V2.2 Schema & Feature Formulas (`2.2-experimental`)

Implemented in an isolated module (`src/sleepwatch/ml/v2_2_features.py`), derived solely from `data/processed/uta_rldd_features_v2_1.csv` without modifying `src/sleepwatch/ml/feature_builder.py` or production `config.py`.

### 2.1 Candidate Feature Definitions & Edge-Case Guards

All denominator-based divisions share a unified helper (`compute_safe_normalized_ratio`) enforcing finite inputs and `abs(avg_ear) >= MIN_EAR_DENOMINATOR` (`0.01`, matching `MIN_EAR_RATIO_DENOMINATOR = 0.01` in `feature_builder.py`). Zero denominators, near-zero (`< 0.01`) denominators, negative spreads, and non-finite (`NaN`/`inf`) values explicitly yield `NaN` rather than fabricated numbers.

| # | Feature Name | Formula & Guard | Source Columns | Physical Intent |
|---|---|---|---|---|
| 1 | `ear_p10_to_p90_ratio` | `clip(ear_p10 / ear_p90, 0.0, 1.0)` when finite & `ear_p90 >= 0.01`, else `NaN` | `ear_p10_to_p90_ratio` (from `ear_p10`, `ear_p90`) | Tail-to-ceiling eye-closure depth invariant to aperture baseline |
| 2 | `ear_cv` | `ear_std / abs(avg_ear)` when finite, `ear_std >= 0`, `abs(avg_ear) >= 0.01`, else `NaN` | `ear_std`, `avg_ear` | Scale-normalized L2 eye-aperture dispersion |
| 3 | `ear_iqr_ratio` | `ear_iqr / abs(avg_ear)` when finite, `ear_iqr >= 0`, `abs(avg_ear) >= 0.01`, else `NaN` | `ear_iqr`, `avg_ear` | Scale-normalized central interquartile EAR spread |
| 4 | `normalized_eye_asymmetry` | `abs(left_ear - right_ear) / abs(avg_ear)` when finite & `abs(avg_ear) >= 0.01`, else `NaN` | `left_ear`, `right_ear`, `avg_ear` | Bilateral ocular / camera-angle openness asymmetry |
| 5 | `avg_mar` | `avg_mar` when finite & `>= 0`, else `NaN` | `avg_mar` | Within-window mean mouth aspect ratio |
| 6 | `mar_std` | `mar_std` when finite & `>= 0`, else `NaN` | `mar_std` | Within-window MAR standard deviation |
| 7 | `pitch_std` | `pitch_std` when finite & `>= 0`, else `NaN` | `pitch_std` | Within-window head pitch dispersion |
| 8 | `measurement_coverage_ratio` | `measurement_coverage_ratio` when finite in `[0.0, 1.0]`, else `NaN` | `measurement_coverage_ratio` | Time-integrated fraction of window with valid landmarks |
| 9 | `missing_face_percentage` | `missing_face_percentage` when finite in `[0.0, 100.0]`, else `NaN` | `missing_face_percentage` | Percentage of window duration with missing face |

### 2.2 Pre-Specified Feature Configurations (No Combinatorial Search)

- **Config A (`config_a_v2_1_baseline`, 13 features):** Existing `V2.1` independent-feature set (`avg_ear`, `left_ear`, `right_ear`, `ear_std`, `ear_iqr`, `ear_p10`, `ear_p90`, `ear_p10_to_p90_ratio`, `avg_mar`, `mar_std`, `pitch_std`, `measurement_coverage_ratio`, `missing_face_percentage`).
- **Config B (`config_b_v2_2_compact`, 9 features):** All 9 normalized / de-identified candidate features (`ear_p10_to_p90_ratio`, `ear_cv`, `ear_iqr_ratio`, `normalized_eye_asymmetry`, `avg_mar`, `mar_std`, `pitch_std`, `measurement_coverage_ratio`, `missing_face_percentage`). Raw collinear EAR copies (`avg_ear`, `left_ear`, `right_ear`, `ear_p10`, `ear_p90`) are excluded.
- **Config C (`config_c_v2_2_pruned`, 5 features):** Pre-specified non-redundant core (`ear_p10_to_p90_ratio`, `ear_cv`, `normalized_eye_asymmetry`, `avg_mar`, `measurement_coverage_ratio`), excluding candidates previously flagged as redundant or noisy by the Phase 4.2 audit and unsupervised predictor correlation analysis (`ear_iqr_ratio` collinear with `ear_cv` `r=+0.704` & `ratio` `r=-0.709`; `missing_face_percentage` inverse of `measurement_coverage_ratio` `r=-0.885`; `mar_std` artifact-coupled with missing face `r=-0.619` and low class signal `eta2=0.0055`; `pitch_std` near-zero class signal `eta2=0.00033`).

### 2.3 Excluded Columns & Integrity Verification

All 13 baseline-dependent `V2.1` features (`relative_ear_to_baseline`, `perclos`, blink/yawn/nod counts/rates, relative pose deltas) remain strictly `NaN` (0 fabricated values enforced programmatically) and are excluded from all configs. All identifiers, labels, timestamps, FPS proxies, and rule states are explicitly blocked (`verify_no_feature_leakage`). Across `702` Fold1 rows:
- Minimum observed `abs(avg_ear) = 0.0938` (`0` zero-EAR rows, `0` low-denominator guards triggered, `0` unexpected NaNs, `0` infinities).
- Derived values match identically across repeat runs (`deterministic_feature_sha256 = cc386975b3d5d20ec72ec27d91887c08a5c5964e54301575f72671ba211e97a9`).

---

## 3. Dataset Description

- **Source:** `data/processed/uta_rldd_features_v2_1.csv` (`SHA-256: 6c3b847f8ccb07864d7b4fcb64d331a94a5eb7bb7b645ccbcd0eb53ad7ad1d69`), derived strictly from **UTA-RLDD Fold1 only** (`12` of `60` official subjects).
- **Scale & Granularity:**
  - **`12` participants** (`01`–`12`)
  - **`36` videos** (`session_id`: `3` videos per participant — 1 `ALERT`, 1 `SLIGHTLY_DROWSY`, 1 `HIGHLY_DROWSY`)
  - **`702` non-overlapping `30s` temporal windows** (`238` `ALERT`, `234` `SLIGHTLY_DROWSY`, `230` `HIGHLY_DROWSY`), uniformly extracted at `15.0` FPS with `calibration_status = "uncalibrated_no_baseline"`.
- **Stage A Segregation:** Zero Stage A pilot recordings (`outputs/calibration_pilot/`) were inspected or used.
- **Correlated Window Warning:** The `702` windows inherit video-level weak labels across `~14–23` temporally correlated segments per recording; they do **not** represent `702` independent participants.

---

## 4. Evaluation Protocol

- **Three Participant-Grouped Protocols (Zero Participant Overlap Enforced via `assert_disjoint_groups`):**
  1. **`sgkf_v21_primary` (`5`-fold `StratifiedGroupKFold`):** Uses exact Fold1 V2.1 baseline partitions (`outputs/ml/phase4_5_v2_1/fold_assignments.json`: `[05,06,11]`, `[01,04,12]`, `[02,03]`, `[08,10]`, `[07,09]`) for direct comparison with Phase 4.1.5 `V2.1`.
  2. **`sgkf_fold1_canonical` (`5`-fold `StratifiedGroupKFold`):** Uses canonical Fold1 split assignments (`outputs/ml/fold1_cv_split_assignments.json`: `[04,06,11]`, `[01,07,12]`, `[08,10]`, `[03,05]`, `[02,09]`) to quantify split-boundary sensitivity across the `12` subjects.
  3. **`lopo_supplementary` (`12`-fold Leave-One-Participant-Out):** Holds out `1` participant (`3` videos: `1` per class) per fold trained on the remaining `11` participants (`33` videos).
- **Fold-Local Preprocessing:** Fresh `Pipeline` instances cloned per fold (`SimpleImputer(strategy="median")` and `StandardScaler()` for Logistic Regression fitted exclusively on training folds; verified programmatically in unit tests).
- **Model Candidates (`scikit-learn` only, `random_state=42`, zero test-fold hyperparameter tuning):**
  - `dummy_most_frequent` (majority-class baseline — note: in folds with `ALERT` vs `SLIGHTLY_DROWSY` training counts `178 vs 179`, Fold 1 majority tie-breaks to `SLIGHTLY_DROWSY`, producing split majority guesses of `27 ALERT / 9 SLIGHTLY_DROWSY` across OOF).
  - `dummy_stratified` (class-prior random baseline).
  - `logistic_regression`: `LogisticRegression(C=0.5, penalty="l2", class_weight="balanced", max_iter=1000, random_state=42)` with fold-local `StandardScaler`.
  - `random_forest`: `RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=10, class_weight="balanced_subsample", random_state=42)`.
  - `extra_trees`: `ExtraTreesClassifier(n_estimators=200, max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=42)`.
- **Primary vs Supplementary Granularity:** Primary metrics aggregate OOF predicted probabilities per video (`session_id`, `n = 36` across `12` participants); window-level OOF metrics (`n = 702` correlated windows) are reported explicitly as supplementary diagnostics only.

---

## 5. V2.1 vs V2.2 Comparison (Across All Protocols)

### 5.1 Primary Protocol (`sgkf_v21_primary`: `12` Participants, `36` Videos, `702` Correlated Windows)

| Config (# Feat) | Model | Vid Acc | Vid Bal Acc | Vid Macro F1 | Vid Maj-Vote Acc / F1 | `HD` Recall (Vid) | `HD→ALERT` Misses | Fold Vid Acc (Mean±Std) | Win Acc / F1 *(Supp.)* |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| Baseline (`—`) | `dummy_most_frequent` | `0.3333` | `0.3333` | `0.2491` | `0.3333 / 0.2491` | `0.0000` | `9/12` | `0.3333 ± 0.0000` | `0.3319 / 0.2449` |
| Baseline (`—`) | `dummy_stratified` | `0.1667` | `0.1667` | `0.1844` | `0.1667 / 0.1844` | `0.4167` | `5/12` | `0.1667 ± 0.0393` | `0.2849 / 0.2853` |
| **Config A (`V2.1`, 13)** | `logistic_regression` | `0.2778` | `0.2778` | `0.2703` | `0.3056 / 0.2910` | `0.3333` | `3/12` | `0.2778 ± 0.1416` | `0.3447 / 0.3385` |
| **Config B (`V2.2 Compact`, 9)** | `logistic_regression` | `0.3333` | `0.3333` | `0.3109` | `0.3889 / 0.3686` | `0.3333` | `6/12` | `0.3333 ± 0.1416` | `0.3946 / 0.3851` |
| **Config C (`V2.2 Pruned`, 5)** | `logistic_regression` | **`0.4167`** | **`0.4167`** | **`0.3761`** | `0.3889 / 0.3468` | **`0.4167`** | `5/12` | `0.4111 ± 0.1826` | `0.4145 / 0.3953` |
| **Config A (`V2.1`, 13)** | `random_forest` | `0.4167` | `0.4167` | `0.4199` | `0.3333 / 0.3310` | `0.4167` | **`2/12`** | `0.4111 ± 0.0745` | `0.3561 / 0.3550` |
| **Config B (`V2.2 Compact`, 9)** | `random_forest` | **`0.4722`** | **`0.4722`** | **`0.4375`** | `0.3333 / 0.3080` | **`0.5000`** | `5/12` | `0.4778 ± 0.1449` | `0.3561 / 0.3486` |
| **Config C (`V2.2 Pruned`, 5)** | `random_forest` | `0.4444` | `0.4444` | `0.4185` | `0.3611 / 0.3255` | **`0.5000`** | `4/12` | `0.4556 ± 0.1383` | `0.3533 / 0.3419` |
| **Config A (`V2.1`, 13)** | `extra_trees` | `0.4444` | `0.4444` | **`0.4459`** | `0.4167 / 0.4091` | `0.4167` | **`2/12`** | `0.4333 ± 0.0994` | `0.4245 / 0.4233` |
| **Config B (`V2.2 Compact`, 9)** | `extra_trees` | `0.4444` | `0.4444` | `0.3893` | `0.3889 / 0.3191` | `0.4167` | `6/12` | `0.4333 ± 0.0994` | `0.4046 / 0.3701` |
| **Config C (`V2.2 Pruned`, 5)** | `extra_trees` | **`0.4722`** | **`0.4722`** | `0.4055` | `0.4722 / 0.3667` | `0.4167` | `5/12` | `0.4667 ± 0.1449` | `0.4160 / 0.3636` |

*(Historical unconstrained Phase 4.1.5 V2.1 reference from `outputs/ml/phase4_5_v2_1/evaluation.json`: `LR` `0.2778` Acc / `0.2703` Macro F1; `RF (200 trees, unpruned)` `0.4167` Acc / `0.4182` Macro F1.)*

### 5.2 Sensitivity Across Canonical Fold1 SGKF & 12-Fold LOPO

| Protocol | Config | LR Vid Acc / F1 (`HD→AL`) | RF Vid Acc / F1 (`HD→AL`) | ET Vid Acc / F1 (`HD→AL`) |
|---|---|---|---|---|
| `sgkf_fold1_canonical` (5f) | **A (`V2.1`, 13)** | `0.3611 / 0.3465` (`4/12`) | **`0.5000 / 0.4943`** (`3/12`) | `0.3889 / 0.3897` (`3/12`) |
| `sgkf_fold1_canonical` (5f) | **B (`V2.2`, 9)** | `0.4444 / 0.4131` (`6/12`) | `0.4722 / 0.4096` (`5/12`) | `0.4167 / 0.3241` (`7/12`) |
| `sgkf_fold1_canonical` (5f) | **C (`V2.2`, 5)** | `0.4444 / 0.4219` (`3/12`) | `0.4722 / 0.4372` (`4/12`) | `0.4167 / 0.3476` (`5/12`) |
| `lopo_supplementary` (12f) | **A (`V2.1`, 13)** | `0.3333 / 0.3084` (`4/12`) | `0.4444 / 0.4410` (`3/12`) | **`0.4444 / 0.4448`** (`3/12`) |
| `lopo_supplementary` (12f) | **B (`V2.2`, 9)** | `0.4167 / 0.3802` (`4/12`) | `0.4167 / 0.3999` (`3/12`) | `0.4167 / 0.3714` (`4/12`) |
| `lopo_supplementary` (12f) | **C (`V2.2`, 5)** | `0.3889 / 0.3626` (`4/12`) | `0.4444 / 0.4264` (`2/12`) | `0.4167 / 0.3704` (`4/12`) |

---

## 6. Model Comparison, Confusion Matrices & Safety Diagnostics

### 6.1 Video-Level OOF Confusion Matrices (`sgkf_v21_primary`, Rows/Cols = `[ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY]`)

- **Config A (`V2.1`):**
  - `logistic_regression`: `[[5, 4, 3], [5, 1, 6], [3, 5, 4]]` (`ALERT` P/R/F1 `0.385/0.417/0.400`, `SD` `0.100/0.083/0.091`, `HD` `0.308/0.333/0.320`)
  - `random_forest`: `[[5, 5, 2], [4, 5, 3], [2, 5, 5]]` (`ALERT` `0.455/0.417/0.435`, `SD` `0.333/0.417/0.370`, `HD` `0.500/0.417/0.455`)
  - `extra_trees`: `[[5, 3, 4], [2, 6, 4], [2, 5, 5]]` (`ALERT` `0.556/0.417/0.476`, `SD` `0.429/0.500/0.462`, `HD` `0.385/0.417/0.400`)
- **Config B (`V2.2 Compact`, 9 feat):**
  - `logistic_regression`: `[[7, 5, 0], [6, 1, 5], [6, 2, 4]]` (`ALERT` `0.368/0.583/0.452`, `SD` `0.125/0.083/0.100`, `HD` `0.444/0.333/0.381`)
  - `random_forest`: `[[9, 1, 2], [6, 2, 4], [5, 1, 6]]` (`ALERT` `0.450/0.750/0.562`, `SD` `0.500/0.167/0.250`, `HD` `0.500/0.500/0.500`)
  - `extra_trees`: `[[10, 2, 0], [6, 1, 5], [6, 1, 5]]` (`ALERT` `0.455/0.833/0.588`, `SD` `0.250/0.083/0.125`, `HD` `0.500/0.417/0.455`)
- **Config C (`V2.2 Pruned`, 5 feat):**
  - `logistic_regression`: `[[9, 3, 0], [6, 1, 5], [5, 2, 5]]` (`ALERT` `0.450/0.750/0.562`, `SD` `0.167/0.083/0.111`, `HD` `0.500/0.417/0.455`)
  - `random_forest`: `[[8, 2, 2], [6, 2, 4], [4, 2, 6]]` (`ALERT` `0.444/0.667/0.533`, `SD` `0.333/0.167/0.222`, `HD` `0.500/0.500/0.500`)
  - `extra_trees`: `[[11, 0, 1], [7, 1, 4], [5, 2, 5]]` (`ALERT` `0.478/0.917/0.629`, `SD` `0.333/0.083/0.133`, `HD` `0.500/0.417/0.455`)

### 6.2 Interpretation & Why Raw Accuracy Would Mislead

1. **Class-Collapse Trade-Off:** Although `Config B` `RF` and `Config C` `ET` reach `0.4722` video accuracy in `sgkf_v21_primary`, they achieve it largely by predicting **`ALERT` aggressively** (`20–23` out of `36` videos predicted `ALERT`, raising `ALERT` recall to `0.750–0.917` while dropping `SLIGHTLY_DROWSY` recall to `0.083–0.167`, vs `0.417–0.500` in `V2.1` trees).
2. **`HIGHLY_DROWSY → ALERT` Cost:** That shift increases severe `HIGHLY_DROWSY → ALERT` misses from `2/12` (`V2.1` `RF`/`ET`) to `4–6/12` in `sgkf_v21_primary`. Only in `lopo_supplementary` (`Config C` `RF`) did `HD→ALERT` match/edge `V2.1` (`2/12` vs `3/12`), still with collapsed `SLIGHTLY_DROWSY` F1 (`0.182` vs `0.385–0.480`).
3. **Top Learned Normalized Drivers (`sgkf_v21_primary`):**
   - `LogisticRegression` (`Config C`): `ear_cv` (`|coef|=0.558 ± 0.188`; `ALERT=-0.837`, `SD=+0.366`, `HD=+0.471`), `normalized_eye_asymmetry` (`0.306 ± 0.126`), `avg_mar` (`0.201`), `ear_p10_to_p90_ratio` (`0.199`), `measurement_coverage_ratio` (`0.172`).
   - `RandomForest` (`Config C` Gini): `ear_cv` (`0.270`), `normalized_eye_asymmetry` (`0.263`), `avg_mar` (`0.260`), `ear_p10_to_p90_ratio` (`0.206`), `measurement_coverage_ratio` (`0.0002`).
   - `ExtraTrees` (`Config C` Gini): `ear_p10_to_p90_ratio` (`0.364`), `ear_cv` (`0.325`), `normalized_eye_asymmetry` (`0.212`), `avg_mar` (`0.084`), `measurement_coverage_ratio` (`0.015`).

---

## 7. Fold-Level & Participant-Level Results

### 7.1 Fold-to-Fold Instability Across `5`-Fold SGKF

Video accuracy fluctuates dramatically across small `2–3` participant (`6–9` video) folds (`fold_and_participant_metrics.csv`):
- **`sgkf_v21_primary` Fold Video Acc Range (Folds 1..5):**
  - `Config A` `ET`: `[0.556, 0.444, 0.333, 0.500, 0.333]` (`mean 0.433 ± 0.099`)
  - `Config B` `RF`: `[0.556, 0.333, 0.333, 0.667, 0.500]` (`mean 0.478 ± 0.145`)
  - `Config C` `LR`: `[0.444, 0.444, 0.333, 0.667, 0.167]` (`mean 0.411 ± 0.183`)
- **`sgkf_fold1_canonical` Fold Video Acc Range (Folds 1..5):**
  - `Config A` `RF`: `[0.444, 0.556, 0.500, 0.667, 0.333]` (`mean 0.500 ± 0.124`)
  - `Config B` `LR`: `[0.444, 0.444, 0.500, 0.500, 0.333]` (`mean 0.444 ± 0.068`)
  - `Config C` `RF`: `[0.444, 0.222, 0.667, 0.667, 0.500]` (`mean 0.500 ± 0.184`)

### 7.2 LOPO (`12` Participants, `3` Videos Each: `0.00 / 0.33 / 0.67 / 1.00`)

Across the 12 individual subjects in `lopo_supplementary`:
- **`Config A` `ExtraTrees`**: `0.444 ± 0.217` (Participant `10` = `3/3`, `05, 11` = `2/3`, all remaining 9 subjects = `1/3`, `0` subjects with `0/3`).
- **`Config A` `RandomForest`**: `0.444 ± 0.164` (`4` subjects = `2/3`: `01, 03, 05, 08`; `8` subjects = `1/3`; `0` subjects with `0/3`).
- **`Config B` `LogisticRegression` / `RandomForest` / `ExtraTrees`**: each `0.417 ± 0.207` (`4` subjects = `2/3`, `7` = `1/3`, `1` = `0/3`: participant `09` in LR, `04` in RF, `06` in ET).
- **`Config C` `RandomForest`**: `0.444 ± 0.217` (`5` subjects = `2/3`: `05, 07, 08, 09, 10`; `6` = `1/3`; `1` = `0/3`: participant `04`).
- Removing absolute EAR helped subject `09` on `RF` (`0.33 → 0.67`) and `07, 08, 10` on `LR`, but worsened subject `04` on `RF` (`0.33 → 0.00`) and subject `03` on `RF` (`0.67 → 0.33`), demonstrating strong subject-specific interaction rather than uniform cohort-wide improvement.

---

## 8. Limitations & Risks

1. **Small Cohort (`N=12` Subjects / `36` Videos):** With only 2–3 held-out subjects per SGKF fold and 3 videos per subject in LOPO, flipping a single video shifts fold accuracy by `11–33 percentage points`, creating high overfitting and boundary-noise risk.
2. **Weak Video-Level Supervision:** Inheriting whole-video (`~10 min`) labels uniformly across `30s` windows introduces unavoidable label noise when subjects alternate between brief alert intervals and drowsiness episodes within one recording.
3. **Uncalibrated Physical Offset Ambiguity:** Scale-normalized metrics (`ear_cv`, `ear_p10_to_p90_ratio`) solve multiplicative EAR scaling bias between wide-eyed and narrow-eyed subjects, **not** tonic half-closed eyes without blinking (where low variability mimics open eyes without an individual baseline anchor).
4. **Domain Gap & Non-Clinical Scope:** UTA-RLDD reflects driver monitoring recordings rather than stationary office/study webcam geometry; neither `V2.1` nor `V2.2` establishes clinical validity, population generalization, or autonomous production safety.

---

## 9. Recommendation for Phase 4.2d

1. **Retain `V2.1` as the Offline Uncalibrated Reference & `RuleClassifier` as Production Primary:** Do **not** promote `V2.2` into production runtime (`ml_enabled = False` unchanged), because `V2.2` does not consistently outperform `V2.1` on Macro F1, LOPO participant stability, or `HIGHLY_DROWSY → ALERT` safety preservation.
2. **Preserve Normalized Findings for Next Experiments (`Phase 4.2d`):**
   - For linear models (`LogisticRegression` or future ordinal formulations), keep the de-correlated `Config C` core rather than collinear raw EAR copies.
   - To break past the `~0.40–0.49` uncalibrated ceiling, Phase 4.2d should prioritize **(a) expanding sample diversity** if official UTA-RLDD Folds 2–5 (`60` participants total) become available offline, and/or **(b) event/kinematic temporal dynamics** derived from raw landmarks or **genuinely calibrated within-subject relative trajectories** (never opening-window proxies) rather than searching smaller subsets on Fold1 (`N=12`).

---

## 10. Protected-File Integrity Verification

Every protected dataset, V1/V2.1 model bundle, calibration artifact, historical evaluation output, and production/ML source file matched its pre-experiment SHA-256 checksum character-for-character (`outputs/ml/phase4_2_v2_2/reproducibility_hashes.json`):

| Protected Asset | Verified SHA-256 (Identical Pre- & Post-Experiment) |
|---|---|
| `data/processed/uta_rldd_features.csv` | `F0E8AACBBC6291CC346D15E86E2F66A6685473B005367A773297330933CE9560` |
| `data/processed/uta_rldd_features_v2_1.csv` | `6C3B847F8CCB07864D7B4FCB64D331A94A5EB7BB7B645CCBCD0EB53AD7AD1D69` |
| `models/ml/logistic_regression/model.joblib` | `7E3DFC57209FFC41F5F864F0E24AB5915F4C768CBE261854223FE693F6DCE18E` |
| `models/ml/logistic_regression/metadata.json` | `433C021027834BAABF20CFE3E3FE581795200491A5CFDF657DEB7ED6256ADB40` |
| `models/ml/random_forest/model.joblib` | `2C1B42F3241A3A2E6A1FD51E3770CC6AE31DD36C33AEC820CAB74A8679CE7F31` |
| `models/ml/random_forest/metadata.json` | `5FD409159C313416880361991118A71DFE780BC5818641BCF3BD3FFEFAB85AFB` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/model.joblib` | `99516B7F1FA1C153243F0CB0EDD22BAF8511D253D9E5A57508F66642B7309229` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/metadata.json` | `A7AAD90B2661EE23E437094C27C63EF65D089A32627C0B91A2C98B02779D6C35` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/model.joblib` | `423E3A99F8135805AABA2CB6F713E2AB90727480ACB3C4501414A57504F27094` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/metadata.json` | `CF3C87E1A2A40B2A698D045F72589FB894A26CD315C814B980AD235236CBCEBB` |
| `outputs/calibration/neutral_baseline.json` | `32941AC7CC75A9BEA4C1D4E6BF25B66A7239E74641E75CDDF1A0CB6E17ACEFBF` |
| `outputs/ml/fold1_cv_evaluation.json` | `0ECB954C26773D2EF10FF4DE14D9D1F8B536DA9785A288ADE5D64F429F0E7741` |
| `outputs/ml/fold1_cv_split_assignments.json` | `EADB12B2FD2CF9070F4774E0DB422B421CB970D8C8A0D78365A6203AD5876D58` |
| `outputs/ml/phase4_5_v2_1/evaluation.json` | `77A123DBE33AD3C7EAB7ECEDC75FF8E1E37D519B8AF58B3D412A5EDF94404794` |
| `outputs/ml/phase4_5_v2_1/fold_assignments.json` | `4A2466282B7083BB57F7786A6E093F7489EC2D5AC8BD6343964CB53D612B9B99` |
| `src/sleepwatch/config.py` | `E1201BEB6C1C45760C76FA9ED6D07E52A7C5CDDDF71CEFB25EC6324B540689A8` |
| `src/sleepwatch/calibration.py` | `9E5CC82E5461772A5DEAEEB30092958536E780389FEDA30C220E80F9FEB40A50` |
| `src/sleepwatch/classification/rule_classifier.py` | `EF80A5E6A4487CFBAE1C49493E07BB377AECC2FFBD85B4FDD41C11B87047675F` |
| `src/sleepwatch/dashboard/monitor_service.py` | `0B98DC10E3148D0D10FECF2F19953DD2586AC9673E35ABA39675FD58C0287181` |
| `src/sleepwatch/dashboard/server.py` | `0DE5E19000F1EF15FD8C3E5D0EFCECE7899D4496E654ABDAC4C64D8D71DC304A` |
| `src/sleepwatch/ml/feature_builder.py` | `3720ED97D89B86061A4422F41F234CC80920F32FF4D9A955F6342DEECEFF3230` |
| `src/sleepwatch/ml/predictor.py` | `DC222CEDC81FA0810049991E69A210A066D3C16D36FF7D1DAEC27D4A11688FF4` |
| `src/sleepwatch/ml/preprocessing.py` | `2AB6AEFE173DF7D0DC777DA886CE093259F43D03A09079D3536455B1C8D53132` |
| `src/sleepwatch/ml/train.py` | `5FDAE3087A5BA11AD03E3399FC4EC73962E77C22E07A7502D81F00C3AE3AD2D7` |
| `src/sleepwatch/ml/evaluate.py` | `1B7FED9E398B4417F2DA60A242285DA83F1F15605AE09E86CDA51DB4891999F3` |
| `src/sleepwatch/ml/validation.py` | `8D629E11F8EF5A1712CD0AEEA6341022630CDA1C91328705B696D0BE9574B586` |

### New Isolated Phase 4.2c Files Added

- `src/sleepwatch/ml/v2_2_features.py`
- `src/sleepwatch/ml/phase4_2_v2_2_experiment.py`
- `scripts/run_v2_2_experiment.py`
- `tests/test_phase4_2c_v2_2.py` (`4/4` tests passed; full repository suite **`130 passed, 0 failed, 0 skipped`**)
- `outputs/ml/phase4_2_v2_2/` (`evaluation_results.json`, `model_comparison_summary.csv`, `fold_and_participant_metrics.csv`, `feature_schema_v2_2.json`, `uta_rldd_features_v2_2_candidates.csv` + metadata, OOF CSVs, `cm_video_*.png`, `reproducibility_hashes.json`, and this report).
