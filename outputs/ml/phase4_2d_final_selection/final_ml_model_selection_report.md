# SLEEPWATCH AI — Phase 4.2d: Final ML Model Selection & Research Freeze Report

**Date:** 2026-12-06  
**Status:** RESEARCH FREEZE COMPLETE — `V2.1` retained as offline experimental reference; **NO ML model approved for production alertness decisions** (`RuleClassifier` remains primary; `MLPredictor` disabled by default)

---

## 1. Executive Decision Summary

Following the Phase 4.2 pipeline audit, Phase 4.2b runtime hardening, and Phase 4.2c isolated `V2.2` feature experiment, this document establishes the frozen final machine learning decision for **SLEEPWATCH AI**:

1. **Selected Offline Experimental Reference:** **Schema `V2.1` (13 calibration-independent features)** paired with **Constrained/Balanced Random Forest** (`models/ml/experiments/phase4_5_v2_1/random_forest/` saved baseline; Phase 4.2c depth-constrained `V2.1 RandomForest` / `ExtraTrees` companion benchmarks in `outputs/ml/phase4_2_v2_2/`).
2. **Exploratory Feature Research Status (`V2.2`):** Schema `V2.2` (`config_b_v2_2_compact`, `config_c_v2_2_pruned`) is retained strictly as a documented **exploratory experiment**. Although removing collinear absolute EAR terms substantially rescued regularized `LogisticRegression` (`+7.5 pp` to `+10.6 pp` Video Macro F1 across all protocols), `V2.2` did not consistently surpass `V2.1` tree ensembles on Macro F1, Leave-One-Participant-Out (`LOPO`) stability, or avoidance of critical `HIGHLY_DROWSY → ALERT` misses.
3. **Historical Baseline (`V1`):** Legacy `17`-feature models (`models/ml/logistic_regression/`, `models/ml/random_forest/`) remain preserved strictly as deprecated historical baselines and backward-compatible Schema `1.0` runtime test fixtures; they are **not** scientifically valid due to verified FPS leakage (`valid_measurement_count`), unclipped `>30s` carryover timers, and fixed uncalibrated `EAR = 0.21` threshold saturation.
4. **Production Architecture Decision (`NO_PRODUCTION_ML_APPROVAL`):** **No trained ML classifier is approved for production alertness decisions.** Real-time drowsiness monitoring uses **`RuleClassifier` strictly as the primary engine** (`ml_enabled = False` default), while `MLPredictor` remains an opt-in, throttled (`~1 Hz`), non-overriding experimental sidecar (`UNKNOWN` and `POSSIBLE_SLEEP` safety states untouched).

---

## 2. Verified Evidence Audit Across Experiments & Protocols

All metrics below were directly verified against saved evaluation artifacts (`outputs/ml/fold1_cv_evaluation.json`, `outputs/ml/phase4_5_v2_1/evaluation.json`, and `outputs/ml/phase4_2_v2_2/evaluation_results.json`). **Results from different datasets (`704` vs `702` windows) or different split partitions are kept explicitly separated and are never pooled as identical test sets.**

### 2.1 Historical `V1` Baseline (Deprecated — Confounded by Leakage & Threshold Saturation)

- **Source Artifact:** `outputs/ml/fold1_cv_evaluation.json` (`data/processed/uta_rldd_features.csv`: `12` participants, `36` videos, `704` windows, native `15.03–30.17 FPS`, `17` features).
- **Split Protocol (`v1_sgkf`):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `704` rows (`val_folds = [04,06,11], [01,07,12], [08,10], [03,05], [02,09]`).

| Candidate | Video Acc (Mean-Prob) | Video Bal Acc | Video Macro F1 | Video Maj-Vote Acc / F1 | Window Acc / Macro F1 *(Supp.)* | Video CM (`[A, SD, HD]`) | `HD` Recall (Vid) / `HD→ALERT` |
|---|---:|---:|---:|---|---|---|---|
| `v1_logistic_regression` | `0.4722` | `0.4722` | `0.4735` | `0.5000 / 0.4960` | `0.4403 / 0.4409` | `[[6, 1, 5], [3, 5, 4], [3, 3, 6]]` | `0.5000` (`3/12`) |
| `v1_random_forest` (200t, full depth) | `0.4167` | `0.4167` | `0.3956` | `0.3889 / 0.3590` | `0.3409 / 0.3328` | `[[6, 5, 1], [3, 7, 2], [3, 7, 2]]` | `0.1667` (`3/12`) |

- **Why Rejected:** `valid_measurement_count` encoded participant/class FPS differences (`P11` `29.94` vs `15.03 FPS`, $\eta^2_{\text{part}} = 0.5976$); `425/704` windows carried pre-Phase 4.1.1 unclipped `max_eye_closure_duration_ms > 30,000 ms`; and fixed `EAR = 0.21` caused `6/12` `ALERT` videos to read `~100%` PERCLOS (`2 FPS` runtime sensitivity collapse). On `v1_random_forest`, `HIGHLY_DROWSY` recall dropped to `0.1667` (`2/12` videos).

### 2.2 Clean `V2.1` Experiments (`13` Calibration-Independent Features, `702` Windows, `15.0 FPS`)

- **Source Artifacts:** `outputs/ml/phase4_5_v2_1/evaluation.json` and `outputs/ml/phase4_2_v2_2/evaluation_results.json` (`data/processed/uta_rldd_features_v2_1.csv`: `12` participants, `36` videos, `702` windows, `0` unexpected NaNs, all `13` baseline-dependent features verified `NaN`).
- **Four Distinct Evaluation Protocols Tested:**
  1. `sgkf_v21_primary`: 5-fold SGKF generated directly on `V2.1` (`val_folds = [05,06,11], [01,04,12], [02,03], [08,10], [07,09]`).
  2. `matched_v1_split`: V2.1 evaluated strictly on exact `V1` participant folds (`evaluation.json` historical matched control).
  3. `sgkf_fold1_canonical`: Phase 4.2c evaluation on canonical `outputs/ml/fold1_cv_split_assignments.json` (same folds as matched V1 split).
  4. `lopo_supplementary`: 12-fold Leave-One-Participant-Out (`3` held-out videos/fold).

| Model & Hyperparameters | Protocol | Vid Acc | Vid Bal Acc | Vid Macro F1 | `HD` Recall (Vid) | `HD→ALERT` | `SD` Recall (Vid) | Win Acc / Macro F1 *(Supp.)* |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dummy_most_frequent` | `sgkf_v21_primary` | `0.3333` | `0.3333` | `0.2491` | `0.0000` | `9/12` | `0.2500` | `0.3319 / 0.2449` |
| `dummy_stratified` | `sgkf_v21_primary` | `0.1667` | `0.1667` | `0.1844` | `0.4167` | `5/12` | `0.0000` | `0.2849 / 0.2853` |
| `v21_lr` (`C=1.0`, Phase 4.1.5) | `sgkf_v21_primary` | `0.2778` | `0.2778` | `0.2703` | `0.3333` | `3/12` | `0.0833` | `0.3362 / 0.3299` |
| `v21_lr` (`C=1.0`, Phase 4.1.5) | `matched_v1_split` | `0.3889` | `0.3889` | `0.3704` | `0.5000` | — *(see note)* | — | `0.3647 / 0.3509` |
| **`v21_rf` (200t, Phase 4.1.5 ref)** | `sgkf_v21_primary` | **`0.4167`** | **`0.4167`** | **`0.4182`** | **`0.4167`** | **`2/12`** | **`0.3333`** | `0.3205 / 0.3210` |
| `v21_rf` (200t, Phase 4.1.5 ref) | `matched_v1_split` | `0.4167` | `0.4167` | `0.4181` | `0.3333` | — | — | `0.3604 / 0.3604` |
| `v21_rf_constrained` (`depth=4, leaf=10`) | `sgkf_v21_primary` | `0.4167` | `0.4167` | `0.4199` | `0.4167` | **`2/12`** | `0.4167` | `0.3561 / 0.3550` |
| `v21_rf_constrained` (`depth=4, leaf=10`) | `sgkf_fold1_canonical` | **`0.5000`** | **`0.5000`** | **`0.4943`** | `0.3333` | `3/12` | `0.5833` | `0.4088 / 0.4048` |
| `v21_rf_constrained` (`depth=4, leaf=10`) | `lopo_supplementary` | `0.4444` | `0.4444` | `0.4410` | `0.3333` | `3/12` | `0.4167` | `0.4017 / 0.3935` |
| `v21_et_constrained` (`depth=4, leaf=10`) | `sgkf_v21_primary` | `0.4444` | `0.4444` | **`0.4459`** | `0.4167` | **`2/12`** | **`0.5000`** | `0.4245 / 0.4233` |
| `v21_et_constrained` (`depth=4, leaf=10`) | `sgkf_fold1_canonical` | `0.3889` | `0.3889` | `0.3897` | `0.3333` | `3/12` | `0.5000` | `0.4174 / 0.4170` |
| `v21_et_constrained` (`depth=4, leaf=10`) | `lopo_supplementary` | `0.4444` | `0.4444` | **`0.4448`** | `0.4167` | `3/12` | `0.5000` | `0.4245 / 0.4228` |

*(Note: `matched_v1_split` confusion matrices were archived in `evaluation.json` summary metrics (`0.5000` / `0.3333` HD recall); `sgkf_fold1_canonical` uses exact identical participant groupings. Phase 3 `RuleClassifier` window-level uncalibrated diagnostic on `V2.1` yields `0.3604` Acc / `0.3628` BalAcc / `0.2865` Macro F1 when mapping `438` `POSSIBLE_SLEEP` rows to `HIGHLY_DROWSY`.)*

### 2.3 Exploratory `V2.2` Feature Experiments (`Config B` 9 feat & `Config C` 5 feat, `702` Windows)

- **Source Artifact:** `outputs/ml/phase4_2_v2_2/evaluation_results.json` (constrained `scikit-learn` pipelines identically configured to `V2.1` Phase 4.2c controls).

| Model | Config | `sgkf_v21_primary` Vid Acc / F1 (`HD→AL`, `SD` Rec) | `sgkf_fold1_canonical` Vid Acc / F1 (`HD→AL`) | `lopo_supplementary` Vid Acc / F1 (`HD→AL`) |
|---|---|---|---|---|
| `logistic_regression` (`C=0.5`) | **B (`9` feat)** | `0.3333 / 0.3109` (`6/12`, `0.083`) | `0.4444 / 0.4131` (`6/12`) | `0.4167 / 0.3802` (`4/12`) |
| `logistic_regression` (`C=0.5`) | **C (`5` feat)** | `0.4167 / 0.3761` (`5/12`, `0.083`) | `0.4444 / 0.4219` (`3/12`) | `0.3889 / 0.3626` (`4/12`) |
| `random_forest` (`depth=4, leaf=10`) | **B (`9` feat)** | `0.4722 / 0.4375` (`5/12`, `0.167`) | `0.4722 / 0.4096` (`5/12`) | `0.4167 / 0.3999` (`3/12`) |
| `random_forest` (`depth=4, leaf=10`) | **C (`5` feat)** | `0.4444 / 0.4185` (`4/12`, `0.167`) | `0.4722 / 0.4372` (`4/12`) | `0.4444 / 0.4264` (`2/12`) |
| `extra_trees` (`depth=4, leaf=10`) | **B (`9` feat)** | `0.4444 / 0.3893` (`6/12`, `0.083`) | `0.4167 / 0.3241` (`7/12`) | `0.4167 / 0.3714` (`4/12`) |
| `extra_trees` (`depth=4, leaf=10`) | **C (`5` feat)** | `0.4722 / 0.4055` (`5/12`, `0.083`) | `0.4167 / 0.3476` (`5/12`) | `0.4167 / 0.3704` (`4/12`) |

---

## 3. Candidate Evaluation & Selection Rationale

Evaluating all candidates jointly across feature hygiene, multi-split Video Macro F1, balanced accuracy, per-class recall, `HIGHLY_DROWSY → ALERT` false negatives, fold/participant variability, and complexity:

1. **Why V1 Models Are Disqualified as Research References:** Higher V1 LR headline numbers (`0.4735` F1) rely on FPS leakage (`valid_measurement_count`), pre-fix window carryover timers, and fixed `0.21` EAR saturation, failing deployment-compatibility checks (`97.9%` false `HIGHLY_DROWSY` on open eyes at low FPS).
2. **Why V2.2 Is Retained as Exploratory Rather Than Promoted Over V2.1:**
   - **Genuine Positive Finding:** Stripping raw collinear EAR features eliminates coefficient instability in regularized `LogisticRegression`, raising Linear Video Macro F1 from `0.2703 → 0.3761` (`sgkf_v21_primary`), `0.3465 → 0.4219` (`sgkf_fold1_canonical`), and `0.3084 → 0.3626` (`lopo_supplementary`).
   - **Why `V2.2` Still Loses as Overall Reference:** Without baseline EAR anchor information (`ear_p10`, `ear_p90`, `avg_ear`), non-linear `V2.2` trees predict `ALERT` over-optimistically (`ALERT` recall `0.667–0.917`), collapsing **`SLIGHTLY_DROWSY` recall to `0.000–0.167`** across protocols and raising primary SGKF `HIGHLY_DROWSY → ALERT` errors from `2/12` (`V2.1`) to `4–6/12`. Across both `sgkf_fold1_canonical` (`0.4943` vs `0.4372`) and `12`-fold LOPO (`0.4448` vs `0.4264`), `V2.1` trees retain higher Video Macro F1 and better class balance.
3. **Why `V2.1 Random Forest` (`V2.1` 13-feature Independent Reference) Is Retained as Offline Experimental Reference:**
   - Uses verified leak-free, calibration-independent Schema `V2.1` (`0` FPS leakage, `0` fabricated baselines, deterministic 15 FPS stride).
   - Preserved saved artifact (`models/ml/experiments/phase4_5_v2_1/random_forest/`) achieves `0.4167` Video Acc / `0.4182` Macro F1 with `2/12` `HD→ALERT` misses (`[[6,4,2],[5,4,3],[2,5,5]]`) and stable matched-split replication (`0.4181` Macro F1).
   - Depth-constrained Phase 4.2c `V2.1 RandomForest` (`0.4199` / `0.4943` / `0.4410` Macro F1 across the three protocols) and `V2.1 ExtraTrees` (`0.4459` / `0.3897` / `0.4448`) show consistent, lower-complexity behavior (`max_depth=4`, `min_samples_leaf=10`) with **zero subjects scoring `0/3` videos** in LOPO (`std = 0.164` on constrained RF).
4. **Why NO ML Model Is Approved for Production Alertness Decisions:**
   - Even the strongest uncalibrated Fold1 models operate near **`0.42–0.49` Video Macro F1** across only **`12` participants (`36` videos)**, with fold accuracy swinging from **`0.167` to `0.667`** (`±0.10–0.24` std) and LOPO per-participant accuracy spanning `0.33–1.00`.
   - This reflects an empirical physical limit on uncalibrated cross-subject EAR without personal calibration or larger multi-fold cohorts, NOT a tuning oversight. Promoting any ~42–49% Video Macro F1 classifier into safety-critical fatigue decisions would be scientifically indefensible.

---

## 4. Production Architecture Freeze

| System Component | Frozen Role | Key Enforcement Rules Verified in Code |
|---|---|---|
| **`RuleClassifier`** (`src/sleepwatch/classification/rule_classifier.py`) | **Primary Real-Time Classifier** | Sole authority for `alertness_state` (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`, `UNKNOWN`), timeline alert events, hysteresis, missing-face `UNKNOWN` refusal, and sustained-closure `POSSIBLE_SLEEP` safety warnings. Unchanged in behavior and thresholds. |
| **`MLPredictor`** (`src/sleepwatch/ml/predictor.py`, `dashboard/monitor_service.py`) | **Secondary Experimental Capability** | **`ml_enabled = False` by default** in `MonitoringService` (verified at startup). When explicitly enabled by an operator in Dashboard Settings, executes single-pass `predict_proba` at `~1 Hz` (`ml_inference_interval_ms = 1_000`), logs advisory `ml_prediction` alongside rule metrics with experimental non-clinical notice, and **never overrides `RuleClassifier` states (`UNKNOWN`, `POSSIBLE_SLEEP`, etc.)**. No claim of validated real-world driving performance. |
| **Offline ML Assets** | **Research Artifacts** | `models/ml/` (`V1`, Schema `1.0`) untouched for compatibility tests only; `models/ml/experiments/phase4_5_v2_1/` (`V2.1`, Schema `2.1`) frozen as **Offline Experimental Reference**; `outputs/ml/phase4_2_v2_2/` (`V2.2`) frozen as **Exploratory Feature Research**. Zero Stage A pilot data mixed into ML training/evaluation. |

---

## 5. Verification & Protected Integrity Summary

- **Metric Verification:** All V1, V2.1, and V2.2 numbers verified directly against `outputs/ml/fold1_cv_evaluation.json`, `outputs/ml/phase4_5_v2_1/evaluation.json`, and `outputs/ml/phase4_2_v2_2/evaluation_results.json`.
- **Leakage & Stage A Isolation:** `participant_leakage_verified_zero: true` across all SGKF/LOPO protocols; `participant_id` sets across V1/V2.1/V2.2 CSVs contain only `UTA-RLDD` subjects `01`–`12` (`0` overlap with `outputs/calibration_pilot/participants` `P001`–`P004`).
- **Protected Hashes & Test Suite:** All 26 protected datasets, saved V1/V2.1 models, evaluation JSONs, calibration baseline (`neutral_baseline.json`), and production source modules remain verified unmodified; full pytest suite passes cleanly (`130 passed, 0 failed, 0 skipped`).

---

## 6. Recommended Next Project Phase

Because ML research (`Phase 4.2a`–`4.2d`) and Stage A pilot closure (`Phase 4.1.10`) are now rigorously documented and frozen:

> **Proceed directly to Final Project Packaging, End-to-End System Verification & Academic Defense Preparation (Capstone Wrap-Up)** — validating the production `RuleClassifier` + Phase 5 local dashboard workflows, completing final thesis/project documentation integrating hardware/calibration findings (Stage A) with honest ML research findings (`V1` vs `V2.1` vs `V2.2`), without embarking on new exploratory ML searches or collecting unauthorized clinical datasets.
