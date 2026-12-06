# SLEEPWATCH AI — Phase 4.2b: ML Runtime & Tooling Hardening Report

**Date:** 2026-12-06  
**Scope:** Runtime compatibility, predictor efficiency, optional ML throttling, split/evaluation CLI hardening, and video-level tie policy review  
**Status:** COMPLETED — All 5 engineering tasks verified (`126 passed, 0 failed` in full pytest suite; all 13 protected asset SHA-256 hashes unchanged)

---

## 1. Executive Summary & Constraints Compliance

Following the Phase 4.2 read-only ML audit (`outputs/ml/phase4_2_ml_development/ml_audit_and_strategy.md`), Phase 4.2b resolved five verified infrastructure gaps prior to any future feature schema or modeling work:

1. **Legacy `ZeroBlinkDurationImputer` Pickle Compatibility** (`src/sleepwatch/ml/preprocessing.py`)
2. **Single-Pass Predictor Inference** (`src/sleepwatch/ml/predictor.py`)
3. **Configurable Runtime ML Inference Throttling (`~1 Hz`)** (`src/sleepwatch/config.py`, `src/sleepwatch/dashboard/monitor_service.py`)
4. **Evaluation & Comparison CLI Split Schema Compatibility** (`src/sleepwatch/ml/data_splitter.py`, `src/sleepwatch/ml/__init__.py`, `scripts/evaluate_ml.py`, `scripts/compare_classifiers.py`)
5. **Video-Level Aggregation & Majority-Vote Tie Handling Review** (`src/sleepwatch/ml/evaluate.py`, tie unit tests, and severity tie-break policy recommendation)

All non-negotiable constraints were preserved:
- No feature schemas (`V1`, `V2`, `V2.1`) or V2.2 developments were introduced or modified.
- No existing model weights, metadata, calibration baselines, datasets, or historical outputs were retrained, overwritten, or modified.
- `MonitoringService` keeps `ml_enabled = False` by default; `RuleClassifier` continues executing on every frame and retains strict safety ownership (`UNKNOWN`, `POSSIBLE_SLEEP`).
- Stage A pilot recordings were untouched and unused.

---

## 2. Implemented Changes by Task

### Task 1 — Legacy `ZeroBlinkDurationImputer` Pickle Compatibility

**File:** `src/sleepwatch/ml/preprocessing.py`

- **Root Cause Confirmed:** Saved V1 model bundles (`models/ml/logistic_regression/model.joblib` and `models/ml/random_forest/model.joblib`) serialized `ZeroBlinkDurationImputer` before `blink_rate_col` was added to `__init__`. Unpickled instances lacked `self.blink_rate_col`, causing `AttributeError: 'ZeroBlinkDurationImputer' object has no attribute 'blink_rate_col'` on `.get_params()` and `sklearn.base.clone()`.
- **Fix Implemented:** Added `__setstate__(self, state: dict[str, object]) -> None` on `ZeroBlinkDurationImputer` to backfill missing legacy attributes via `dict.setdefault`:
  - `feature_names` -> `CORE_TEMPORAL_FEATURE_NAMES`
  - `blink_count_col` -> `"blink_count"`
  - `blink_rate_col` -> `"blink_rate_per_min"`
  - `blink_duration_col` -> `"avg_blink_duration_ms"`
  - `zero_value` -> `0.0`
  - Added matching `getattr` fallbacks in `_resolve_indices()`.
- **Verification:** Unpickled both legacy V1 bundles (`models/ml/logistic_regression/model.joblib` and `models/ml/random_forest/model.joblib`) and V2.1 bundles; verified `.get_params()`, `sklearn.base.clone()`, `.transform()`, and `.predict()` without altering imputation behavior. Added unit/artifact regression test `test_zero_blink_duration_imputer_legacy_unpickle_and_clone` in `tests/test_phase4_ml.py`.

---

### Task 2 — Single-Pass Model Inference

**File:** `src/sleepwatch/ml/predictor.py`

- **Root Cause Confirmed:** `MLPredictor.predict_from_feature_dict()` previously executed both `estimator.predict(input_df)` and `estimator.predict_proba(input_df)`, running two redundant forward passes on every prediction.
- **Fix Implemented:** Refactored `predict_from_feature_dict()` so that when `estimator` exposes callable `predict_proba` and `classes_`:
  1. Only `estimator.predict_proba(input_df)` is called (single inference pass).
  2. Probabilities are checked for non-empty row output, matching length against `estimator.classes_`, and finite values (`nan` and `+/-inf` rejected safely into `MLPredictionResult(predicted_label="UNKNOWN", probabilities=None, max_probability=None, sufficient_data=False)`).
  3. `predicted_label` is resolved dynamically as `classes[argmax]` using `estimator.classes_` order (`max(range(len(float_probs)), key=float_probs.__getitem__)`), avoiding any fixed class-order assumptions (critical because trained bundles store alphabetical `['ALERT', 'HIGHLY_DROWSY', 'SLIGHTLY_DROWSY']`, not severity order).
  4. Estimators without `predict_proba` cleanly fall back to `estimator.predict(input_df)`.
- **Downstream Test Spy Fix:** Updated `_SpyEstimator.predict_proba()` in `tests/test_phase4_8_calibration_integrity.py` so its existing live-vs-offline signed feature parity test also captures `self.last_input = X.copy()` when `predict_proba` is called instead of `predict`.
- **Verification:** Added `test_ml_predictor_single_pass_predict_proba_and_reordered_classes` verifying single `predict_proba` execution, zero `predict` calls, reordered `classes_` handling, NaN probability guard, and predict-only fallback; verified live calls on both real V1 and V2.1 model bundles.

---

### Task 3 — Configurable Runtime ML Throttling (`~1 Hz`)

**Files:** `src/sleepwatch/config.py`, `src/sleepwatch/dashboard/monitor_service.py`

- **Configuration:** Added `ml_inference_interval_ms: int = 1_000` (with `< 0` validation rejecting negative/bool values, allowing `0` when explicit per-frame ML evaluation is desired) to `DashboardConfig`. Exposed `ml_inference_interval_ms` in `MonitoringService.__init__()`, `MonitoringService.update_settings()`, and `MonitoringService.get_settings_snapshot()`. Default `ml_enabled = False` remains unchanged.
- **Runtime Behavior in `MonitoringService._run_loop()`:**
  - `frame_history` window appending and pruning continue on **every frame** so sliding-window features stay current.
  - `RuleClassifier` (`pipeline.process(features)`) continues on **every frame** independently of ML throttling; `UNKNOWN` and `POSSIBLE_SLEEP` rule classifications are never overridden by ML predictions.
  - `ml_predictor.predict_from_window(...)` runs only when `last_ml_infer_ts is None`, `interval_ms <= 0`, timestamp resets (`ts_ms < last_ml_infer_ts`), or `(ts_ms - last_ml_infer_ts) >= interval_ms`.
  - Between updates, the latest `MLPredictionResult` is preserved across frames and session timeline/state updates. Unexpected exceptions from `predict_from_window` degrade safely to `sufficient_data=False, predicted_label="UNKNOWN"` without interrupting rule-based monitoring.
  - Throttling state (`_last_ml_inference_ts`, `_last_ml_prediction`) resets cleanly in `start()`, `stop()`, `_run_loop()` exit cleanup, `refresh_ml_availability()`, and ML settings changes in `update_settings()`.
- **Verification:** Added `test_monitoring_service_ml_inference_throttling_and_rule_safety` in `tests/test_phase5_dashboard.py` using deterministic `VideoFrame.timestamp_ms` steps (zero timing sleeps), verifying exact call cadence `[0, 1000, 2000]`, state preservation between intervals, `UNKNOWN` / `POSSIBLE_SLEEP` rule preservation under `ALERT` ML outputs, `update_settings(ml_inference_interval_ms=500)`, and start/stop resets.

---

### Task 4 — Evaluation & Comparison CLI Split Schema Compatibility

**Files:** `src/sleepwatch/ml/data_splitter.py`, `src/sleepwatch/ml/__init__.py`, `scripts/evaluate_ml.py`, `scripts/compare_classifiers.py`

- **Root Cause Confirmed:** Both CLIs read `split_payload.get("test_groups", [])` and defaulted `--split-json` to a non-existent `baseline_evaluation_split_assignments.json`, causing failures on the actual grouped CV split artifact (`outputs/ml/fold1_cv_split_assignments.json`), which uses `"folds"` and `"val_participants"`.
- **Fix Implemented:**
  - Added `ResolvedSplitGroups`, `resolve_split_evaluation_groups()`, and `load_split_assignments()` to `src/sleepwatch/ml/data_splitter.py` (exported in `sleepwatch.ml`).
  - Supports both schemas strictly:
    - **Held-out split (`"test_groups"`):** Validates non-empty string list and zero overlap with `"train_groups"` when present; rejects `--fold`.
    - **Grouped CV split (`"folds"`):** Validates `"n_splits"` consistency, unique integer `fold_index`, non-empty `val_participants`, and zero train/val leakage inside every fold. When `--fold N` is passed, selects fold `N`'s `val_participants`; when `--fold` is omitted, selects the validated union of `val_participants` across all folds.
  - **Strict Invalid-Input Handling:** Missing files, corrupt JSON, ambiguous `{folds, test_groups}`, empty/overlapping participant groups, or invalid fold indices raise `DataSplitError` cleanly (`exit code 1`) and never fabricate a fallback split.
  - Updated default `--split-json` in both CLIs to `outputs/ml/fold1_cv_split_assignments.json`, added `--fold`, and added an explicit `[INFO]` disclosure notice when evaluating against CV fold assignments so single full-fit bundles are not confused with out-of-sample OOF CV scores.
- **Verification:** Verified CLI `--help` outputs and added `test_split_loader_supports_held_out_and_cv_folds_and_rejects_invalid_schemas` plus `test_evaluate_and_compare_clis_with_cv_and_heldout_splits` testing both held-out and CV split formats and error paths against isolated `tmp_path` outputs.

---

### Task 5 — Video-Level Aggregation & Tie Handling Review

**Files Reviewed:** `src/sleepwatch/ml/evaluate.py`, `outputs/ml/audit/video_recalculation_audit.json`, `tests/test_phase4_ml.py`

- **Verified Current Behavior:**
  - `evaluate_oof_video_aggregation()` already uses mean predicted class probabilities (`prob_cols_by_class`) to produce `primary_ev` (`mean_prob`), with majority vote (`majority_ev`) tracked separately as a secondary metric.
  - Mean probability aggregation produced **0 ties** across all 36 Fold1 UTA-RLDD sessions (`Logistic Regression` video `macro_f1 = 0.4735`, `Random Forest` video `macro_f1 = 0.3956` per `outputs/ml/audit/video_recalculation_audit.json`).
  - In secondary `majority_ev` (lines 213–215 of `src/sleepwatch/ml/evaluate.py`), equal top vote counts resolve deterministically to the earliest label in `target_names` ascending order (`ALERT` < `SLIGHTLY_DROWSY` < `HIGHLY_DROWSY`).
- **Confirmed Historical Fold1 Majority-Vote Ties (`outputs/ml/audit/video_recalculation_audit.json`):**
  1. `logistic_regression` session `08_5`: tied `ALERT: 10`, `HIGHLY_DROWSY: 10` -> chosen `ALERT` (ground truth: `SLIGHTLY_DROWSY`).
  2. `random_forest` session `03_0`: tied `SLIGHTLY_DROWSY: 9`, `HIGHLY_DROWSY: 9`, `ALERT: 5` -> chosen `SLIGHTLY_DROWSY` (ground truth: `ALERT`).
- **Action Taken:** Preserved existing tie-break behavior in `src/sleepwatch/ml/evaluate.py` so historical Fold1 benchmarks remain strictly reproducible and added `test_video_aggregation_majority_vote_tie_handling` to document and test the exact contract.
- **Recommended Conservative Tie-Break Policy (Future Post-Baseline Revisions):**
  1. Retain **mean probability (`mean_prob`)** as the primary video-level aggregation method, breaking exact floating-point probability ties toward higher severity (`HIGHLY_DROWSY` > `SLIGHTLY_DROWSY` > `ALERT`).
  2. For discrete **majority-vote** aggregation in new experimental branches (e.g., future V2.2 workflows), adopt **conservative severity escalation** (`HIGHLY_DROWSY` > `SLIGHTLY_DROWSY` > `ALERT`), optionally parameterized via `tie_policy: Literal["target_order", "conservative_severity"] = "target_order"` so historical baselines remain comparable without silently shifting metrics.
  3. In any safety-critical reporting table comparing majority-vote outputs before and after a tie-policy change, explicitly log the tie count and shifted predictions alongside unaffected `mean_prob` scores.

---

## 3. Automated Verification & Integrity Checks

### Test Suite Results

- **Targeted Phase 4 + Phase 5 check (post-edit):** `tests/test_phase5_dashboard.py` — `12 passed` (`8.77s`).
- **Full Test Suite (`.\.venv\Scripts\python.exe -m pytest -v`, post-final edit):** **`126 passed, 0 failed, 0 skipped`** in `63.46s` (baseline before Phase 4.2b was 120 tests; 6 new regression tests added across `tests/test_phase4_ml.py` and `tests/test_phase5_dashboard.py`).

### Real Saved Artifact & Inference Verification

- Verified loading, `clone()`, and `predict_from_feature_dict()` single-pass execution against saved models:
  - V1 `models/ml/logistic_regression` (`SLIGHTLY_DROWSY`, `p_max = 1.0`)
  - V1 `models/ml/random_forest` (`SLIGHTLY_DROWSY`, `p_max = 0.585`)
  - V2.1 `models/ml/experiments/phase4_5_v2_1/logistic_regression` (`SLIGHTLY_DROWSY`, `p_max = 0.9907`)
  - V2.1 `models/ml/experiments/phase4_5_v2_1/random_forest` (`SLIGHTLY_DROWSY`, `p_max = 0.515`)

### Protected Artifact SHA-256 Verification (All Unchanged)

| Asset | Verified SHA-256 (Pre-Edit & Post-Edit Match) |
|---|---|
| `models/ml/logistic_regression/model.joblib` | `7E3DFC57209FFC41F5F864F0E24AB5915F4C768CBE261854223FE693F6DCE18E` |
| `models/ml/logistic_regression/metadata.json` | `433C021027834BAABF20CFE3E3FE581795200491A5CFDF657DEB7ED6256ADB40` |
| `models/ml/random_forest/model.joblib` | `2C1B42F3241A3A2E6A1FD51E3770CC6AE31DD36C33AEC820CAB74A8679CE7F31` |
| `models/ml/random_forest/metadata.json` | `5FD409159C313416880361991118A71DFE780BC5818641BCF3BD3FFEFAB85AFB` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/model.joblib` | `99516B7F1FA1C153243F0CB0EDD22BAF8511D253D9E5A57508F66642B7309229` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/metadata.json` | `A7AAD90B2661EE23E437094C27C63EF65D089A32627C0B91A2C98B02779D6C35` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/model.joblib` | `423E3A99F8135805AABA2CB6F713E2AB90727480ACB3C4501414A57504F27094` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/metadata.json` | `CF3C87E1A2A40B2A698D045F72589FB894A26CD315C814B980AD235236CBCEBB` |
| `data/processed/uta_rldd_features.csv` | `F0E8AACBBC6291CC346D15E86E2F66A6685473B005367A773297330933CE9560` |
| `data/processed/uta_rldd_features_v2_1.csv` | `6C3B847F8CCB07864D7B4FCB64D331A94A5EB7BB7B645CCBCD0EB53AD7AD1D69` |
| `outputs/calibration/neutral_baseline.json` | `32941AC7CC75A9BEA4C1D4E6BF25B66A7239E74641E75CDDF1A0CB6E17ACEFBF` |
| `outputs/ml/fold1_cv_evaluation.json` | `0ECB954C26773D2EF10FF4DE14D9D1F8B536DA9785A288ADE5D64F429F0E7741` |
| `outputs/ml/phase4_5_v2_1/evaluation.json` | `77A123DBE33AD3C7EAB7ECEDC75FF8E1E37D519B8AF58B3D412A5EDF94404794` |

### Modified & Created Files Summary

- **Modified Source & CLI Files (8):**
  - `src/sleepwatch/ml/preprocessing.py`
  - `src/sleepwatch/ml/predictor.py`
  - `src/sleepwatch/config.py`
  - `src/sleepwatch/dashboard/monitor_service.py`
  - `src/sleepwatch/ml/data_splitter.py`
  - `src/sleepwatch/ml/__init__.py`
  - `scripts/evaluate_ml.py`
  - `scripts/compare_classifiers.py`
- **Modified Test Files (3):**
  - `tests/test_phase4_ml.py`
  - `tests/test_phase5_dashboard.py`
  - `tests/test_phase4_8_calibration_integrity.py`
- **New Documentation Report (1):**
  - `outputs/ml/phase4_2_ml_development/phase4_2b_runtime_hardening_report.md`
