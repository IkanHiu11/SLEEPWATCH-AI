# SLEEPWATCH AI — Phase 4.1.8 Summary: Calibration Integrity & Runtime Consistency

## 1. Issue Disposition Table

| Phase 4.1.7 Issue | Final Status | Concise Summary |
|---|---|---|
| **1. Rejected frames modifying `_prev_complete_features` (Phase B)** | **Confirmed and fixed** | Split into `_prev_accepted_features` (updated strictly on accepted samples, blocking drift smuggling & mid-blink reopening acceptance while preserving clean blink recovery) and `_prev_pose_features` (continuous head-shake oscillation guard). Added explicit rejected-frame/recovery tests. |
| **2. `progress_ratio()` ignoring `current_timestamp_ms` / sample-only misleading 100% (Phase C)** | **Confirmed and fixed** | Added `CalibrationProgress`, `progress_status()`, `time_progress_ratio()`; updated `progress_ratio()` to `min(time_progress_ratio, sample_progress_ratio)`; added strict duplicate/negative/out-of-order timestamp rejection in `add_sample()`; ensured progress never implies `ACCEPTED`. |
| **3. Rejection diagnostics omitting `max_pose_iqr` (Phase D)** | **Confirmed and fixed** | Added explicit `pose iqr=(...) deg` formatting in `evaluate()` rejection reasons and structured `failed_checks` / `max_pose_iqr_deg` in `CalibrationResult.quality_metrics` across all rejection gates. |
| **4. Offline vs Live `relative_yaw_deg` / `relative_roll_deg` signed vs `abs` discrepancy (Phase E)** | **Not a defect (`Parity Holds`; symmetric cancellation documented/deferred)** | Verified both offline extraction and live `MLPredictor` call `build_feature_vector()` identically (both signed). `WindowSummary.mean_abs_yaw_deviation_deg` / `mean_abs_roll_deviation_deg` use distinct `abs()` metrics and are unused by rules/ML. Clarified docs & added parity/cancellation tests without mutating `V1/V2/V2.1`. |
| **5. Fixed calibration thresholds (`min_ear=0.18`, `max_ear_std=0.06`, etc.) biasing participant geometry (Phase F)** | **Confirmed but deferred (`HOLD`)** | Documented previously in Phase 4.1.6/4.1.7; thresholds intentionally preserved unchanged pending authentic calibrated pilot recordings. |

---

## 2. Files Modified & Created

- **Modified**:
  - `src/sleepwatch/calibration.py` — `CalibrationProgress`, `_prev_accepted_features` / `_prev_pose_features`, timestamp validation in `add_sample()`, multi-dimensional `progress_status()` / `time_progress_ratio()` / `progress_ratio()`, structured `failed_checks` + `pose iqr` diagnostics in `evaluate()`.
  - `src/sleepwatch/temporal/window_analyzer.py` — Explicit docstring clarifying signed `mean_pitch_deviation_deg` vs unsigned `mean_abs_yaw_deviation_deg` / `mean_abs_roll_deviation_deg`.
  - `src/sleepwatch/ml/feature_builder.py` — Explicit `FEATURE_SPECS_V2` & `FEATURE_SPECS_V2_1` clarifications for signed `relative_yaw_deg` / `relative_roll_deg` and offline/live parity.
- **Created**:
  - `tests/test_phase4_8_calibration_integrity.py` — 8 new focused regression tests (Phases B–F).
  - `outputs/ml/phase4_8_calibration_integrity/{calibration_integrity_report,progress_semantics_report,feature_semantic_parity_report,regression_test_report,phase4_8_summary}.md`.

---

## 3. Remaining Risks & Next Recommended Milestone

- **Remaining risks**: Fixed raw EAR gates (`min_ear=0.18`, `max_ear_std=0.06`) remain held in production config until empirical calibration data exists; `MonitoringService` remains read-only on `outputs/calibration/neutral_baseline.json` (no live UI calibration flow yet); experimental V2.1 ML models remain unapproved for deployment.
- **Next recommended milestone**: User review of Phase 4.1.7 + Phase 4.1.8, followed by collecting the Phase 4.1.7 calibration-only pilot dataset (`N >= 25–30` independent subjects, `30s` calm neutral captures across multiple camera angles and repeat sessions) to empirically validate duration and scale-invariant calibration thresholds before modifying calibration policy (`config.py` / live UI).
