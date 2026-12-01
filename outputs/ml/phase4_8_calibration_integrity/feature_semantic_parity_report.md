# SLEEPWATCH AI — Phase 4.1.8: Feature Semantic Parity Report (`relative_yaw_deg` & `relative_roll_deg`)

## 1. Investigation Outcome (`Phase E`)

| Claim Investigated | Verdict | Exact Finding |
|---|---|---|
| **Offline ML feature extraction vs Live `MLPredictor` inference uses conflicting signed vs `abs()` semantics for `relative_yaw_deg` and `relative_roll_deg`** | **Not a defect (`Parity Verified`)** | Exhaustive code & test tracing confirmed BOTH offline extraction (`extract_windows_from_frame_stream` -> `feature_builder.py:1437`) AND live ML inference (`MonitoringService` -> `MLPredictor.predict_from_window` -> `feature_builder.py` / `predictor.py:257`) call the **exact same function `build_feature_vector()`**, computing identical **signed** means (`mean(yaw - baseline.yaw)` and `mean(roll - baseline.roll)`). |
| **`WindowSummary` vs ML feature vector mathematical divergence** | **Confirmed intentional distinct naming; symmetric cancellation behavior preserved & documented (Deferred for future schema design)** | `WindowAnalyzer.analyze()` (`window_analyzer.py:123–127`) computes explicitly named **`mean_abs_yaw_deviation_deg`** and **`mean_abs_roll_deviation_deg`** using `abs()`. Neither `RuleClassifier`, `SessionRecorder`, nor `build_feature_vector()` consumes those two `WindowSummary` attributes — `build_feature_vector()` sums signed frame offsets (`f.yaw - baseline.yaw`, `f.roll - baseline.roll`) directly from `frame_history` (`lines 1060–1065`), matching `FEATURE_SPECS_V2`, `FEATURE_SPECS_V2_1`, and `tests/test_phase4_3_feature_engineering.py:380–381`. |

---

## 2. Schema, Dataset & Model Impact Assessment

1. **Historical Compatibility Preserved (`V1`, `V2.0`, `V2.1`)**:
   - Schema `V1` (`UNBASELINE_EXCLUDED_FEATURES`) and Schema `V2.1` (`BASELINE_DEPENDENT_FEATURES_V2_1`) both exclude `relative_yaw_deg` and `relative_roll_deg` when uncalibrated (all 704 V1 rows and all 702 V2.1 rows are `NaN`).
   - Mutating `relative_yaw_deg` / `relative_roll_deg` from signed to `abs()` inside existing Schemas `1.0`, `2.0`, or `2.1` would break existing documented specs (`FEATURE_SPECS_V2`, `FEATURE_SPECS_V2_1`), existing tests (`tests/test_phase4_3_feature_engineering.py:380–381`), and historical calibrated test contracts without solving an actual offline/live discrepancy.
2. **Contract Clarifications Applied (Zero Math Changes)**:
   - Updated docstring on `WindowSummary` (`src/sleepwatch/temporal/window_analyzer.py`) distinguishing unsigned `mean_abs_yaw_deviation_deg` / `mean_abs_roll_deviation_deg` from signed ML `relative_yaw_deg` / `relative_roll_deg`.
   - Clarified descriptions inside `FEATURE_SPECS_V2` and `FEATURE_SPECS_V2_1` (`src/sleepwatch/ml/feature_builder.py`) noting signed mean (`angle - baseline.angle`), symmetric cancellation toward `0.0`, and identical live/offline behavior.
3. **Symmetric Cancellation Behavior (Future Modeling Consideration)**:
   - Under signed mean aggregation, equal `±15°` head turns/tilts around baseline cancel to `0.0°` in `relative_yaw_deg` / `relative_roll_deg` while `WindowSummary.mean_abs_yaw_deviation_deg` / `mean_abs_roll_deviation_deg` measure `15.0°`. If magnitude deviation is needed for future calibrated ML datasets, introduce explicit `abs_yaw_deviation_deg` / `yaw_std` features in a new future schema version (`V2.2+`) rather than silently mutating `V1/V2/V2.1`.
4. **Regression Tests Added**:
   - `tests/test_phase4_8_calibration_integrity.py::test_yaw_roll_signed_parity_and_symmetric_oscillation_contract` verifies positive/negative deviations (`-6.0°`, `+4.0°`), symmetric `±15°` cancellation (`0.0°` signed vs `15.0°` `WindowSummary` abs), bit-for-bit offline-vs-live parity across `V1/V2.0/V2.1`, and `MLPredictor.predict_from_window` feature vectors directly.
