# SLEEPWATCH AI — Phase 4.1.8: Calibration Integrity & Rejection Diagnostics Report

## 1. Issue Verification Summary (Phases B, D & F)

| Issue Audited | Verdict | Evidence / Verification Notes |
|---|---|---|
| **B. Rejected-frame `_prev_complete_features` contamination** | **Confirmed and fixed** | Prior code in `src/sleepwatch/calibration.py` updated `self._prev_complete_features = features` for every complete frame *regardless* of `validate_sample()` acceptance. A rejected `+11°` pose spike allowed a subsequent `+17°` frame (`|+17 - 11| = 6° <= 8°`) to bypass delta limits, and a rejected `0.12` closed eye allowed a `0.19` partial-reopening frame (`|0.19 - 0.12| = 0.07 <= 0.08`) to be accepted. |
| **D. Omission of `max_pose_iqr` & structured gate IDs in rejection diagnostics** | **Confirmed and fixed** | Prior `evaluate()` in `src/sleepwatch/calibration.py` checked `max_pose_iqr > q.max_pose_iqr_deg` (`10.0°`) but formatted only `pose std=(...) deg` in `reason`, making `max_pose_iqr` failures indistinguishable from std failures. Other dispersion checks (`max_ear_iqr`, `max_mar_iqr`), coverage checks, and sample/duration failures lacked structured check tags. |
| **F. Fixed calibration thresholds (`min_ear`, `max_ear_std`, etc.)** | **Confirmed participant-bias risk — Deferred (`HOLD`)** | Fixed raw bounds (`CalibrationQualityConfig`: `min_ear=0.18`, `max_ear_std=0.06`, `max_ear_iqr=0.08`, `ear_outlier_min_band=0.05`, `DEFAULT_CALIBRATION_DURATION_SEC=6.0`) remain completely unchanged per Phase F until authentic calibrated pilot recordings enable empirical validation. |

---

## 2. Changes Made in `src/sleepwatch/calibration.py`

1. **Separated Accepted Reference Anchor vs Continuous Pose Velocity Guard (`Phase B`)**:
   - Replaced ambiguous `_prev_complete_features` with two explicit internal anchors:
     - `self._prev_accepted_features`: updated **strictly when `result.accepted` is `True`**. `validate_sample()` validates EAR, MAR, and pose deltas against this anchor within `max_delta_gap_ms` (`500 ms`), ensuring rejected observations (`Eyes closed`, `Unstable eyes`, `Mouth open`, `Head moving`) can never shift or poison the baseline anchor.
     - `self._prev_pose_features`: updated cleanly when complete finite face+pose measurements arrive (`features.is_complete` and finite `pitch/yaw/roll`) and checked for continuous inter-frame pose oscillations (`max_pose_delta_deg`) so high-frequency head shaking (`e.g., -15° <-> +5°` every `200 ms`) cannot slip alternating frames through calibration.
   - Effect verified by regression tests: closed-eye blinks cleanly block mid-blink partial reopenings (`0.19` against anchor `0.36`) and accept `0.36` immediately on full recovery; rejected `+11°` pose spikes block drifted `+17°` frames; consecutive `no-face`/`NaN`/`open-mouth` frames recover cleanly without corrupting baseline medians.
2. **Structured Timestamp Integrity in `add_sample()` (`Phases B & C`)**:
   - Guarded `add_sample()` directly against booleans/non-integers/negative timestamps (`"Invalid or non-monotonic timestamp"`), backwards timestamps (`< start` or `< _last_sample_timestamp_ms`), and duplicate timestamps (`== _last_sample_timestamp_ms`, `"Duplicate or non-increasing timestamp"`) prior to updating `_latest_timestamp_ms` or `_last_sample_timestamp_ms`.
3. **Complete Rejection Diagnostics in `evaluate()` (`Phase D`)**:
   - Stability failures (`Branch 4`) now report both `pose std=(p, y, r) deg` AND `pose iqr=(p, y, r) deg` inside `CalibrationResult.reason`, alongside `max_pose_iqr_deg` and `"failed_checks"` (exact list from `max_ear_std`, `max_ear_iqr`, `max_mar_std`, `max_mar_iqr`, `max_pose_std_deg`, `max_pose_iqr_deg`) in `quality_metrics`.
   - Sample count, minimum duration, and acceptance ratio failures (`Branches 1–3`) now populate `"failed_checks"` (`min_samples`, `min_duration`, `min_acceptance_ratio`, `face_coverage`), `"elapsed_seconds"`, `"top_rejection_cause"`, and `face_coverage=...` text cleanly.
