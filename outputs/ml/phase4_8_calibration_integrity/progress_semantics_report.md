# SLEEPWATCH AI — Phase 4.1.8: Calibration Progress Semantics Report

## 1. Defect Verification (`Phase C`)

| Issue | Verdict | Technical Finding in Codebase |
|---|---|---|
| **`progress_ratio()` ignores `current_timestamp_ms` and reports 100% purely from `min_samples`** | **Confirmed and fixed** | Prior `NeutralCalibrator.progress_ratio(current_timestamp_ms)` deleted `current_timestamp_ms` and returned `self.sample_progress_ratio()` (`min(1.0, accepted_count / min_samples)`). At 30 FPS (`target_duration_sec=10.0, min_samples=20`), `progress_ratio()` returned `1.0` (`100%`) in `0.76s` while `is_duration_complete()` was `False` and `evaluate()` returned `INSUFFICIENT_DATA`. |

All existing repository callers were checked (`scripts/test_phase2_features.py:129` uses explicit `sample_progress_ratio()` paired cleanly with `remaining_seconds()`, while `tests/test_phase2_features.py:260,385` call `progress_ratio()` after both target duration and min samples complete).

---

## 2. Implemented Multi-Dimensional Progress Representation

Added immutable `CalibrationProgress` dataclass and `NeutralCalibrator.progress_status(current_timestamp_ms=None)` + `NeutralCalibrator.time_progress_ratio(current_timestamp_ms=None)` inside `src/sleepwatch/calibration.py`, and updated `progress_ratio()`:

1. **`time_progress_ratio(current_timestamp_ms)`**:
   - Returns `0.0` when `CalibrationState.NOT_STARTED`; otherwise `clamp(elapsed_seconds(current_timestamp_ms) / target_duration_sec, 0.0, 1.0)`.
   - `elapsed_seconds()` safely ignores malformed non-finite/bool `current_timestamp_ms` inputs and advances monotonically (`max(current_timestamp_ms, _latest_timestamp_ms)`) if polling continues during temporary pauses.
2. **`sample_progress_ratio()`** (kept backward-compatible):
   - Returns `0.0` when `NOT_STARTED`; otherwise `min(1.0, accepted_count / min_samples)`.
3. **`progress_ratio(current_timestamp_ms)`**:
   - Now returns `min(time_progress_ratio(current_timestamp_ms), sample_progress_ratio())` (`0.0` when `NOT_STARTED`). Neither short high-FPS bursts nor idle waits without accepted samples prematurely show `1.0`.
4. **`CalibrationProgress` fields returned by `progress_status()`**:
   - Separates `state`, `elapsed_seconds`, `time_progress_ratio`, `sample_progress_ratio`, `overall_progress_ratio`, `accepted_count`, `rejected_count`, `total_evaluated_count`, `acceptance_ratio`, `meets_min_samples`, `meets_min_duration`, `meets_target_duration`, **`can_evaluate`** (`state != NOT_STARTED and meets_min_samples and meets_min_duration`), and **`quality_passed`** (`None` until `evaluate()` completes -> `True` if `ACCEPTED` else `False`), plus diagnostic `reason`.
   - **Invariant preserved**: `overall_progress_ratio == 1.0` and `can_evaluate == True` NEVER imply calibration `ACCEPTED`; post-collection quality gates (`min_acceptance_ratio`, std, IQR) still govern `ACCEPTED` vs `REJECTED`.

---

## 3. Edge-Case Verification Matrix (Tested in `tests/test_phase4_8_calibration_integrity.py`)

| Scenario | Verified Behavior |
|---|---|
| `NOT_STARTED` | All ratios `0.0`, `can_evaluate=False`, `quality_passed=None`. |
| Irregular / high-FPS burst (`20` samples in `0.76s` of `10s`) | `sample_progress_ratio=1.0`, `time_progress_ratio=0.076`, `progress_ratio=0.076`, `can_evaluate=False`. |
| Temporary pause (`last_ts=760`, polled at `current_timestamp_ms=5000`) | `time_progress_ratio=0.5`, `overall_progress_ratio=0.5` without inflating sample counts. |
| Duplicate or backwards/negative timestamps (`ts == prev_ts`, `ts < prev_ts`, `ts < 0`) | Rejected cleanly with explicit `"Duplicate or non-increasing timestamp"` / `"Invalid or non-monotonic timestamp"`; never inflates `accepted_count` or rewinds `elapsed_seconds`. |
| Mostly rejected frames over full duration | `time_progress_ratio=1.0`, `sample_progress_ratio < 1.0`, `can_evaluate=False`. |
| Target duration + min samples met, quality fails (`pose std` violation) | `overall_progress_ratio=1.0`, `can_evaluate=True`, `quality_passed=None` prior to `evaluate()`; `state=REJECTED`, `quality_passed=False` after `evaluate()`. |
