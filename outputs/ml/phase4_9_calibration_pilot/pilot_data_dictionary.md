# SLEEPWATCH AI — Phase 4.1.9: Pilot Data Dictionary

All exploratory metrics stored by Phase 4.1.9 are **descriptive only** (`threshold_optimization_performed = false`, `clinically_validated = false`).

---

## 1. Per-Frame Observation CSV Schema (`measurements.csv`)

Exact column order defined in `scripts.calibration_pilot.models.MEASUREMENT_CSV_COLUMNS`:

| Column | Type | Nullable | Description |
|---|---|---|---|
| `observation_index` | `int` | No | Zero-based sequential observation counter within this capture attempt. |
| `raw_timestamp_ms` | `any` | Preserved | Raw hardware/stream timestamp before monotonic gating (never silently rewritten or dropped). |
| `analysis_timestamp_ms` | `int` | Yes (`""`) | Validated monotonic integer timestamp (`ms`), or blank if timestamp status is anomalous. |
| `elapsed_ms` | `int` | Yes (`""`) | Elapsed milliseconds since first valid monotonic timestamp (`analysis_timestamp_ms - t0`). |
| `timestamp_status` | `str` | No | One of `valid`, `duplicate`, `non_monotonic`, `invalid`. |
| `timestamp_disposition` | `str` | No | Audit tag (`accepted_monotonic`, `duplicate_timestamp_excluded_from_temporal_analysis`, `non_monotonic_timestamp_excluded_from_temporal_analysis`, `rejected_invalid_timestamp_excluded_from_temporal_analysis`). |
| `frame_gap_ms` | `int` | Yes (`""`) | Delta between current and prior valid monotonic timestamps (negative/0 annotated cleanly on anomalies). |
| `face_detected` | `bool` | No | `True` when MediaPipe detected `>= 1` face. |
| `num_faces` | `int` | No | Count of detected faces (`> 1` triggers `multi_face_warning` tracking flag). |
| `ear` | `float` | Yes (`""`) | Geometric average Eye Aspect Ratio `(left_ear + right_ear) / 2` (blank on missing/invalid landmarks). |
| `left_ear` | `float` | Yes (`""`) | Left eye geometric EAR. |
| `right_ear` | `float` | Yes (`""`) | Right eye geometric EAR. |
| `mar` | `float` | Yes (`""`) | Inner-lip Mouth Aspect Ratio (`>= 0.0`). |
| `pitch` | `float` | Yes (`""`) | `solvePnP` head pitch angle in degrees (`negative = downward`). |
| `yaw` | `float` | Yes (`""`) | `solvePnP` head yaw angle in degrees. |
| `roll` | `float` | Yes (`""`) | `solvePnP` head roll angle in degrees. |
| `eye_valid` | `bool` | No | `True` when `left_ear`, `right_ear`, and `ear` are all finite `> 0`. |
| `mouth_valid` | `bool` | No | `True` when `mar` is finite `>= 0`. |
| `pose_valid` | `bool` | No | `True` when `pitch`, `yaw`, and `roll` are all finite. |
| `measurement_valid` | `bool` | No | `True` only when `timestamp_status == "valid"`, `face_detected == True`, and eye/mouth/pose are all valid. |
| `tracking_quality` | `str` | No | Per-frame label: `good`, `multi_face_warning`, `partial_landmarks`, `no_face`, or `timestamp_{status}`. |
| `candidate_accepted` | `bool` | No | Result of read-only shadow production `NeutralCalibrator.add_sample()`. |
| `candidate_rejected` | `bool` | No | Inverse of `candidate_accepted`. |
| `candidate_rejection_reason` | `str` | Empty/Text | Exact reason emitted by shadow `NeutralCalibrator` or timestamp anomaly tag (diagnostic reference only). |

---

## 2. Recording Metadata Schema (`metadata.json`)

Includes:
- **Identifiers**: `pilot_schema_version` (`calibration_pilot_v1.0`), `recording_uuid`, `unique_recording_key` (`P001__S001__R001`), `participant_id`, `session_id`, `recording_id`.
- **Stage & Context**: `pilot_stage` (`stage_a_technical` / `stage_b_main`), `capture_condition`, `camera_setup_id`, `camera_position_tag`, `lighting_condition`, `glasses_worn`, `setup_notes` (non-PII screened).
- **Hardware & Timing**: `camera_index`, `frame_width`, `frame_height`, `reported_camera_fps`, `target_duration_sec`, `observed_duration_sec`, `sampling_cadence_target_fps`, `effective_fps`, `timestamp_source`.
- **Software Versions**: `application_version` (`sleepwatch.__version__`), `feature_schema_version` (`"2.1"`), `calibration_schema_version` (`"1.0"`).
- **Outcome & Counts**: `capture_started_utc`, `capture_ended_utc`, `capture_status` (`completed`, `completed_with_warnings`, `stopped_early`, `failed`, `aborted`), `capture_failure_reason`, `total_observations`, `valid_timestamp_count`, `timestamp_anomaly_counts`, `valid_measurement_count`, `face_detected_count`.
- **Diagnostics & Privacy**: `candidate_calibration_reference` (unchanged Phase 4.1.8 comparison), `privacy`, `non_medical_disclaimer`.

---

## 3. Exploratory Quality & Corpus Artifacts (`quality_report.json`, `pilot_manifest.csv`, `pilot_summary.json`)

- **`quality_report.json` / `quality_report.md`**: Coverage metrics, timestamp anomaly audit, frame-gap percentiles & continuous face-loss duration, descriptive distributions (`count, mean, std, min, p05, p10, p25, median, p75, p90, p95, max, iqr, mad, scaled_mad, relative_iqr, relative_scaled_mad, cv`) for EAR, left/right EAR, bilateral asymmetry, MAR, pitch/yaw/roll, inter-frame deltas, `3.0x`/`3.5x` MAD exploratory outlier counts, and `5s` `temporal_segments` timeline slices.
- **`pilot_manifest.csv`**: One row per recording directory with `repeat_index_for_participant` and `is_repeat_recording`.
- **`pilot_summary.json` / `pilot_summary.md`**: Stage A/B counts strictly separating `independent_participant_count` (`N`) from `total_recordings` (`repeat_recordings_count`), with `participant_aggregated_exploratory_distributions` collapsing repeat recordings per participant first.
