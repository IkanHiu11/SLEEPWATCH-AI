# Phase 4.1.10 — Stage A Data Quality Report

> **Status: `STAGE A CLOSED — LIMITED TECHNICAL PILOT`** (`2026-12-06`)  
> **Stage B Authorization:** **`HOLD / NOT AUTHORIZED`** (`PENDING_STAGE_A_REVIEW` / deferred)  
> **Participant Accounting:** **`4` recorded participant IDs (`P001`, `P002`, `P003`, `P004`), representing `3–4` biological participants (identity uncertain due to `P004`)**. Because biological uniqueness of `P004` is unconfirmed, this corpus does **not** claim `4` independent participants.

---

## 1. Corpus Overview & Verification Basis

Computed from verified files in `outputs/calibration_pilot/pilot_manifest.csv`, `outputs/calibration_pilot/pilot_summary.json`, and individual `measurements.csv` / `quality_report.json` audits (`stage_a_preliminary_quality_review.md`, `p003_quality_review.md`, `p004_quality_review.md`, `p001_repeatability_review.md`, `p003_camera_position_review.md`):

| Gate / Telemetry Dimension | Verified Result | Verification Classification |
|---|---|---|
| Total completed pilot recordings | **`6`** (`0` corrupted directories) | **Verified by actual pilot evidence** |
| Recorded anonymous IDs vs biological headcount | **`4` IDs (`P001`–`P004`) / `3–4` biological participants (uncertain due to `P004`)** | **Verified by actual pilot evidence** *(with governance limitation)* |
| Total observations / valid timestamps | **`2,478` / `2,478`** (`0` duplicate, `0` non-monotonic, `0` invalid) | **Verified by actual pilot evidence** |
| Total valid measurements | **`2,120`** (`85.55%` aggregate across `2,478` observations) | **Verified by actual pilot evidence** |
| Capture condition, hardware, lighting, eyewear | `100%` `stage_a_technical`, `neutral_natural_blink`, `CAM_LAPTOP_01`, `even_daylight`, `glasses_worn=none` | **Verified by actual pilot evidence** |
| Camera position strata | `5` `laptop_low` + `1` `eye_level` *(strictly stratified during analysis)* | **Verified by actual pilot evidence** |
| Raw video files (`.avi` / `.mp4`) | **`0`** (`raw_video_present=False` across all `6` captures; Derived-Only) | **Verified by actual pilot evidence** |
| Opt-in raw-video & live early-stop / `--camera-index 99` error paths | Raw video opt-in **Not applicable to this Derived-Only pilot scope**; early-stop & camera error **Verified by automated tests** / **Not physically executed** | **Verified by automated tests** / **Limitation** |

*(Note: `pilot_summary.json` programmatically reports `independent_participant_count: 4` because it indexes distinct directory IDs `P001`–`P004`; official Stage A reporting restricts independent confirmed volunteers to `P001`–`P003` [`N=3`] and treats corpus biological count strictly as `3–4`.)*

---

## 2. Recording-Level Exploratory Quality Summary

| Recording Key | Position Tag | Status (`observed_duration_sec` / `effective_fps`) | Face Tracking (`Max Missing Gap`) | Valid Measurements (`Partial Landmarks`) | EAR Median (`IQR`) | MAR Median (`>0.15` Count) | `NeutralCalibrator` Observer |
|---|---|---|---|---|---|---|---|
| `P001__S001__R001` | `laptop_low` | `completed_with_warnings` (`30.015s` / `13.860` fps) | `76.26%` (`6,171 ms`) | `65.71%` `274/417` (`44`, `10.55%`) | `0.392203` (`0.042963`) | `0.005973` (`0`) | **ACCEPTED** (`59.2%`, `0.393825`) |
| `P001__S002__R001` | `laptop_low` | `completed` (`30.016s` / `13.759` fps) | `99.28%` (`188 ms`) | `99.28%` `411/414` (`0`, `0.00%`) | `0.327149` (`0.087524`) | `0.013291` (`3` bursts `>0.15`) | **ACCEPTED** (`53.1%`, `0.350630`) |
| `P002__S001__R001` | `laptop_low` | `completed` (`30.047s` / `13.745` fps) | `97.10%` (`328 ms`) | `89.37%` `370/414` (`32`, `7.73%`) | `0.350805` (`0.134571`) | `0.012684` (`64`) | **REJECTED** (`39.6%`, `max_ear_std`) |
| `P003__S001__R001` | `laptop_low` | `completed` (`30.016s` / `13.859` fps) | `100.0%` (`0 ms`; pose dropout `2,375 ms`) | `69.54%` `290/417` (`127`, `30.46%`) | `0.185510` (`0.137918`) | `0.014886` (`67`) | **REJECTED** (`15.8%`, `min_acceptance_ratio`) |
| `P003__S001__R002` | `eye_level` | `completed` (`30.016s` / `13.559` fps) | `98.77%` (`140 ms`; invalid gap `297 ms`) | `98.28%` `401/408` (`2`, `0.49%`) | `0.308820` (`0.061176`) | `0.014758` (`6`) | **ACCEPTED** (`73.5%`, `0.312392`) |
| `P004__S002__R001` | `laptop_low` | `completed_with_warnings` (`30.016s` / `13.559` fps) | `91.67%` (`2,172 ms`) | `91.67%` `374/408` (`0`, `0.00%`) | `0.337146` (`0.049943`) | `0.010853` (`0`) | **ACCEPTED** (`66.7%`, `0.341422`) |

---

## 3. Key Technical Quality Findings

1. **Timing & Timestamp Integrity (`PASSED`):** Across all `2,478` frames collected in `6` live `30s` captures (`30.015s–30.047s`), `monotonic_clock_ms` recorded `0` timestamp anomalies, sustaining stable synchronous throughput of `13.559–13.860` FPS (~`72–74 ms` mean interval). Missing-face and pose-invalid cells remained `None`/blank with zero silent repair.
2. **Startup Missing-Face Warnings & Organic Gap Recovery:** `P001__S001__R001` (`6,171 ms` initial `no_face`, `76.26%` coverage) and `P004__S002__R001` (`2,172 ms` initial `no_face`, `91.67%` coverage) triggered accurate `completed_with_warnings` flags and recovered `97.85%–100.0%` post-acquisition face tracking once seated alignment stabilized (`P001__S002__R001` eliminated startup loss to `188 ms` / `99.28%` valid).
3. **`pose_valid=False` Under `laptop_low` vs `eye_level` Diagnostic:** Every partial-landmark loss across Stage A (`44` in `P001__S001__R001`, `32` in `P002__S001__R001`, `127` in `P003__S001__R001`, `2` in `P003__S001__R002`) occurred with `eye_valid=True` and `mouth_valid=True` while `pose_valid=False` (OpenCV 6-point `solvePnP` failure). Elevating `CAM_LAPTOP_01` from `laptop_low` to `eye_level` in `P003__S001__R002` reduced partial landmarks from `30.46%` (`127/417`) to `0.49%` (`2/408`) while preserving open-eye median EAR (`0.319409` vs `0.317288`).
4. **Fail-Safe Calibration Behavior Without Threshold Edits:** Unchanged `NeutralCalibrator` accepted `4/6` stable recordings (`53.1%–73.5%` acceptance ratio, baselines `0.312392–0.393825`) and correctly rejected `2/6` degraded streams (`P002__S001__R001` via `max_ear_std`; `P003__S001__R001` via `min_acceptance_ratio`).
5. **Unstratified Aggregation Caveat:** Unmodified `analyzer.py` pools `P003__S001__R001` (`laptop_low`) and `P003__S001__R002` (`eye_level`) into one participant average in `pilot_summary.json`; position comparisons remain strictly stratified per `p003_camera_position_review.md`.

---

## 4. Analytical & Clinical Boundaries

- Stage A quality telemetry is **exploratory engineering instrumentation only**.
- It does **NOT** establish clinical validity, driver-monitoring accuracy, or population-level reference ranges, and has **NOT** modified `src/sleepwatch/calibration.py`, classification thresholds, feature definitions, datasets, or trained ML models.
