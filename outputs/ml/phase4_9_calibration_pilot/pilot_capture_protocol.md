# SLEEPWATCH AI — Phase 4.1.9: Pilot Calibration Capture Protocol

> **Non-Clinical Governance Notice**: SLEEPWATCH AI pilot calibration is an experimental academic acquisition workflow. It is **NOT** medically or clinically validated and does not diagnose drowsiness, fatigue, or clinical sleep disorders.

---

## 1. Staged Execution Model

| Stage | Target Independent Cohort | Purpose | Advancement Gate |
|---|---|---|---|
| **Stage A — Technical Pilot** (`stage_a_technical`) | **`3–5` independent participants** | Verify webcam reliability, timestamp continuity, CSV/JSON serialization, exploratory quality reports, participant instruction clarity, repeat-session workflows, and failed-capture recovery (`R001 -> R002`). | Complete Stage A review & fix any collection ergonomics issues **before** opening Stage B. Stage A results must NEVER be used to claim final threshold validity. |
| **Stage B — Main Pilot** (`stage_b_main`) | **`25–30+` independent participants** *(proposed exploratory target, not a guaranteed sufficient final sample size)* | Gather multi-aperture, multi-camera, multi-lighting baseline data for Phase A empirical threshold validation ([validation_plan.md](../phase4_7_calibration_protocol/validation_plan.md)). | **Locked (`PENDING_STAGE_A_REVIEW`)** until Stage A technical review passes. Requires explicit UI acknowledgment (`stage_b_review_acknowledged`) if triggered manually. |

---

## 2. Acquisition Configuration & Duration

- **Default Experimental Duration**: `30.0` seconds (`target_duration_sec`, configurable between `(0, 300]` seconds via UI or `--duration`). Aligned with Phase 4.1.7 (`10s–30s` prefix ablation benchmark).
- **Shadow Reference Diagnostics**: Runs existing unchanged `NeutralCalibrator` in read-only parallel solely to document legacy behavior (`e.g.,` tracking how often `min_ear=0.18` rejects narrow-eyed healthy participants). Pilot CSV/metadata always save regardless of shadow verdict.
- **Stop Anytime**: Participant or operator can click **Stop Safely Anytime** (or press `Ctrl+C` in CLI); partial observations and metadata are atomically saved with `capture_status = "stopped_early"`.

---

## 3. Verbatim Participant Instructions Shown Before & During Capture

1. **Sit comfortably** in your normal seated working or study posture.
2. **Position your face naturally** and unobstructed in front of the webcam.
3. **Look toward the camera** or primary screen center naturally.
4. **Keep a comfortable, relaxed neutral head posture** and gently closed, relaxed mouth.
5. **Blink normally throughout the recording**; do **NOT** deliberately force your eyes open or stare without blinking.
6. **Avoid exaggerated facial expressions**, speaking, or smiling broadly during the neutral segment.
7. **Avoid unnecessary head turning, nodding, or leaning away** while recording.
8. **Stop safely at any time** if you feel uncomfortable or need to pause.

---

## 4. Capture Conditions & Repeat Session Protocol

Every capture logs structured setup context (`camera_setup_id`, `camera_position_tag`, `lighting_condition`, `glasses_worn`, `capture_condition`):

- **Primary Baseline Condition**: `neutral_natural_blink` (`30s` calm neutral gaze).
- **Optional Protocol Controls** (on technical/validation subsets): `neutral_suppressed_blink_control`, `stress_eyes_closed`, `stress_speaking`, `stress_head_movement`.
- **Repeat Recordings**: Same anonymous `participant_id` may complete multiple recordings:
  - Same session (`S001/R001`, `S001/R002`) — within-session test-retest & lighting/control pairs;
  - Later session (`S002/R001`) — cross-day stability or altered `camera_setup_id` (`laptop_low` vs `eye_level` vs `off_axis`).
- **Independence Rule**: `pilot_summary.json` groups all repeat recordings by `participant_id` (`repeat_recordings_count`) and aggregates participant-level medians prior to cohort reporting so repeat visits NEVER inflate independent `N`.
