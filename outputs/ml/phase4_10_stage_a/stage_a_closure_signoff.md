# Phase 4.1.10 — Final Stage A Closure Sign-Off

**Project:** SLEEPWATCH AI  
**Approval Direction Executed:** `CLOSE AFTER MINIMUM ACTIONS`  
**Sign-Off Date:** `2026-12-06`  
**Final Stage A Decision:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`**  
**Stage B Authorization Status:** **`HOLD / NOT AUTHORIZED`**

> **Strict Scope Notice:** This technical pilot is an internal engineering instrumentation and acquisition feasibility check only. It is **NOT** clinical validation and **NOT** population-level validation. No production source code (`src/sleepwatch/`), calibration thresholds, feature pipelines, datasets, or trained ML models were modified.

---

## 1. Final Evidence Inventory

Verified directly against `outputs/calibration_pilot/pilot_manifest.csv`, `outputs/calibration_pilot/pilot_summary.json`, per-recording bundles, and Phase 4.1.10 audit documents:

| Inventory Metric | Verified Final Result | Evidence Basis |
|---|---|---|
| Completed recordings | **`6`** (`P001__S001__R001`, `P001__S002__R001`, `P002__S001__R001`, `P003__S001__R001`, `P003__S001__R002`, `P004__S002__R001`) | Verified by actual pilot evidence |
| Recorded anonymous participant IDs | **`4`** (`P001`, `P002`, `P003`, `P004`) | Verified by actual pilot evidence |
| Biological participant headcount | **`3–4` biological participants (identity uncertain due to `P004`)** | Verified participant accounting governance |
| Repeat-session / repeat captures | **`2`** (`P001__S002__R001`, `P003__S001__R002`) | Verified by actual pilot evidence |
| Total logged observations | **`2,478`** | Verified by actual pilot evidence |
| Valid `monotonic_clock_ms` timestamps | **`2,478` / `2,478`** (`0` duplicate, non-monotonic, or invalid timestamps) | Verified by actual pilot evidence |
| Complete valid measurements | **`2,120`** (`85.55%` aggregate across `2,478` observations) | Verified by actual pilot evidence |
| Corrupted recording directories | **`0`** | Verified by actual pilot evidence |
| Raw `.avi` / `.mp4` video files | **`0`** (`raw_video_present = False` across all `6` recordings) | Verified by actual pilot evidence |
| Unchanged `NeutralCalibrator` outcomes | **`4` ACCEPTED / `2` REJECTED** | Verified by actual pilot evidence |
| Formal technical follow-up reviews | `P001` repeat-session comparison + strictly stratified `P003` camera-position diagnostic documented | Verified by actual pilot evidence |
| Full automated regression suite (`pytest`) | **`120 passed`** (`0` failed, `0` skipped), including **`7` pilot regression tests passed** | Verified by automated tests |
| Protected artifacts & recording checksums | Byte-for-byte unchanged across `src/`, `data/`, `models/`, and `outputs/calibration_pilot/` | Verified via SHA-256 check |

---

## 2. Participant Accounting & `P004` Limitation

- **`4` recorded participant IDs** (`P001`, `P002`, `P003`, `P004`) exist on disk.
- **Biological participant count is `3–4`, identity uncertain due to `P004`:** `P004__S002__R001` was recorded under `P004` and session `S002` during an attempted workflow intended for `P001/S002/R001`, and existing logs/telemetry cannot definitively confirm or refute biological independence from `P001`.
- **Preservation Guarantee:** `P004__S002__R001` under `outputs/calibration_pilot/participants/P004/sessions/S002/recordings/R001/` has **not** been renamed, moved, deleted, or reassigned.
- **No Claim of `4` Independent Participants:** Although unmodified `scripts/calibration_pilot/analyzer.py` computes `independent_participant_count: 4` in `pilot_summary.json` by counting distinct directory IDs, official SLEEPWATCH AI reporting locks **`3–4` biological participants** (`3` confirmed independent volunteers `P001`, `P002`, `P003`) and does **not** claim `4` independent participants.

---

## 3. Capture Quality Summary

All `6` real captures ran under `stage_a_technical`, `neutral_natural_blink`, `CAM_LAPTOP_01` (`640x480`), `even_daylight`, and `glasses_worn=none` (`5` at `laptop_low`, `1` at `eye_level`):
- **Cadence & Duration Stability:** Every capture hit target `30.0s` cleanly (`30.015s–30.047s` observed), maintaining `13.559–13.860` effective FPS (~`72–74 ms` mean interval) with **`0` timestamp anomalies** across `2,478` frames and faithful `None`/blank CSV preservation on dropped detections.
- **Completion & Missing-Face Handling:** `4` recordings finished `completed`; `2` triggered accurate `completed_with_warnings` status due to startup framing dropouts (`P001__S001__R001`: `76.26%` face coverage, `6,171 ms` gap; `P004__S002__R001`: `91.67%` face coverage, `2,172 ms` gap). Pre-capture framing in `P001__S002__R001` reduced missing-face time to `188 ms` (`99.28%` valid).
- **Pose-Validity Bottleneck:** Across all `6` recordings, partial-landmark drops occurred solely when OpenCV 6-point `solvePnP` (`pose_valid=False`) failed while eye/mouth tracking stayed intact (`44` in `P001__S001__R001`, `32` in `P002__S001__R001`, `127` in `P003__S001__R001`, `2` in `P003__S001__R002`).

---

## 4. Calibration Acceptance & Rejection Summary (`NeutralCalibrator`)

Running unmodified production `NeutralCalibrator` criteria across real webcam recordings validated both acceptance on steady open-eye streams and fail-safe rejection on noisy/incomplete streams:
- **Accepted (`4/6`):**
  - `P001__S001__R001` (`59.2%` accepted, baseline `0.393825`)
  - `P001__S002__R001` (`53.1%` accepted, baseline `0.350630`)
  - `P003__S001__R002` (`eye_level`, `73.5%` accepted, baseline `0.312392`)
  - `P004__S002__R001` (`66.7%` accepted, baseline `0.341422`)
- **Rejected (`2/6`):**
  - `P002__S001__R001` (`39.6%` ratio; rejected via `max_ear_std` due to multi-second low-EAR spans, `64` high-MAR frames `>0.15`, and large head rotations)
  - `P003__S001__R001` (`laptop_low`, `15.8%` ratio; rejected via `min_acceptance_ratio` from combined `30.46%` `pose_valid=False` loss and behavioral instability)

---

## 5. `P001` Repeatability Limitations (`p001_repeatability_review.md`)

Comparing `P001__S001__R001` vs `P001__S002__R001` (`CAM_LAPTOP_01`, `laptop_low`, ~`35.5` hours apart):
- Operator workflow and valid measurement coverage improved sharply (`65.71% -> 99.28%`, `44 -> 0` partial landmarks, startup `6,171 ms` gap reduced to `188 ms`), and both passed `NeutralCalibrator`.
- However, EAR median dropped `-0.065054` (`0.392203 -> 0.327149`), raw EAR IQR expanded `2.04x` (`0.042963 -> 0.087524`), open-eye (`EAR >= 0.25`) median shifted `-0.04895` (`0.392203 -> 0.343252`), and observer baseline shifted `-0.043195` (`-10.97%`: `0.393825 -> 0.350630`) alongside real blinks (`20` low-EAR runs `<0.20` in `S002` vs `0` in `S001`) and large seated head-pose changes (`-7.18°` pitch, `-5.95°` yaw, `-13.17°` roll).
- **Limitation:** With only `n = 2` recordings on one participant ID, **statistical repeatability is NOT established**.

---

## 6. `P003` Camera-Position Diagnostic Limitations (`p003_camera_position_review.md`)

Comparing same-sitting `P003__S001__R001` (`laptop_low`) vs `P003__S001__R002` (`eye_level`, ~`39.7` minutes later on `CAM_LAPTOP_01`), **strictly separated and never pooled**:
- Elevating the camera to `eye_level` coincided with partial landmarks falling from `30.46%` (`127/417`, `2,375 ms` max dropout) to `0.49%` (`2/408`, `297 ms` max invalid gap), valid coverage rising from `69.54%` to `98.28%`, and `NeutralCalibrator` flipping from `REJECTED` (`15.83%`) to `ACCEPTED` (`73.53%`, baseline `0.312392`).
- Open-eye (`EAR >= 0.25`) medians stayed nearly identical (`0.319409`, `n=70` vs `0.317288`, `n=346`; IQRs `0.052843` vs `0.052728`), indicating open-eye EAR stability across angles while separating tracking recovery from whole-recording median distortion (`0.18551 -> 0.30882`).
- **Limitations:** Single participant (`n = 1`, `2` unrandomized runs) with simultaneous behavioral co-variation (`MAR > 0.15` `23.10% -> 1.50%`, `EAR < 0.18` `49.31% -> 5.49%`) and elapsed time (`+39.7` min). `eye_level` is **promising for further evaluation, not a causal or universally validated rule**. Unmodified `analyzer.py` pools across camera positions inside `pilot_summary.json`, so reports must preserve manifest stratification.

---

## 7. Privacy & Data Integrity Findings

- **Derived-Only Local Privacy Compliance (`100%`):** `raw_video_recording_enabled=false`, `consent_confirmed=false`, `raw_video_filename=null`, `local_only=true`, `cloud_upload=false` on all `6` recordings; **`0` `.avi` / `.mp4` files** exist anywhere under `outputs/calibration_pilot/`.
- **Production Isolation & Read-Only Preservation:** `0` references to `calibration_pilot` in `src/sleepwatch/`. UI operated over local loopback (`127.0.0.1:8055`). Source code, calibration criteria, datasets (`uta_rldd_features*.csv`), ML models (`model.joblib`), and all existing participant recording bundles remain completely unmodified (SHA-256 verified).

---

## 8. Outstanding Physical Validation Limitations (No Fabricated `Stage 0` Passes)

Reconciled honestly in [desk_validation_results.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/desk_validation_results.md):
- **Verified by actual pilot evidence:** Loopback capture workflow (`0.1`), 30s neutral derived-only captures (`0.3`), live duplicate rejection on `P001/S001/R001` (`0.4`), organic missing-face gap logging/recovery (`0.6`: `6,171 ms` in `P001__S001__R001` and `2,172 ms` in `P004__S002__R001`), multi-session `S002` storage, and `analyze.py` corpus aggregation (`0.8` partial).
- **Verified by automated tests & Not physically executed on hardware:** Unconsented raw-video `400` / invalid-ID UI negative probes (`0.2`), live webcam early-stop partial preservation (`0.5`), and live CLI `--camera-index 99` failure-folder test (`0.8` partial; skipped via CLI to keep `outputs/calibration_pilot/` free of synthetic `FAILED` directories).
- **Not applicable to this Derived-Only pilot scope (Verified by automated tests):** Physical opt-in raw `.avi` recording and deletion (`0.7`) was intentionally excluded because Stage A ran strictly without raw video creation.

---

## 9. Explicit Scope Limitations

1. **NOT Clinical or Population-Level Validation:** `3–4` biological volunteers on `stage_a_technical` do **not** validate fatigue detection, medical readiness, or multi-demographic generalizability.
2. **Single Hardware, Lighting, and Accessory Stratum:** `100%` `CAM_LAPTOP_01` (`~13.6–13.9` FPS), `even_daylight`, `glasses_worn=none`, `neutral_natural_blink`; low light, glare, glasses, external cameras, and drowsiness states remain completely untested.
3. **No Threshold Tuning or ML Deployment Basis:** Stage A provides zero ground-truth alertness labels and makes zero calibration threshold or trained ML model adjustments.

---

## 10. Final Closure Sign-Off Decision

- **Date:** `2026-12-06`
- **Final Stage A Decision:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`**
- **Stage B Status:** **`HOLD / NOT AUTHORIZED`**
- **Next Project Direction:** Stage A documentation is formally closed. Project effort returns to core SLEEPWATCH AI ML / final-project deliverables with frozen data/calibration boundaries preserved intact.
