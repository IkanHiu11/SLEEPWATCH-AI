# Phase 4.1.10 — Stage A Preliminary Data Quality Review (`N=2`)

> **Milestone Status:** **`STAGE A IN PROGRESS` (`2 / 3–5` independent participants collected; `P003` required minimum not yet reached)**  
> **Stage B Authorization:** **`NOT AUTHORIZED` (`PENDING_STAGE_A_REVIEW`)**  
> **Review Mode:** Read-only exploratory telemetry audit. Zero changes made to production code (`src/sleepwatch/`), calibration thresholds, ML models, or existing `P001`/`P002` recording bundles.

---

## 1. Corpus Inventory, Participant Independence, and Privacy Verification

Running the supported corpus workflow (`.\.venv\Scripts\python.exe scripts/calibration_pilot/analyze.py --pilot-dir outputs/calibration_pilot`, without `--reanalyze-all` so existing recording directories remained untouched byte-for-byte) verified:

- **Independent Participants (`N`):** `2` (`P001`, `P002`)
- **Total Recordings:** `2` (`repeat_recordings_count = 0`; `repeat_sessions_treated_as_independent = false`)
- **Corrupted Recording Directories:** `0`
- **Distinct Anonymous Participant Identity Check:**
  - `P001__S001__R001`: `participant_id="P001"`, `session_id="S001"`, `recording_id="R001"`, `recording_uuid="80e7193d8fcf49778d1241fa98bacb67"`, recorded `2026-12-04T17:14:48.446261+00:00` (`2026-12-05T00:15:21` local).
  - `P002__S001__R001`: `participant_id="P002"`, `session_id="S001"`, `recording_id="R001"`, `recording_uuid="0dbb3d41ec4e49059bdf57ca15fe1a4c"`, recorded `2026-12-06T04:13:59.171506+00:00` (`2026-12-06T11:14:30` local).
  - Both IDs match anonymous schema conventions, carry distinct UUIDs and separate capture sessions ~35 hours apart, and show distinct participant EAR baselines (`0.392202` vs `0.350805`).

### Exact Corpus & Recording Files Inspected

- Corpus summary outputs (`outputs/calibration_pilot/`):
  - `outputs/calibration_pilot/pilot_manifest.csv`
  - `outputs/calibration_pilot/pilot_summary.json`
  - `outputs/calibration_pilot/pilot_summary.md`
- `P001` bundle (`outputs/calibration_pilot/participants/P001/sessions/S001/recordings/R001/`):
  - `measurements.csv` (`62,183` bytes; SHA-256 `8BE9A997A53DDD589A55352EB86ADBEDB18EEDC8F05A612658F041E5F1C29DD9`)
  - `metadata.json` (`3,232` bytes; SHA-256 `0880355E0380580B7775AFF754EB31D4D91FA511B4824F2C24B5EDCC50C6017B`)
  - `quality_report.json` (`13,235` bytes; SHA-256 `BA34092B420EA2F7F0C50AF1C56EF3E2B1CAAE6471EB0F567928FEB8CB1B2D52`)
  - `quality_report.md` (`3,141` bytes; SHA-256 `1EE9BE4E56D52F6F288AC46187F3870E6F170B5B87634CF4EEF98A160FE82F36`)
- `P002` bundle (`outputs/calibration_pilot/participants/P002/sessions/S001/recordings/R001/`):
  - `measurements.csv` (`70,013` bytes; SHA-256 `410C8734748C5A661A178B0CDD5F98E1DB067C0FD8D1AAC6CE328C64CFBF2F81`)
  - `metadata.json` (`3,593` bytes; SHA-256 `2869B25B59404291940FE9C4DA9DDB74F9E98600636B90EE4BD2CD6F8EDFCA72`)
  - `quality_report.json` (`13,515` bytes; SHA-256 `5401E0A3CF0E40832AABC6EE4F61A47B91ED315EFA987E1456FF0374B561DC9B`)
  - `quality_report.md` (`3,181` bytes; SHA-256 `C3C44A9677C9A7D7AE9C520C57773A07A7C9199F76669C91B6214DC6B6757193`)

### Privacy Defaults Verification (Both Recordings)

| Privacy Field | `P001__S001__R001` | `P002__S001__R001` |
| :--- | :--- | :--- |
| `raw_video_recording_enabled` | `false` | `false` |
| `raw_video_present` (on disk / manifest) | `False` | `False` |
| `raw_video_filename` | `null` | `null` |
| `consent_confirmed` | `false` | `false` |
| `local_only` / `cloud_upload` | `true` / `false` | `true` / `false` |
| `thresholds_modified` / `clinically_validated` | `false` / `false` | `false` / `false` |

Both recordings strictly enforce derived-only local storage with raw video disabled and no video files written.

---

## 2. Side-by-Side Comparison: `P001` vs `P002`

Both recordings shared identical metadata configuration tags (`pilot_stage=stage_a_technical`, `capture_condition=neutral_natural_blink`, `camera_setup_id=CAM_LAPTOP_01`, `camera_position_tag=laptop_low`, `lighting_condition=even_daylight`, `glasses_worn=none`, `640x480`, `reported_camera_fps=30.0`, `target_duration_sec=30.0`).

| Metric | `P001__S001__R001` | `P002__S001__R001` |
| :--- | :--- | :--- |
| **Capture Status** | `completed_with_warnings` | `completed` |
| **Observed Duration (`target=30.0s`)** | `30.015s` | `30.047s` |
| **Total Observations / Valid Timestamps** | `417` / `417` | `414` / `414` |
| **Timestamp Anomalies (Dup / Non-Mono / Invalid)** | `0` / `0` / `0` | `0` / `0` / `0` |
| **Effective FPS / Mean Frame Gap** | `13.86` fps / `72.15 ms` (max `328 ms`) | `13.745` fps / `72.75 ms` (max `110 ms`) |
| **Face Tracking Coverage (`face_detected_count`)** | `76.26%` (`318 / 417`; `99` `no_face`) | `97.10%` (`402 / 414`; `12` `no_face`) |
| **Max Continuous Missing-Face Dropout** | `6,171 ms` (`idx 0..91`, `0–5s+`) | `328 ms` (`idx 1..5`) |
| **Valid Measurement Ratio (`measurement_valid=True`)** | `65.71%` (`274 / 417`) | `89.37%` (`370 / 414`) |
| **Partial Landmark (`eye/mouth=True, pose=False`)** | `44` (`10.55%`) | `32` (`7.73%`) |
| **Multi-Face Frames (`num_faces > 1`)** | `0` | `0` |
| **EAR Median / Mean** | `0.392202` / `0.388948` | `0.350805` / `0.321727` |
| **EAR IQR / Scaled MAD / Rel IQR** | `0.042963` / `0.030175` / `0.10954` | `0.134572` / `0.086707` / `0.38361` |
| **EAR Range (`min` .. `p10` .. `p90` .. `max`)** | `0.28924` .. `0.340657` .. `0.428467` .. `0.50174` | `0.060774` .. `0.117773` .. `0.440283` .. `0.538678` |
| **Frames with `EAR < 0.20` (`< 0.18`)** | `0` (`0`) | `56` (`52`) of `370` valid |
| **Bilateral EAR Asymmetry Abs Median (`L` vs `R`)** | `0.053282` (`0.364926` vs `0.416528`) | `0.022267` (`0.336284` vs `0.357221`) |
| **MAR Median / IQR / Max** | `0.005973` / `0.004438` / `0.090015` | `0.012684` / `0.056744` / `0.742719` |
| **Frames with `MAR > 0.15`** | `0` | `64` (`max 0.742719`) |
| **Pitch Median / IQR (`min`..`max`)** | `9.43°` / `4.18°` (`-27.14°`..`19.46°`) | `5.36°` / `11.72°` (`-92.38°`..`29.90°`) |
| **Yaw Median / IQR (`min`..`max`)** | `8.31°` / `4.13°` (`0.49°`..`19.28°`) | `6.07°` / `7.84°` (`-31.30°`..`39.81°`) |
| **Roll Median / IQR (`min`..`max`)** | `5.88°` / `1.67°` (`0.54°`..`14.35°`) | `-3.87°` / `3.95°` (`-20.94°`..`37.86°`) |
| **Max Pose IQR (`max_pose_iqr_deg`)** | `4.176538°` | `11.717272°` |
| **Exploratory Joint 3.5x MAD Outlier Rate** | `12.77%` (`35/274`, `0` EAR downward) | `28.65%` (`106/370`, `98` MAR upper) |
| **Read-Only `NeutralCalibrator` Diagnostic** | **`ACCEPTED`** (`247` accepted, `ratio=0.5923`) | **`REJECTED`** (`failed_checks=["max_ear_std"]`, `accepted=164`, `ratio=0.3961`) |

**Cohort Aggregate (`N=2`, `pilot_summary.json`):**
- Participant-median EAR: median `0.371503`, IQR `0.020698` (`0.350805` .. `0.392202`)
- Participant-median EAR relative IQR: median `0.246575` (`0.10954` .. `0.38361`)
- Participant-median face tracking coverage: median `86.68%` (`76.26%` .. `97.10%`)

---

## 3. Observed Facts (Telemetry & Source Code)

### Why `P001__S001__R001` Received `completed_with_warnings`
1. **Trigger Rule (`scripts/calibration_pilot/capture.py:290-300`, `analyzer.py:612-617`):** `capture.py` upgrades `CaptureStatus.COMPLETED` to `completed_with_warnings` whenever `quality_report["exploratory_flags"]` is non-empty.
2. **Exact Flags Triggered by `P001`:**
   - `"Face tracking coverage below 80% (76.3%)."` (`face_detected_count = 318 / 417 = 76.26%`)
   - `"Continuous missing-face dropout of 6171 ms exceeds 1500 ms."` (`max_continuous_missing_face_ms = 6171 ms`)
3. **Timing Localization of the Missing-Face Block:**
   - `measurements.csv` rows `0–91` (`elapsed_ms = 0` to `6171`, `92` consecutive frames covering `0–5s` completely and the start of `5–10s`) all recorded `face_detected=False`, `num_faces=0`, `tracking_quality=no_face`. An early frame gap of `328 ms` (`idx 2`, `390 ms`) also occurred inside that initial block (`gaps_over_200ms = 1`).
   - Once face tracking locked at `idx 92` (`6,171 ms`), face coverage across the remaining `325` frames (`idx 92..416`, `6.17s–30.015s`) was **`97.85%` (`318 / 325`)**, with only `7` brief missing-face frames (`3` at `6.86–7.06s`, `1` at `11.27–11.33s`, `3` at `17.84–18.05s`).
4. **Identifiable Cause of the Remaining Validity Gap (`76.26%` face coverage vs `65.71%` complete validity):**
   - All `44` frames where `face_detected=True` yet `measurement_valid=False` had `tracking_quality=partial_landmarks`, `eye_valid=True`, `mouth_valid=True`, and **`pose_valid=False`**. Both `ear` and `mar` remained populated in CSV on all `44` rows; only `pitch`/`yaw`/`roll` were empty.
   - `42` of those `44` pose failures occurred late in the recording between `23,468 ms` and `29,437 ms` (`idx 329..408`), plus `2` frames at `12,000–12,046 ms` (`idx 174..175`).
   - Inspection of `src/sleepwatch/features/head_pose.py:78-184` shows `pose_valid=False` returns `None` only on degenerate/insufficient landmarks, OpenCV `solvePnP` failures, behind-camera projection (`tz <= 0`), or non-finite Euler angles.
5. **High Post-Acquisition Eye Stability in `P001`:** Despite missing the initial 6.2s and late pose dropouts, valid frames showed tight EAR stability (`IQR = 0.042963`, `relative_iqr = 0.10954`, `0` frames `< 0.20`, `0` `MAR > 0.15`), enabling the unchanged `NeutralCalibrator` reference check to mark `P001` `ACCEPTED` (`247` accepted samples, `candidate_baseline_median_ear = 0.393825`).

### Why `P002__S001__R001` Had `completed` Status Yet `EAR IQR = 0.134572` and `NeutralCalibrator = REJECTED`
1. **Why Pilot Status Remained `completed`:** The pilot `exploratory_flags` check audits recording integrity only (coverage `>= 80%`, continuous dropout `<= 1500 ms`, timestamp anomalies `== 0`, median EAR `>= 0.18`, duration `>= 80%` target), NOT signal variance or neutral-compliance spread. Because `P002` had `97.10%` face coverage, max missing gap `328 ms`, `0` timestamp anomalies, median EAR `0.350805`, and `30.047s` duration, `exploratory_flags` was empty and capture status stayed `completed`.
2. **Concrete Telemetry Drivers Behind `P002`'s High `EAR IQR` (`0.134572`):**
   - Temporal segment breakdown shows EAR instability concentrated heavily after `15s` and especially in `20–30s`:
     - `0–5s`: `ear_median=0.3922`, `ear_iqr=0.0464`
     - `5–10s`: `ear_median=0.3667`, `ear_iqr=0.1298`, **`mar_median=0.1129`**, **`pose_max_iqr_deg=22.96°`**, **`pitch_median=-12.39°`**
     - `10–15s`: `ear_median=0.4006`, `ear_iqr=0.0782`, `pose_max_iqr_deg=10.45°`
     - `15–20s`: `ear_median=0.3281`, `ear_iqr=0.0273`
     - **`20–25s`**: **`ear_median=0.2446`**, **`ear_iqr=0.2371`**
     - **`25–30s`**: **`ear_median=0.2948`**, **`ear_iqr=0.2568`**
   - Unlike `P001` (`0` frames below `0.20`), `P002` recorded **`56` valid frames (`15.14%`) with `EAR < 0.20`** (`52` frames `< 0.18`), forming **multi-frame sustained low-EAR spans** rather than normal isolated ~100–250ms blinks (1 frame ≈ `73 ms` at `13.75 fps`):
     - `19,719–21,547 ms` (`idx 271..295`, ~`1.83s` continuous low EAR down to `0.0686`, co-occurring with pitch rising steadily from `+7.5°` to `+29.9°`).
     - `26,094–26,422 ms` (`idx 359..364`, `~0.33s`, EAR `0.0608–0.1232`).
     - `26,969–27,578 ms` (`idx 371..379`, `~0.61s`, EAR `0.0794–0.1059`).
     - `27,953–28,672 ms` (`idx 384..394`, `~0.72s`, EAR `0.0766–0.1482`).
   - Simultaneously, `P002` exhibited **`64` frames (`17.30%`) with `MAR > 0.15`** (max `0.742719` around `9.6s`; bursts at `0.8–3.0s`, `8.7–9.9s`, `24.9–25.6s`, `26.5–27.3s`), **`36` extreme-pose frames** (`|pitch| > 20°`, `|yaw| > 20°` up to `39.81°`, `|roll| > 15°`), and an isolated pose-solver discontinuity at `idx 95` (`7,047 ms`: `pitch=-92.38°, yaw=-31.30°, roll=+37.86°`).
   - Consequently, the unchanged read-only `NeutralCalibrator` rejected `P002` (`failed_checks=["max_ear_std"]`, overall `candidate_rejection_reason` counts: `59` mouth open, `52` eyes closed, `32` incomplete pose, `27` unstable eyes/blink, `24` head moving, `16` look straight at camera, `12` no face, `10` unstable mouth). Yes — **`P002`'s high EAR IQR (`0.134572`) definitely requires follow-up review** because it is driven by multi-second eye closures, mouth openings, and large head rotations rather than small natural blink noise.

---

## 4. Potential Explanations (Distinguished From Observed Facts)

- **`P001` Initial `6.17s` Missing-Face Period:** Consistent with a participant still positioning themselves in front of the laptop webcam, momentary occlusion/framing outside the ROI at capture start, or camera auto-exposure/focus settling immediately after clicking Start (supported by `328 ms` gap at `idx 2` and near-complete `97.85%` face tracking once acquired after `6.2s`).
- **Repeated Late Pose Failures (`44` frames in `P001`, `32` frames in `P002`) Under `CAM_LAPTOP_01` (`laptop_low`):** Both recordings report identical low webcam angle (`laptop_low`, `640x480` at `~13.8 fps`). Lower upward-looking camera geometry combined with positive pitch/yaw offsets can make the 6-point PnP solver (`cv2.SOLVEPNP_ITERATIVE`) fail (`tz <= 0` / degenerate projection) or flip (`P002` `idx 95` `-92.38°`) when landmarks foreshorten or shift toward frame edges.
- **`P001` Left/Right EAR Asymmetry (`0.3649` vs `0.4165`, `0.0533` abs difference):** Possibly reflects `P001`'s sustained positive yaw offset (`median = 8.31°`) and roll (`median = 5.88°`) foreshortening one eye more than the other, normal anatomical facial asymmetry, or lighting directionality across the brow.
- **`P002` High EAR IQR, High MAR, and Pose Swings During `neutral_natural_blink`:** Strongly consistent with **participant non-compliance / protocol deviation** (e.g., speaking, yawning/mouth movement, looking around, prolonged squinting or looking down during `20–30s`), though without raw video it is not directly observable whether every low-EAR dip was voluntary squinting, smiling/yawning constriction, downward gaze (`pitch ~+29.9°`), or genuine fatigue.
- **~`13.8` fps Effective Capture vs `30.0` fps Reported Camera Rate:** Typical CPU-bound capture + synchronous `FaceLandmarker` inference throughput on the test machine (`~72 ms` mean frame interval in both recordings).

---

## 5. Unknowns

Because raw video is disabled by design (`raw_video_present = False`) and only derived measurements exist:
1. Whether `P001`'s `0–6.17s` missing-face gap resulted from participant entry delay, laptop screen tilt adjustment, or webcam exposure warm-up.
2. Why `P001`'s pose estimation intermittently failed during `23.4–29.4s` while eye/mouth landmarks remained tracked (`ear` ~`0.44–0.50`, `mar` ~`0.005–0.011`).
3. Whether `P002`'s `0.8–3.0s` and `8.7–9.9s` high-MAR events and `19.7–21.5s` / `26–28.7s` low-EAR spans reflect intentional stress/talking/acting, unintentional distractions, or fatigue/drowsiness during a recording tagged `neutral_natural_blink`.
4. Within-participant repeatability across sessions (`S001` vs `S002`) or across `eye_level` vs `laptop_low` camera setups (neither `P001` nor `P002` has a repeat session yet).

---

## 6. Data Quality & Methodology Limitations

1. **Insufficient Cohort Size (`N=2`):** Does not yet meet the Stage A minimum (`3–5` independent participants). Distributions and medians over `N=2` have no population generalization value.
2. **All Recordings Limited to One Camera Geometry (`laptop_low` / `CAM_LAPTOP_01`):** No `eye_level` or `off_axis` comparisons or glasses/low-light tests exist yet.
3. **Exploratory Pilot Warnings vs Calibration Stability Gap:** `P002` demonstrates that a `neutral_natural_blink` capture can pass acquisition-level completeness checks (`completed`) despite severe protocol-stability failure (`NeutralCalibrator = REJECTED`, `MAR > 0.7`, `1.8s` low EAR, `pitch` `-92°..+30°`) — showing exploratory capture flags (`face_cov`, `dropout`, `ts_anomalies`) intentionally audit *hardware/tracking availability* rather than *participant stillness/compliance*.
4. **`~13.8 fps` Effective Cadence:** At `~72 ms` per frame (`13.7–13.9 fps`), fast normal blinks (~100–150 ms) span only 1–2 samples, increasing quantization noise on blink dynamics.
5. **No Threshold Optimization or Clinical Validity:** Exploratory MAD/IQR diagnostics must not be used to loosen `NeutralCalibrator` thresholds or infer clinical/alertness status.

---

## 7. Recommended Next Actions (Stage A Continues)

1. **Collect `P003__S001__R001` (and optionally `P004`–`P005`) to satisfy the `N >= 3` independent participant minimum** before making any Stage A readiness decision.
2. **Enforce Standardized Operator Pre-Capture Framing Check Before Clicking Start:** Verify in the live UI preview that the participant's face is stably framed *before* recording begins so `0–5s` framing gaps like `P001`'s `6.17s` startup dropout are avoided.
3. **Add `eye_level` Camera Position & Repeat Session (`S002`) Runs:** Collect at least `eye_level` alongside `laptop_low` (and repeat sessions under `S002`, keeping `repeat_sessions_treated_as_independent=False`) to test whether `partial_landmarks` (`pose_valid=False`) rates and `P001`-like pose dropouts improve at `eye_level`.
4. **Verify Participant Coaching / Optional Recapture for `P002` (as a Separate `R002` if Re-Captured, Never Overwriting `R001`):** During `neutral_natural_blink`, instruct volunteers to keep mouth relaxed/closed, face forward naturally, and look steadily toward the screen without talking or tilting sharply. Preserve `P002__S001__R001` untouched as an authentic real-world example of participant movement during uncalibrated acquisition.
5. **Investigate UI Warning Visibility for Unstable `NeutralCalibrator` Diagnostics (Future Non-Threshold UX Note Only):** After Stage A (`N >= 3`) finishes, review whether pilot operators should see an informational badge when `candidate_calibration_reference.state == "REJECTED"` or extreme `pose_max_iqr_deg` / `ear_iqr` occurs during `completed` `neutral_natural_blink` captures (without changing production thresholds or discarding captures).

---

## 8. Preliminary Stage A Decision

- **Stage A Status:** **`IN PROGRESS`** (`N=2` independent participants recorded; minimum target `3`).
- **`P003` Requirement:** **Required** (`P003+` needed before Stage A technical review can conclude).
- **Stage A Passed?** **`NO`**
- **Stage B Authorized?** **`NO` (`PENDING_STAGE_A_REVIEW`)**
