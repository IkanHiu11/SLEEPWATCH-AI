# Phase 4.1.10 — Controlled Stage A Follow-Up Experiment Plan

**Document Type:** Read-Only Experimental Design & Governance Plan  
**Current Corpus State:** `3` independent participants (`P001__S001__R001`, `P002__S001__R001`, `P003__S001__R001`), `0` repeat sessions, all captured using `CAM_LAPTOP_01` at `laptop_low` (`stage_a_technical`, `neutral_natural_blink`, `30s`, `Derived Only`).  
**Constraints Respected:** No webcam captures started; zero edits to `src/sleepwatch/`, thresholds, datasets, ML models, `P001`–`P003` baselines, or Stage B gate (`HOLD / PENDING_STAGE_A_REVIEW`).

---

## 1. Protocol Constraints Identified Before Planning New Captures

Inspection of `stage_a_participant_protocol.md`, `stage_a_limitations.md`, `phase4_10_readiness_decision.md`, `desk_validation_protocol.md`, `desk_validation_results.md`, `pilot_capture_protocol.md`, and `pilot_readiness_checklist.md` establishes these binding constraints:

1. **Formal Stage 0 Ledger Still `PENDING` for Failure Modes:** `desk_validation_results.md` still lists `[PENDING]` for operator hardware tests (`0.1`–`0.8`, including duplicate guard `409`, early stop, missing-face recovery, consented raw-video delete, and camera-unavailable handling). Although `P001`–`P003` proved end-to-end `30s` live capture works, formal Stage A sign-off still requires accounting for those Stage 0 checks (under reserved ID `P000` cleanly separated from `P001`–`P003`).
2. **Stage A Scope & Sample-Size Guardrail:** Captures must remain tagged `stage_a_technical` (never `stage_b_main`; `stage_b_review_acknowledged` unchecked). Stage A targets `3–5` independent participants; repeat/comparison sessions under `P001`–`P003` must keep `independent_participant_count == 3` (`repeat_sessions_treated_as_independent = false`).
3. **Immutability & Non-Overwriting Storage:** `PilotStorage.assert_unique_recording` blocks overwriting existing `(P, S, R)` folders. `P001__S001__R001`, `P002__S001__R001`, and `P003__S001__R001` must remain completely unmodified.
4. **Loopback, Anonymity & Privacy Locks:** Local UI must run strictly on `127.0.0.1:8055` (`cloud_upload=False`, `local_only=True`). Raw video remains **OFF (`False`)** by default, IDs must strictly match `^P[0-9]{3,4}$` / `^S[0-9]{3,4}$` / `^R[0-9]{3,4}$`, and `setup_notes` must contain zero PII.
5. **Known Operational & Analytical Constraints:**
   - Machine throughput is `~13.8 fps` (`~72 ms` mean interval), so fast blinks span 1–2 frames.
   - Live UI tile `EAR (Avg)` displays single-frame `(L+R)/2`, whereas `quality_report.json` summarizes only `measurement_valid=True` frames (excluding `pose_valid=False` rows).
   - Because `analyze_pilot_corpus()` in `scripts/calibration_pilot/analyzer.py` pools all `neutral_natural_blink` recordings per participant when computing `within_participant_ear_median_spread`, manual comparison via `pilot_manifest.csv` must explicitly stratify by `(participant_id, camera_position_tag, session_id)` so camera-height shifts are never mixed into same-setup repeatability.

---

## 2. Experimental Rationale

Across the initial `N=3` `laptop_low` captures:
- **`P001`:** `10.55%` (`44/417`) `partial_landmarks` (`pose_valid=False`), plus `6,171 ms` startup missing face (`76.26%` face coverage), yet high post-acquisition EAR stability (`IQR = 0.042963`, `NeutralCalibrator = ACCEPTED`).
- **`P002`:** `7.73%` (`32/414`) `partial_landmarks` (`pose_valid=False`), high `EAR IQR` (`0.134572`), frequent mouth openings (`64` valid frames `MAR > 0.15`), extreme pose excursions + isolated `-92.38°` pitch spike (`NeutralCalibrator = REJECTED`).
- **`P003`:** `100.0%` face detection (`0` missing faces) yet **`30.46%` (`127/417`) `pose_valid=False`** (up to **`2,375 ms` continuous pose dropout**), low valid EAR (`median = 0.18551`, `IQR = 0.137918`), `67` valid frames with `MAR > 0.15`, and **`NeutralCalibrator = REJECTED` (`acceptance_ratio = 15.83%`)**.

Because all 3 baseline captures used a single low laptop camera position (`CAM_LAPTOP_01`, `laptop_low`) and 0 repeat sessions exist, we cannot yet separate:
1. **Camera-angle / geometry effects** (`laptop_low` upward foreshortening causing 6-point PnP `pose_valid=False` failures and tilted eye aperture), from
2. **Inter-session / hardware variability** (re-seating, lighting/distance drift, time of day), or
3. **Participant anatomy / instruction compliance** (mouth movement, gaze downward, squinting, narrow palpebral baseline).

Do **not** assume or claim that camera height is the cause of `pose_valid=False` dropouts before testing the controlled within-participant comparison below.

---

## 3. Part A — Controlled Camera-Position Comparison (`laptop_low` vs `eye_level`)

### Diagnostic Starting Case: `P003`
Start exclusively with **`P003`** (highest `pose_valid=False` dropout at `30.46%` alongside `100.0%` face coverage) while preserving `P003__S001__R001` untouched.

#### Recording Sequence & Proposed IDs
`PilotStorage` confirms `P003` currently has `['S001']`, next `S001` slot `R002`, and next session slot `S002/R001`:

- **Protocol Option A (Preferred if `P003` is tested in the SAME sitting / session as `R001`):**
  - Record **`P003__S001__R002`** (`camera_position_tag = "eye_level"`).
  - *Why:* Same sitting holds time-of-day, room daylight, participant fatigue, and seat posture maximally constant against `P003__S001__R001` (`laptop_low`).
- **Protocol Option B (Required if `P003` returns on a LATER session / different sitting):**
  - Do **not** test `eye_level` alone in `S002` (that would confound camera height with inter-session time gap).
  - Instead capture two paired recordings back-to-back in `S002`:
    1. **`P003__S002__R001`** at `laptop_low` (fresh same-setup baseline in that sitting), followed immediately by
    2. **`P003__S002__R002`** at `eye_level` (changing only elevation).
  - Compare `S002__R001` vs `S002__R002` cleanly within the same session, and compare `S001__R001` vs `S002__R001` for cross-session repeatability.

#### Variables Held Constant
- **Participant:** `P003` (`participant_id="P003"`, `glasses_worn="none"`).
- **Camera Sensor & Optics (Critical):** Keep **`CAM_LAPTOP_01` (`camera_index=0`, `640x480`)** physically raised to eye level on a stable laptop stand/books so sensor noise, focal length, auto-exposure firmware, and USB latency do **not** co-vary with height. *(If an external webcam must be used instead, assign a distinct `camera_setup_id`, e.g., `CAM_EXT_EYE_01`, and explicitly treat hardware change as an unavoidable confound.)*
- **Condition & Duration:** `pilot_stage="stage_a_technical"`, `capture_condition="neutral_natural_blink"`, `target_duration_sec=30.0`.
- **Privacy:** `record_raw_video=False` (`Derived Only`), `local_only=True`.
- **Instructions & Framing:** Read verbatim `PARTICIPANT_INSTRUCTIONS` (`neutral_natural_blink`: upright posture, steady relaxed neutral face, mouth gently closed/relaxed, natural blinking without speaking or squinting). Verify stable face lock in UI live preview **before** clicking **Start Pilot Recording**.
- **Distance & Lighting:** Keep participant-to-lens distance (`~50–70 cm` / arm's length) and `lighting_condition="even_daylight"` matched closely to `S001__R001`.

#### Variable Intentionally Changed
- **Camera Elevation / Angle:** Raise camera from low laptop resting angle (`laptop_low`) to straight horizontal eye-level (`camera_position_tag="eye_level"` — `External Webcam (Eye Level)` UI dropdown, with accurate `setup_notes`, e.g., `"CAM_LAPTOP_01 raised on stand to eye level"` without PII).

#### Unavoidable Differences to Log (`setup_notes` + Operator Log)
- Timestamp / elapsed minutes since `P003__S001__R001` (or separate day/session if Option B).
- Slight head-tilt adjustment by participant looking horizontally vs looking downward at a low laptop screen.
- Subtle illumination/background shift caused by tilting the webcam frame upward toward eye level.
- Exact camera height/distance notes (non-PII, e.g., `"webcam elevated ~20 cm, ~60 cm distance, same window daylight"`).

#### Conditional Extension to `P001` and `P002`
Extend the identical `eye_level` vs `laptop_low` paired comparison to **`P001`** (`P001__S002__R001` `laptop_low` + `P001__S002__R002` `eye_level`, or `P001__S001__R002` if same sitting) and **`P002`** (`P002__S002__R001` `laptop_low` + `P002__S002__R002` `eye_level`) **ONLY IF** the `P003` comparison is informative (e.g., `eye_level` either substantially alters `pose_valid_pct` / continuous pose dropout duration / `mar` & `ear` distributions OR confirms `pose_valid=False` persists equally at eye level, showing setup-independent behavior worth replicating across `N=3`).

---

## 4. Part B — Separate `S002` Repeat-Session Protocol (Same Setup Repeatability)

### Purpose
Quantify baseline test-retest stability across independent recording sessions (`S001` vs `S002`) under the **same hardware geometry** (`CAM_LAPTOP_01`, `laptop_low`), separated from height manipulation.

### Proposed Recording IDs & Schedule
- **`P001__S002__R001`** (`CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `none`, `30s`, `neutral_natural_blink`, Raw Video `OFF`)
- **`P002__S002__R001`** (`CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `none`, `30s`, `neutral_natural_blink`, Raw Video `OFF`)
- **`P003__S002__R001`** (`CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `none`, `30s`, `neutral_natural_blink`, Raw Video `OFF`)

*(If extending `eye_level` in the same return visit, capture **`R002` = `eye_level`** immediately AFTER completing the clean **`R001` = `laptop_low`** repeat baseline so neither interferes with `S001__R001 -> S002__R001` parity.)*

### Protocol Controls for `S002`
- Conduct `S002` after full re-seating / separate session break (minimum ~30 min or separate day/time block; record approximate inter-session gap in non-PII `setup_notes`).
- Replicate `S001` hardware (`CAM_LAPTOP_01`, `laptop_low`, `640x480`), `even_daylight`, `glasses_worn="none"`, and neutral instructions; confirm live face tracking prior to pressing Start to avoid startup dropouts like `P001`'s `0–6.17s` gap.

### Handling Participant-Level Independence
- **Corpus `N` Never Inflates:** `PilotStorage` nests `S002` under each existing `participants/<P>/sessions/S002/`, so `analyze_pilot_corpus()` keeps `independent_participant_count = 3` and increments `repeat_recordings_count` cleanly (`repeat_sessions_treated_as_independent = false`).
- **Paired Within-Participant Comparison Only:** Do **not** pool `S001` and `S002` rows as independent samples (`N=6`). Compute within-participant paired deltas `(S002__R001 - S001__R001)` per participant for `P001`, `P002`, and `P003`, and inspect `pilot_manifest.csv` stratified by `camera_position_tag` rather than relying on unstratified pooled averages.

---

## 5. Required Descriptive Metrics & Comparison Matrix

Every paired comparison (`S001` vs `S002` same-setup, and `laptop_low` vs `eye_level` height pairs) will inspect and tabulate all 10 categories below **strictly descriptively** (zero clinical, fatigue, or threshold-tuning claims):

| Category | Exact Metrics Compared (`quality_report.json`, `measurements.csv`, `metadata.json`) |
| :--- | :--- |
| **1. Face Coverage** | `face_tracking_coverage_pct`, `face_detected_count / total_observations`, `no_face` count, `max_continuous_missing_face_ms`. |
| **2. Complete Validity** | `valid_measurement_count`, `valid_measurement_pct`, overall `measurement_valid` yield (`290/417` vs new). |
| **3. Feature-Level Validity** | `eye_valid_count` (%), `mouth_valid_count` (%), **`pose_valid_count` (`pose_valid_pct`)** to verify whether failures isolate to 6-point pose estimation or affect eye/mouth landmarks. |
| **4. Tracking Quality Classes** | Breakdown of `tracking_quality` across `good`, `partial_landmarks`, `no_face`, `multi_face_warning`, `multi_face_partial`. |
| **5. Consecutive Pose Dropout** | `max_continuous_invalid_measurement_ms`, plus distribution of consecutive `pose_valid=False` burst lengths (`frames` & `ms`) and segment timing (`0–5s` .. `25–30s`). |
| **6. Timing & Frame Gaps** | `valid_timestamp_count`, `timestamp_anomalies_total` (`duplicate`, `non_monotonic`, `invalid`), `effective_fps`, `frame_gap_ms` (mean, median, IQR, max), `gaps_over_200ms`/`500ms`/`1500ms`, `observed_duration_sec`. |
| **7. EAR & MAR Distributions** | `ear` & `mar`: `mean`, `std`, `median`, `IQR`, `scaled_mad`, `relative_iqr`, `p10–p90`, bilateral `left_ear`/`right_ear` asymmetry, share `<0.18` EAR / `>0.15` MAR *(purely geometric signal telemetry; never drowsiness evidence)*. |
| **8. Pose Distribution & Stability** | `pitch`, `yaw`, `roll` median/IQR/min–max, `pose_summary.max_pose_iqr_deg`, `max_pose_std_deg`, inter-frame `pose_max_deg` deltas, and any extreme/solvePnP-flip frames. |
| **9. Calibration Observer Reference** | Read-only unchanged `NeutralCalibrator`: `state` (`ACCEPTED`/`REJECTED`), `acceptance_ratio`, `failed_checks`, `outlier_rejected_count`, and itemized `rejection_counts` (especially `"Incomplete facial measurements"` vs `"Eyes closed..."` / `"Mouth open..."`). |
| **10. Privacy & Storage Hygiene** | Verify `raw_video_recording_enabled=false`, `consent_confirmed=false`, `local_only=true`, `cloud_upload=false`, `raw_video_present=False`, `0` `.avi`/`.mp4` files, and `analyze_pilot_corpus` `repeat_sessions_treated_as_independent=false`. |

---

## 6. Risks, Limitations & Confounds

1. **Confounding Sensor Swap if Changing Webcam:** Using an external USB webcam for `eye_level` instead of elevating `CAM_LAPTOP_01` swaps resolution/FOV/exposure/optics alongside height. Raising `CAM_LAPTOP_01` avoids sensor confounds unless height-adapter physical limits require an external camera (in which case tag a separate `camera_setup_id`).
2. **Gaze Direction Shift When Moving Camera:** Raising the camera changes where the participant looks relative to the screen center (looking up at lens vs downward at screen), which can naturally alter upper-eyelid aperture (`EAR`) and pitch even in the same person. Record gaze target consistently (e.g., lens vs screen center).
3. **Practice / Instruction Learning Effect:** After `S001`, returning volunteers (`P002`, `P003`) may be more aware of avoiding talking or large movements (`MAR > 0.15`), potentially improving `S002` independently of camera height. Testing paired `S002__R001` (`laptop_low`) + `S002__R002` (`eye_level`) mitigates learning confounds for height comparisons.
4. **Small Sample Size (`N=3`):** Results apply strictly to instrumentation characterization (`CAM_LAPTOP_01` vs `eye_level` technical behavior on these 3 subjects) and cannot validate calibration thresholds or generalize across populations.
5. **Dual Role of `S002` vs `R002` in `pilot_summary.json`:** Unstratified `within_participant_ear_median_spread` in `pilot_summary.json` mixes heights unless inspected per setup in `pilot_manifest.csv`.

---

## 7. Explicit Readiness Gates

| Gate | Requirement to Advance | Current Decision |
| :--- | :--- | :--- |
| **Gate 0 — Stage 0 Formal Ledger Closure** | Account for remaining Stage 0 operator failure-mode checks (`0.4` duplicate `409`, `0.5` early stop, `0.6` occlusion gap, `0.7` raw-video opt-in/delete, `0.8` CLI camera error/`analyze.py`) under reserved ID `P000` in `desk_validation_results.md`. | **`PENDING`** |
| **Gate A1 — Minimal Camera-Height Diagnostic (`P003`)** | Execute `P003` `eye_level` vs `laptop_low` paired comparison (`P003__S001__R002` same sitting OR paired `P003__S002__R001` + `P003__S002__R002`), preserve `P003__S001__R001` untouched, inspect telemetry diff. | **`READY TO EXECUTE (NEXT)`** |
| **Gate A2 — Stage A Technical Completion Review** | Complete Gate 0 checks, review diagnostic height findings across `P003` (and `P001`–`P002` if informative), confirm `S002` same-setup repeatability, confirm whether `pose_valid=False` dropout cause and `MAR`/framing guidance are resolved without modifying thresholds prematurely. | **`NOT MET / IN PROGRESS`** |
| **Gate B — Stage B Main Pilot (`25–30+` Subjects)** | Explicitly requires Gate A2 sign-off and operator acknowledgment. | **`HOLD / NOT AUTHORIZED`** |

---

## 8. Smallest Useful Next Experiment (Recommendation)

Execute **one single-participant, minimal-burden `P003` camera-height diagnostic** before modifying any software, scheduling all participants for `S002`, or changing Stage A/Stage B decisions:

- **If `P003` is still in the same current sitting right now:** Collect **1 recording — `P003__S001__R002`** (`CAM_LAPTOP_01`, physically raised on a stand to `eye_level`, same lighting/distance/condition `neutral_natural_blink`, `30s`, Raw Video `OFF`, face verified stable before Start).
- **If `P003` has left and returns later as `S002`:** Collect **2 paired back-to-back recordings — `P003__S002__R001` (`laptop_low`) followed immediately by `P003__S002__R002` (`eye_level`)** using the same `CAM_LAPTOP_01` laptop raised on a stand for `R002`.

**Why this is the smallest useful next step:** It isolates camera height on the exact participant who exhibited `100%` face detection paired with `30.46%` `pose_valid=False` failure (`P003`), using the identical webcam sensor and keeping `P001`, `P002`, and `P003__S001__R001` completely untouched. If `eye_level` meaningfully changes `pose_valid_pct` (or leaves it unchanged), that single comparison immediately determines whether extending `eye_level` + `S002` repeat tests to `P001` and `P002` is worthwhile.
