# Phase 4.1.10 — `P004__S002__R001` Quality Audit & ID Selection Investigation

**Audit Mode:** Strictly read-only inspection of `P004__S002__R001` (`outputs/calibration_pilot/participants/P004/sessions/S002/recordings/R001/`) and corpus summary files (`outputs/calibration_pilot/`).  
**Preservation Status:** `P004` was **not** renamed, moved, or deleted; zero edits to source code, thresholds, calibration criteria, `P001`–`P004` data, or ML artifacts; **Stage B remains `HOLD / NOT AUTHORIZED`**.

---

## 1. Inspected Artifacts & Privacy Verification (`P004__S002__R001`)

- **Recording Bundle Files Inspected (`outputs/calibration_pilot/participants/P004/sessions/S002/recordings/R001/`):**
  - `measurements.csv` (`63,672` bytes; SHA-256 `913A9A1FDFDB1C58B15A3647ADFB634B47A203240975FD55CE7B2C205DD6F9A1`)
  - `metadata.json` (`3,240` bytes; SHA-256 `4DCDB7D7B5C201D89ACECFE150F1A62D19C543826F2C69A3086346690380153C`)
  - `quality_report.json` (`13,231` bytes; SHA-256 `849E06D8F88207C42E645F378C5A0968ADB669A822FD717B504A454057058905`)
  - `quality_report.md` (`3,118` bytes; SHA-256 `01F6AFC413AEE303347F5A0F97B2EAB7F165AF217C273273811D70088B231F6C`)
- **Corpus Summary Files Inspected (`outputs/calibration_pilot/`):**
  - `pilot_manifest.csv` (`1,914` bytes; SHA-256 `1CB0CEECF6148263CB1E37B297E89832DB52BCFE42569990E12F666C1DDB0409`)
  - `pilot_summary.json` (`4,805` bytes; SHA-256 `ABC66F4928ABEC0D0B1E9FA9ED20EBF1946F1CCAB92402821898B093D28C55E3`)
  - `pilot_summary.md` (`1,397` bytes; SHA-256 `E11EDBD11C818A72B4E01594E42E851B78C923669D0008E2D29499FD2F8AAD06`)
- **Privacy & Raw Video Check:** `metadata.json` records `raw_video_recording_enabled=false`, `consent_confirmed=false`, `raw_video_filename=null`, `raw_video_deleted_utc=null`, `local_only=true`, `cloud_upload=false`, `thresholds_modified=false`, `clinically_validated=false`. Recursive file listing confirms zero `.avi` or `.mp4` files anywhere under `outputs/calibration_pilot/`, and `pilot_manifest.csv` sets `raw_video_present=False` (`Derived Only`).

---

## 2. `P004__S002__R001` Technical Quality Measurements

- **Capture Profile:** `recording_uuid="cc4a61283b5a4007ad05684022cb13cc"`, captured `2026-12-06T04:40:05.620727+00:00` to `04:40:36.741856+00:00` (`11:40:05`–`11:40:36` local), `pilot_stage="stage_a_technical"`, `capture_condition="neutral_natural_blink"`, `camera_setup_id="CAM_LAPTOP_01"`, `camera_position_tag="laptop_low"`, `lighting_condition="even_daylight"`, `glasses_worn="none"`, `640x480`, `capture_status="completed_with_warnings"`.
- **Duration, Timestamps & Cadence:**
  - `observed_duration_sec = 30.016s` (`target = 30.0s`), `total_observations = 408`, `effective_fps = 13.559`.
  - `valid_timestamp_count = 408 / 408` (`timestamp_source="monotonic_clock_ms"`, `duplicate=0`, `non_monotonic=0`, `invalid=0`).
  - Frame gap distribution: mean `73.75 ms`, std `11.75 ms`, median `78.0 ms`, IQR `15.0 ms`, min `31.0 ms`, max `110.0 ms`, `0` gaps `> 200 ms`.
- **Coverage & Landmark Component Breakdown:**
  - `face_detected_count = 374 / 408` (**`91.67%`** face coverage; `multi_face_count = 0`).
  - `valid_measurement_count = 374 / 408` (**`91.67%`** valid coverage).
  - `eye_valid_count = 374`, `mouth_valid_count = 374`, **`pose_valid_count = 374`** (**`100.0%` of face-detected frames achieved complete eye+mouth+pose validity**, i.e., `0` `partial_landmarks` frames vs `34` `no_face` frames).
- **Explanation of the `2,172 ms` Continuous Missing-Face Dropout:**
  - `measurements.csv` locates all `34` missing-face frames (`tracking_quality="no_face"`, empty `ear`/`mar`/`pitch`/`yaw`/`roll`) strictly within the **first `2.36s` of the recording** (`0–5s` segment):
    1. Rows `0..32` (`elapsed_ms = 0` to `2,094 ms`; first face-detected frame at `idx 33`, `elapsed_ms = 2,172 ms`): **`33` consecutive `no_face` frames spanning `2,172 ms` continuous dropout**.
    2. Row `34` (`elapsed_ms = 2,281 ms` -> `idx 35`, `2,359 ms`): **1 single trailing `no_face` frame (`78 ms`)**.
  - Across rows `35..407` (`2,359 ms` to `30,016 ms`), `P004` achieved **`100.0%` (`373 / 373` consecutive `good` frames with `0` missing faces and `0` pose failures)** over the remaining `~27.66` seconds.
  - Because `2,172 ms > 1,500 ms` (`DEFAULT_PILOT_CONTINUOUS_DROPOUT_FLAG_MS`), `analyzer.py:614-617` raised `"Continuous missing-face dropout of 2172 ms exceeds 1500 ms."`, upgrading status to `completed_with_warnings` (`capture.py:292`).
- **EAR, MAR & Pose Distributions (`n = 374` valid frames; exploratory telemetry only):**
  - `ear`: `median = 0.337146`, `mean = 0.326185`, `std = 0.054718`, `IQR = 0.049943`, `scaled_mad = 0.035513`, `relative_iqr = 0.14814`, `p10 = 0.271429 .. p90 = 0.382056`, `min = 0.100866`, `max = 0.439203`. Bilateral symmetry is tight (`left_ear` median `0.334443`, `right_ear` median `0.33683`, `bilateral_asymmetry_abs` median `0.010384`). Low EAR (`< 0.18` on `14` frames, `< 0.20` on `17` frames) aligns with brief multi-frame blink dips (`19` downward `3.5x MAD` outlier frames).
  - `mar`: `median = 0.010853`, `mean = 0.012372`, `std = 0.007182`, `IQR = 0.004158`, `p10 = 0.007067 .. p90 = 0.016867`, `max = 0.067841` (`0` frames `> 0.15`; stable closed mouth).
  - `pose` (`374/374` available): `pitch` median `-3.24°` (`IQR 2.62°`, `-8.85°..12.38°`); `yaw` median `-0.93°` (`IQR 5.27°`, `-9.17°..13.34°`); `roll` median `-7.64°` (`IQR 2.25°`, `-19.95°..4.04°`); `max_pose_iqr_deg = 5.26833°` (`5–10s` segment `13.68°` settling, then `0.87°–5.97°` across `10–30s`).
- **Unchanged Read-Only `NeutralCalibrator` Diagnostic:** **`ACCEPTED`** (`272` accepted neutral samples, `acceptance_ratio = 0.6667`, `98` frame-rejected [`40` Blink transition, `34` No face, `14` Eyes closed, `9` Head moving, `1` Unstable mouth], `38` outliers trimmed, `max_pose_iqr_deg = 4.5567°`, `candidate_baseline_median_ear = 0.341422`).

---

## 3. Participant Independence & `S002` Metadata Validity Assessment

1. **System / Schema Representation:**
   - Structurally, `P004` (`^P[0-9]{3,4}$`), `S002` (`^S[0-9]{3,4}$`), and `R001` (`^R[0-9]{3,4}$`) are valid identifiers in `models.py` and `PilotStorage`.
   - `pilot_summary.json` currently reports `independent_participant_count = 4`, `total_recordings = 4`, `repeat_recordings_count = 0`, `corrupted_recording_dirs = 0`, and `repeat_sessions_treated_as_independent = false`.
   - Having `S002` as the sole session directory under `P004` (`P004/sessions/S002/recordings/R001`) is **technically valid** to the storage/analyzer code (`unique_sessions_count = 1`), though inconsistent with normal `S001`-first session numbering for a new participant.
2. **Methodological Independence Caveat (Observed Mis-Assigned Target Risk):**
   - Your prompt notes that **`P001/S002/R001` was intended** for a repeat-session capture of `P001`.
   - Telemetry alone (`P001` EAR median `0.3922`, `pitch +9.43°, yaw +8.31°, roll +5.88°` vs `P004` EAR median `0.3371`, `pitch -3.24°, yaw -0.93°, roll -7.64°`, which differ in posture and aperture) **cannot verify** human identity without external offline participant records.
   - **Critical governance rule:** If `P004__S002__R001` was physically recorded with participant `P001`, then `P004` is **not genuinely independent of `P001`** at the biological/cohort level even though the analyzer counts `4` participant IDs — and Stage A still has **`0` linked intra-participant repeat recordings (`repeat_recordings_count = 0`)**. Conversely, if a distinct 4th volunteer sat for `P004__S002__R001`, then `P004` is genuinely independent (`N=4`) and only its session label (`S002` instead of `S001`) is non-standard. **Do not rename, move, or delete `P004`.**

---

## 4. UI ID Selection Code Investigation (`P004__S002__R001` vs Intended `P001__S002__R001`)

Inspection of `scripts/calibration_pilot/web/app.js`, `server.py`, and `outputs/calibration_pilot/`:
- **No Request/Click Logs Exist on Disk:** A recursive check of `outputs/calibration_pilot/` found **zero** `.log` / `.txt` HTTP audit files, and `server.py` does not persist UI interaction histories or form-edit sequences. Therefore, **we cannot determine from logs what exact clicks or typing sequence the operator performed**.
- **What Code Behavior Strictly Establishes:**
  1. **Page Initialization (`app.js:261-265`) & `Suggest Next IDs` Button (`app.js:65`) Both Default `Participant ID` to `P004`:**
     - Both `init()` on load and clicking **Suggest Next IDs** call `suggestIds(false)` -> `GET /api/suggest_ids` without query parameters.
     - In `server.py:143-162`, when no `participant_id` parameter is passed, `next_pid = service.storage.next_participant_id()` resolves to **`"P004"`** (because `P001`, `P002`, and `P003` already exist), and `app.js:55-59` overwrites `$("participantId").value = "P004"`, `$("sessionId").value = "S001"`, and `$("recordingId").value = "R001"`.
     - Notice also that earlier during your session, `quality_report.json` / `quality_report.md` of `P001`, `P002`, and `P003` were refreshed at `11:38:43` (`Re-Run Exploratory Analysis` -> `POST /api/analyze`, `app.js:117-127`, which does NOT alter ID fields), while `init()` on a fresh/reloaded browser page would always pre-populate `P004 / S001 / R001`.
  2. **`/api/suggest_ids` Could NOT Have Produced `S002` for `P004`:**
     - `service.storage.next_session_id("P004")` always returns **`"S001"`** when `P004` does not yet exist.
     - Therefore, `session_id = "S002"` could not come from `/api/suggest_ids` returning `"S002"` for `P004`; the `Start Pilot Recording` payload (`POST /api/start` at `04:40:05+00:00`) received `participant_id="P004"`, `session_id="S002"`, and `recording_id="R001"` directly from the browser DOM inputs.
  3. **Exact Verdict Under Evidence Guardrail:** Logs cannot confirm whether `Participant ID` stayed at `P004` while `Session ID` was changed to `S002`, whether `Suggest Next IDs` or a page reload reset `Participant ID` to `P004` before/after editing `Session ID` / `Recording ID`, or how those DOM values entered the form before `Start Pilot Recording` was clicked.

---

## 5. Cross-Participant Descriptive Comparison (`P001`–`P004`, All `CAM_LAPTOP_01` / `laptop_low`)

| Metric | `P001__S001__R001` | `P002__S001__R001` | `P003__S001__R001` | **`P004__S002__R001`** |
| :--- | :--- | :--- | :--- | :--- |
| **Status** | `completed_with_warnings` | `completed` | `completed` | **`completed_with_warnings`** |
| **Duration / FPS** | `30.015s` / `13.86 fps` | `30.047s` / `13.745 fps` | `30.016s` / `13.859 fps` | **`30.016s` / `13.559 fps`** |
| **Timestamp Anomalies** | `0` | `0` | `0` | **`0`** |
| **Face Coverage % (`no_face`)** | `76.26%` (`99`) | `97.10%` (`12`) | `100.00%` (`0`) | **`91.67%` (`34`)** |
| **Max Missing-Face Gap (ms)** | `6,171 ms` (`0–6.17s`) | `328 ms` | `0 ms` | **`2,172 ms` (`0–2.17s`)** |
| **Valid Measurement %** | `65.71%` (`274/417`) | `89.37%` (`370/414`) | `69.54%` (`290/417`) | **`91.67%` (`374/408`)** |
| **Partial Landmarks (`pose_valid=False`)** | `44` (`10.55%`) | `32` (`7.73%`) | `127` (`30.46%`) | **`0` (`0.00%`)** |
| **EAR Median (`IQR`, `Rel IQR`)** | `0.3922` (`0.0430`, `0.110`) | `0.3508` (`0.1346`, `0.384`) | `0.1855` (`0.1379`, `0.743`) | **`0.3371` (`0.0499`, `0.148`)** |
| **MAR Median (`Max`, `>0.15` cnt)** | `0.0060` (`0.0900`, `0`) | `0.0127` (`0.7427`, `64`) | `0.0149` (`0.4533`, `67`) | **`0.0109` (`0.0678`, `0`)** |
| **Max Pose IQR (`deg`)** | `4.18°` | `11.72°` | `5.20°` | **`5.27°`** |
| **Production `NeutralCalibrator`** | `ACCEPTED` (`59.2%`) | `REJECTED` (`39.6%`) | `REJECTED` (`15.8%`) | **`ACCEPTED` (`66.7%`)** |

- **Notable Contrast:** `P004__S002__R001` is the **only** recording so far with **`0` `pose_valid=False` frames (`374/374 = 100%` of face-detected frames valid)** and the **highest `NeutralCalibrator` acceptance ratio (`66.67%`)**, confirming `laptop_low` can achieve clean complete validity once face framing stabilizes (`2.36s` onward) and pitch stays slightly negative (`median = -3.24°`, close to eye-axis alignment) with closed relaxed mouth (`MAR max = 0.0678`).
- Like `P001` (`0–6.17s` missing), `P004`'s only quality warning came from startup `no_face` delay (`0–2.17s`) right after pressing Start.

---

## 6. Recommendation for Smallest Useful Next Experiment & Governance Status

1. **Clarify Subject Identity Offline First (Without Modifying Files):** Confirm externally whether the volunteer in `P004__S002__R001` was `P001` or a distinct 4th individual so cohort reporting accounts honestly for biological independence.
2. **Yes — Perform Genuine `P001__S002__R001` Repeat-Session Capture (Paired With Framing Check):**
   - **Why:** Even with `P004` stored on disk, `outputs/calibration_pilot/` currently has **`repeat_recordings_count = 0`** (no within-participant `S001 -> S002` baseline pair exists yet).
   - **Smallest clean next step:** If `P001` is available, capture **`P001__S002__R001`** (`CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `none`, `30s`, `neutral_natural_blink`, Raw Video `OFF`), verifying:
     1. In the UI inputs **before clicking Start**, `Participant ID (Anonymous)` explicitly says **`P001`** (do not click **Suggest Next IDs**, which would jump to **`P005`**!), `Session ID` says **`S002`**, and `Recording ID` says **`R001`**.
     2. Look at the live camera preview / `Face` tile (`Detected (1)`) **before starting** (or position face calmly first) so `0–2s`/`0–6s` startup missing-face warnings seen in `P001__S001__R001` and `P004__S002__R001` do not recur.
   - Keep the **`P003` `eye_level` diagnostic** (`P003__S002__R001` `laptop_low` + `P003__S002__R002` `eye_level`, or `P003__S001__R002` if same sitting) queued to isolate `pose_valid=False` vs camera angle.
3. **Current Gates:**
   - **Stage A:** **`IN PROGRESS`** (repeatability and `pose_valid` angle checks still pending; identity caveat on `P004` documented).
   - **Stage B:** **`HOLD / NOT AUTHORIZED`** (`PENDING_STAGE_A_REVIEW`).
