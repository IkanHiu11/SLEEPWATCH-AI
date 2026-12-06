# Phase 4.1.10 — Stage 0 Desk Validation Protocol

**Status:** READY FOR OPERATOR EXECUTION  
**Scope:** Hardware, local browser UI, MediaPipe runtime, and failure-recovery validation using the operator's own webcam before any Stage A participant enrollment (`P001`+).  
**Approved Target Directory:** `outputs/calibration_pilot/` (use reserved anonymous operator ID `P000` ONLY so desk validation records stay distinguishable from future Stage A participants `P001`–`P005`).

---

## 1. Safety & Privacy Guardrails Before Launching

1. **Loopback Binding Only:** Launch the web UI with the default `--host 127.0.0.1` binding (default port `8055`). Never override `--host` to `0.0.0.0` or a LAN IP during desk validation or participant sessions.
2. **Raw Video Default OFF:** Confirm the **Record Raw Video** checkbox in the local UI is **unchecked** by default, and keep `--record-raw-video` disabled except during the explicit opt-in/deletion check (Test Case `0.6`).
3. **Reserved Desk Validation Identifier:** Use **`P000`** strictly for operator desk validation (`S001`, `S002`, `R001`...). Reserve `P001` through `P005` strictly for Stage A after Stage 0 passes review.
4. **No Production Side Effects:** Never modify `src/sleepwatch/`, `models/`, `data/`, or existing `outputs/ml/` artifacts during desk testing.

---

## 2. Pre-Flight Terminal Commands (Windows PowerShell)

Run these commands from the repository root (`SLEEPWATCHAI/`) before opening the webcam UI:

```powershell
# 1. Verify UI readiness (local directory + model/dependencies) without starting the server
.\.venv\Scripts\python.exe scripts\calibration_pilot\run_pilot_ui.py --check-only --pilot-dir outputs\calibration_pilot

# 2. Verify CLI acquisition ID validator and privacy defaults without opening the webcam
.\.venv\Scripts\python.exe scripts\calibration_pilot\acquire.py --check-only --participant-id P000 --session-id S001 --recording-id R001 --pilot-dir outputs\calibration_pilot
```

Both commands must exit with code `0` and print `PASSED`.

---

## 3. Physical Desk Validation Test Matrix

Launch the local acquisition server in a dedicated PowerShell terminal (outside any restricted sandbox so the browser and webcam hardware are accessible):

```powershell
.\.venv\Scripts\python.exe scripts\calibration_pilot\run_pilot_ui.py --host 127.0.0.1 --port 8055 --pilot-dir outputs\calibration_pilot
```

Open `http://127.0.0.1:8055` in Chrome or Edge on the same machine, then execute Cases `0.1`–`0.8` in sequence and log exact observations in `outputs/ml/phase4_10_stage_a/desk_validation_results.md`.

### Case 0.1 — Local Loopback UI & Zero External Network Verification
- **Steps:**
  1. Open `http://127.0.0.1:8055` with browser DevTools (`Network` tab) open.
  2. Reload the page and inspect all network requests.
  3. Inspect the Raw Video and Consent controls.
- **Expected Pass Criteria:**
  - Page renders cleanly using only local `127.0.0.1:8055` routes (`/`, `/static/*`, `/api/*`).
  - Zero external CDN, analytics, font, or telemetry requests appear.
  - Raw video opt-in checkbox starts **unchecked**.

### Case 0.2 — Unconsented Raw Video Guard & Invalid ID Rejection
- **Steps:**
  1. Enter `P000` / `S001` / `R001`, check **Record Raw Video**, leave **Consent Confirmed** unchecked, and click Start.
  2. Test entering a non-conforming ID or name string (e.g., `alice` or `P1`).
- **Expected Pass Criteria:**
  - Capture refuses to start (HTTP `400` / validation error shown); no files are created on disk.
  - Uncheck **Record Raw Video** before proceeding to Case `0.3`.

### Case 0.3 — Standard 30-Second Neutral Baseline Webcam Capture (`neutral_natural_blink`)
- **Steps:**
  1. Set IDs: Participant `P000`, Session `S001`, Recording `R001`.
  2. Set Setup ID `CAM_DESK_01`, Position `eye_level`, Lighting tag (e.g., `indoor_ambient`), Glasses tag (`none` / `standard` / `anti_reflective`), Condition `neutral_natural_blink`, Stage `stage_a_technical`, Duration `30`.
  3. Keep Raw Video **unchecked** and start capture while looking neutrally at the webcam with natural blinking.
  4. Allow capture to finish the full 30 seconds automatically.
- **Expected Pass Criteria:**
  - Webcam stream opens smoothly with visible landmark overlay/status updates and responsive progress display.
  - Capture completes cleanly and saves `outputs/calibration_pilot/participants/P000/sessions/S001/recordings/R001/`.
  - `measurements.csv` and `metadata.json` exist; **no** raw `.avi` video file is created.
  - Webcam hardware indicator light turns off promptly when capture ends, and **Suggest Next IDs** advances to `R002` cleanly.

### Case 0.4 — Duplicate Recording ID Guard (Non-Overwriting Safety)
- **Steps:**
  1. Manually set the form IDs back to `P000` / `S001` / `R001` (already recorded in Case `0.3`) and click Start.
- **Expected Pass Criteria:**
  - Server rejects the request (`409 Conflict` / duplicate ID error) before opening camera capture.
  - Existing `R001` timestamps and files remain unmodified on disk.

### Case 0.5 — Early Stop Recovery & Partial Data Preservation
- **Steps:**
  1. Set IDs to `P000` / `S001` / `R002` (duration `30`s, Raw Video **unchecked**).
  2. Start capture and click **Stop** manually after ~8–10 seconds.
- **Expected Pass Criteria:**
  - Capture halts promptly, releases the webcam LED/handle cleanly, and leaves the UI idle.
  - Partial observations (~8–10s worth) and `metadata.json` with an explicit early-stop status are preserved under `R002/`.

### Case 0.6 — Missing-Face / Occlusion Gap Behavior & Recovery
- **Steps:**
  1. Set IDs to `P000` / `S001` / `R003` (duration `30`s, Condition `neutral_natural_blink` or `other_control`).
  2. Look at the camera for ~10s, cover the lens or step fully out of frame for ~5s, then return to frame for the remainder of the 30s.
- **Expected Pass Criteria:**
  - Capture does not crash during lost-face frames and resumes tracking when the face returns.
  - Inspection of `R003/measurements.csv` shows missing-face frames preserve blank/null measurement cells rather than silent `0.0` fabrication, and missing-face gap metrics appear accurately in analysis.

### Case 0.7 — Raw Video Opt-In With Explicit Consent & Deletion Verification
- **Steps:**
  1. Set IDs to `P000` / `S001` / `R004` (duration `10`–`15`s).
  2. Check BOTH **Record Raw Video** and **Consent Confirmed**, then complete capture.
  3. Verify the local `.avi` file exists under `R004/`, then trigger **Delete Raw Video** in the UI (`/api/raw_video/delete`).
- **Expected Pass Criteria:**
  - `.avi` raw video is written locally only when both flags are checked.
  - Raw video deletion removes the `.avi` file cleanly while preserving `measurements.csv` and `metadata.json` (with deletion/absence reflected in metadata).

### Case 0.8 — Multi-Setup / Repeat Session & CLI Quality Analysis (`analyze.py`)
- **Steps:**
  1. Capture one second-session / second-angle recording: `P000` / `S002` / `R001`, Position `laptop_low`, Duration `30`s, Raw Video **unchecked**.
  2. Also verify camera-unavailable handling from CLI:
     ```powershell
     .\.venv\Scripts\python.exe scripts\calibration_pilot\acquire.py --participant-id P000 --session-id S002 --recording-id R002 --camera-index 99 --pilot-dir outputs\calibration_pilot
     ```
     *(Operator note: After an immediate `503` device-open failure via the HTTP UI, note that `web/app.js` keeps the failed `recordingId` in the input box — use **Suggest Next IDs** or increment the recording ID before retrying.)*
  3. Run the standalone quality analysis script across all desk recordings:
     ```powershell
     .\.venv\Scripts\python.exe scripts\calibration_pilot\analyze.py --pilot-dir outputs\calibration_pilot --reanalyze-all
     ```
- **Expected Pass Criteria:**
  - Camera failure test fails gracefully without hanging camera resources.
  - `analyze.py --reanalyze-all` completes with exit code `0`, generates per-recording exploratory quality reports and a corpus summary under `outputs/calibration_pilot/`, and confirms `repeat_sessions_treated_as_independent` is `false` (multi-session `P000` recordings `S001` + `S002` collapsed under 1 participant).

---

## 4. Stage 0 Exit Gate

Stage A participant recruitment and data collection (`P001`–`P005`) may begin **only after**:
1. All applicable test cases (`0.1`–`0.8`) are logged in `outputs/ml/phase4_10_stage_a/desk_validation_results.md` with observed **PASS** results and zero unresolved blocking failures.
2. Observed effective FPS, frame-drop rate, timestamp anomaly counts, and missing-face behavior under real hardware are documented honestly in `desk_validation_results.md`.
3. A clear separation note records what `P000` desk artifacts exist (or whether `P000` was archived/excluded from Stage A participant tallies).
