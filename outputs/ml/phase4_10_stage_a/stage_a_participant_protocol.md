# Phase 4.1.10 — Stage A Participant Technical Pilot Protocol

**Gating Prerequisite:** **`BLOCKED / NOT AUTHORIZED UNTIL STAGE 0 PASSES`**  
Do **NOT** recruit, brief, or record any Stage A volunteer (`P001`+) until `outputs/ml/phase4_10_stage_a/desk_validation_results.md` records verified `PASS` results across physical desk validation cases `0.1`–`0.8` and Stage 0 review is approved.

---

## 1. Objective & Scientific Scope

Stage A is a **small technical instrumentation pilot**, NOT a clinical trial, threshold-tuning study, or ML validation study:
- **Target Sample:** `3–5` consenting adult volunteers (`P001`–`P005`) tested under real indoor lighting, varied eyewear (`none`, `standard`, `anti_reflective`), and realistic desktop/laptop webcam geometries.
- **Goal:** Quantify real-world frame timing, face/landmark availability, missing-face gaps, intra-session stability, and cross-session/setup repeatability (`S001` vs `S002`) using the isolated Phase 4.1.9 acquisition toolkit.
- **Stage Identifier:** Always tag captures with `--stage stage_a_technical` (or select `stage_a_technical` in the UI). Do NOT use `stage_b_main` during Stage A (`stage_b_main` remains `PENDING_STAGE_A_REVIEW`).

---

## 2. Privacy, Consent, and Anonymity Rules

1. **Strict Loopback Execution:** Start the local web UI exclusively on `127.0.0.1:8055`:
   ```powershell
   .\.venv\Scripts\python.exe scripts\calibration_pilot\run_pilot_ui.py --host 127.0.0.1 --port 8055 --pilot-dir outputs\calibration_pilot
   ```
2. **Anonymous IDs Only:** Assign sequential codes matching `_PARTICIPANT_ID_RE`, `_SESSION_ID_RE`, and `_RECORDING_ID_RE`:
   - Participant IDs: `P001`, `P002`, `P003`, `P004`, `P005` (`P000` is reserved exclusively for Stage 0 operator desk checks).
   - Session IDs: `S001` (primary setup), `S002` (repeat session / second camera position or lighting condition).
   - Recording IDs: `R001`, `R002`, `R003`, ... (non-overwriting; let **Suggest Next IDs** auto-advance after each capture).
   - **Never** embed names, initials, emails, dates of birth, or other PII in IDs, setup tags, lighting descriptions, or filenames.
3. **Consent Records Stored Externally:** Keep any signed consent forms strictly offline outside the repository root (`SLEEPWATCHAI/`).
4. **Raw Video Default OFF:** Leave `record_raw_video` unchecked (`False`). Raw video capture (`MJPG` `.avi`) may be enabled ONLY if a specific Stage A participant gives explicit separate consent for local troubleshooting video AND is deleted immediately via `/api/raw_video/delete` once troubleshooting inspection is complete.
5. **Zero External Network Transmission:** `PilotPrivacyConfig` enforces `local_only=True` and `cloud_upload=False`. Do not upload `outputs/calibration_pilot/` telemetry to GitHub or external cloud storage.

---

## 3. Recording Matrix Per Participant

Every Stage A volunteer completes the core neutral protocol cleanly, with optional repeat/stress conditions when feasible:

### Core Baseline Recordings (Required per Participant)
1. **Primary Neutral Baseline (`S001 / R001`)**
   - **Condition:** `neutral_natural_blink`
   - **Duration:** `30` seconds (`DEFAULT_PILOT_DURATION_SEC = 30.0`)
   - **Camera Setup:** `eye_level` (or participant's natural primary webcam position tagged accurately via `--camera-position` and `--camera-setup-id`)
   - **Participant Guidance:** Sit comfortably upright at normal screen distance facing the camera neutrally, keeping head steady while blinking naturally without speaking.
2. **Secondary Repeat / Angle Check (`S002 / R001`, Same Day or Follow-Up Session)**
   - **Condition:** `neutral_natural_blink`
   - **Duration:** `30` seconds
   - **Setup Variation:** Vary either session timing (re-seated repeat session at `eye_level`) or camera geometry (`laptop_low` or `off_axis`) and tag `--camera-position`, `--lighting`, and `--glasses` accurately so repeatability can separate posture/setup variance from participant baseline variation.

### Optional Technical Edge-Case Recordings (Labeled Explicitly Non-Baseline)
When assessing instrumentation robustness (only with comfortable participants):
- `neutral_suppressed_blink_control` (short controlled blink-suppression sanity reference; never used as natural baseline)
- `stress_eyes_closed` (intentional eye-closure response verification)
- `stress_speaking` (mouth/EAR motion cross-talk check)
- `stress_head_movement` (yaw/pitch/roll landmark dropout boundary check)

*Always keep condition tags exact in UI/CLI so exploratory analysis never conflates stress trials with `neutral_natural_blink` baseline trials.*

---

## 4. Operator Session Checklist

### Before Participant Arrives (Gate Check)
- [ ] Confirm `desk_validation_results.md` is marked `PASSED`.
- [ ] Run pre-flight check:
  `.\.venv\Scripts\python.exe scripts\calibration_pilot\run_pilot_ui.py --check-only --pilot-dir outputs\calibration_pilot`
- [ ] Confirm `P000` desk test data (if kept in `outputs/calibration_pilot/`) is cleanly isolated from `P001`+ participant folders (or moved to a separate desk archive before participant intake).

### During Each Recording
- [ ] Verify anonymous Participant/Session/Recording IDs (`P001+`) and confirm lighting/position/glasses tags match physical setup.
- [ ] Verify **Record Raw Video** is unchecked unless separate explicit consent is active.
- [ ] Instruct participant per neutral posture wording (`PARTICIPANT_INSTRUCTIONS`) before clicking Start.
- [ ] Monitor live frame rate and landmark overlay without coaching unnatural eye staring during `neutral_natural_blink`.
- [ ] Wait for clean auto-completion (or use Stop immediately if the participant feels uncomfortable or wishes to pause).

### After Each Participant Session
- [ ] Confirm `Suggest Next IDs` advances cleanly and all intended CSV/JSON outputs exist under `outputs/calibration_pilot/participants/<P>/sessions/<S>/recordings/<R>/`.
- [ ] If any opt-in raw `.avi` was captured for technical debugging, review immediately and delete via UI **Delete Raw Video** (`/api/raw_video/delete`).
- [ ] After all Stage A sessions finish, run:
  ```powershell
  .\.venv\Scripts\python.exe scripts\calibration_pilot\analyze.py --pilot-dir outputs\calibration_pilot --reanalyze-all
  ```
- [ ] Review per-recording quality and corpus repeatability reports before clearing Stage B (`PENDING_STAGE_A_REVIEW`).
