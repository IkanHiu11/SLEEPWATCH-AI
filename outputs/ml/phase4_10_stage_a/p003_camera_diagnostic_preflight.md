# Phase 4.1.10 — `P003` Camera-Position Diagnostic Preflight Review (`laptop_low` vs `eye_level`)

**Review Mode:** Strictly read-only preflight inspection based on `controlled_followup_plan.md`, `outputs/calibration_pilot/pilot_manifest.csv`, `pilot_summary.json`, and existing `P001`–`P004` bundles.  
**Operational Boundary:** Zero captures executed; zero edits to source code, thresholds, calibration criteria, or existing recordings; **Stage B remains `HOLD / NOT AUTHORIZED` (`PENDING_STAGE_A_REVIEW`)**.

---

## 1. Corpus Baseline, Uniqueness & Privacy Integrity Check

- **Existing Corpus (`pilot_manifest.csv` / `pilot_summary.json`):** `5` recordings across `4` anonymous IDs (`P001__S001__R001`, `P001__S002__R001`, `P002__S001__R001`, `P003__S001__R001`, `P004__S002__R001`); `repeat_recordings_count = 1`; `corrupted_recording_dirs = 0`; `P004` biological identity remains unresolved (`3–4` actual human volunteers).
- **Existing Recordings Untouched & Clean:** SHA-256 checksums across all `23` files under `outputs/calibration_pilot/` remain verified intact. Every existing recording confirms `raw_video_recording_enabled=false`, `local_only=true`, `cloud_upload=false`, and `raw_video_filename=null`, with zero `.avi` or `.mp4` files on disk.
- **Default Server & Privacy Guardrails Verified:** `PilotAcquisitionServer` defaults to `127.0.0.1:8055`; `PilotPrivacyConfig()` defaults to `record_raw_video=False`, `local_only=True`, `cloud_upload=False`. Port `8055` is currently closed (`Not listening`), so launch `run_pilot_ui.py --host 127.0.0.1 --port 8055 --pilot-dir outputs\calibration_pilot` before capturing.

---

## 2. Exact Unused `P003` Recording IDs & Preflight Validation Results

`PilotStorage("outputs/calibration_pilot")` confirms `P003` has `['S001']` -> `['R001']` (`ended_utc = 2026-12-06T04:25:27.928320+00:00`). All target follow-up slots are unused (`recording_exists == False`, `assert_unique_recording` passed) and passed `--check-only` (`Exit 0`, `Raw Video Opt-In : False`):

| Target Slot | Purpose | Slot Status | `--check-only` Status |
| :--- | :--- | :--- | :--- |
| **`P003__S001__R002`** | Same-sitting `eye_level` diagnostic *(Option A only)* | Unused (`assert_unique` OK) | **`PASSED`** |
| **`P003__S002__R001`** | Paired `S002` `laptop_low` baseline *(Option B step 1)* | Unused (`assert_unique` OK) | **`PASSED`** |
| **`P003__S002__R002`** | Paired `S002` `eye_level` test *(Option B step 2)* | Unused (`assert_unique` OK) | **`PASSED`** |

`run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot` also returned **`PASSED`** (`Exit 0`).

---

## 3. Same-Session (`S001__R002`) vs New-Session (`S002`) Decision Rules

Telemetry shows `P003__S001__R001` ended at `11:25:27+07:00`, followed by two separate captures (`P004__S002__R001` at `11:40:36` and `P001__S002__R001` at `11:48:06`) before this `11:53+07:00` preflight review. Logs **cannot establish** whether volunteer `P003` remained physically seated in the exact original posture/environment or left and returned. Do **not** assume physical session continuity:

- **Option A — Capture `P003__S001__R002` (`eye_level`) ONLY IF:**
  - `P003` remained physically in the **exact uninterrupted `S001` sitting, seat height, distance, and lighting conditions** (no re-sitting, no room change, same physical participant `P003` confirmed).
- **Option B — Capture Paired `S002` -> `P003__S002__R001` (`laptop_low`) + `P003__S002__R002` (`eye_level`) IF:**
  - `P003` left the desk, changed seats, returned later (including if `P004`/`P001` used the laptop desk between `11:25` and now), or continuity is uncertain.
  - **Sequence:** First record `P003__S002__R001` (`CAM_LAPTOP_01`, `laptop_low`), then immediately elevate the laptop to eye level in the same sitting and record `P003__S002__R002` (`CAM_LAPTOP_01`, `eye_level`). Never capture an isolated `P003__S002__R001` at `eye_level`, which would confound camera height with inter-session timing/re-seating.

---

## 4. Camera Setup & Capture Configuration Requirements

- **Physical Camera Identity (`CAM_LAPTOP_01` Required Unless Explicitly Changed):** Physically elevate the **exact same `CAM_LAPTOP_01` (`camera_index=0`, `640x480`) laptop webcam** to eye level using a stable stand/books so focal length, sensor noise, field of view, and exposure firmware stay fixed while varying only height/angle. If an external camera must be used instead, change `camera_setup_id` (e.g., `CAM_EXT_EYE_01`) and explicitly document the hardware swap in `setup_notes`.
- **Constant Conditions:** `stage_a_technical`, `neutral_natural_blink`, `duration=30`, `even_daylight` (or accurate actual lighting), accurate `glasses_worn` (`none` if matching `R001`), Raw Video **OFF**, approximate screen distance matched (`~50–70 cm`), and `P003` confirmed physically centered **before** clicking Start (the UI has no idle pre-capture webcam preview stream; `/api/stream` opens on Start).
- **Manual ID Entry:** Do **NOT** click **Suggest Next IDs** (which would jump to `P005`). Manually enter `P003` and the exact `S001`/`R002` or `S002`/`R001`->`R002` IDs.

---

## 5. Mandatory Analysis Stratification Rules (Post-Capture)

- **Code Limitation Inspected (`scripts/calibration_pilot/analyzer.py:905-948`):** Unmodified `analyze_pilot_corpus()` filters `within_participant_ear_median_spread` and `participant_median_ear` across all `completed` / `completed_with_warnings` `neutral_natural_blink` captures for a participant **without stratifying by `camera_position_tag`**. Consequently, `pilot_summary.json` would automatically combine `laptop_low` and `eye_level` into one pooled `P003` EAR spread.
- **Required Stratified Protocol (With Analyzer Code Frozen):**
  1. Never quote `pilot_summary.json`'s pooled `P003` `within_participant_ear_median_spread` across mixed camera heights as baseline repeatability or camera-height variance.
  2. Compare recordings strictly by strata using `pilot_manifest.csv` (`camera_position_tag`, `session_id`, `camera_setup_id`) and individual `quality_report.json` files:
     - Same-setup repeat stratum (if Option B runs): `P003__S001__R001` (`laptop_low`) vs `P003__S002__R001` (`laptop_low`).
     - Within-sitting camera-height stratum: paired `laptop_low` vs `eye_level` (`P003__S002__R001` vs `P003__S002__R002`, or `P003__S001__R001` vs `P003__S001__R002` if Option A truly held).

---

## 6. Unresolved Blockers & Pre-Capture Summary

- **Technical Execution Blockers:** **None** (`--check-only` passed, local storage clean, privacy defaults locked).
- **Unresolved Governance / Continuity Items (Must Be Addressed Before Closure):**
  1. **Physical Session Continuity Unknown:** `~28+` min elapsed and `2` intervening captures (`P004`, `P001`) occurred since `P003__S001__R001`; operator must verify physically whether Option A (`S001__R002`) is valid or Option B (`S002__R001` + `S002__R002`) is required.
  2. **`P004` Identity Ambiguity:** Unresolved offline (`3` or `4` true biological volunteers); leave `P004` unmodified.
  3. **Stage 0 Formal Case Log & Stage B Gate:** Remaining `P000` desk edge-case verification in `desk_validation_results.md` remains `PENDING`, and **Stage B remains `HOLD / NOT AUTHORIZED`**.
