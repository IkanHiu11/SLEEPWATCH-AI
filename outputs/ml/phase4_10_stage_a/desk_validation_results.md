# Phase 4.1.10 — Stage 0 Desk Validation Results

> **Status: `RECONCILED FOR LIMITED STAGE A CLOSURE` — PARTIAL EMPIRICAL PILOT COVERAGE & AUTOMATED-TEST VERIFICATION (NO FABRICATED HARDWARE RUNS)**
>
> No dedicated `P000` physical desk run was logged prior to volunteer captures. This record accurately classifies each Stage 0 check across **Verified by actual pilot evidence**, **Verified by automated tests**, **Not physically executed**, and **Not applicable to this Derived-Only pilot scope** without retroactive or fabricated pass claims.

---

## 1. Pre-Pilot Automated Baseline (Verified)

Before any webcam captures began, automated checks established:
- **Pre-flight CLI Checks:**
  - `run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot` -> **Verified by automated / CLI check** (Exit `0`).
  - `acquire.py --check-only --participant-id P001 --session-id S001 --recording-id R001 --pilot-dir outputs/calibration_pilot` -> **Verified by automated / CLI check** (Exit `0`).
- **Pilot Directory State Prior to Captures:** `outputs/calibration_pilot/` was initially empty (`0` recordings).
- **Production Isolation Check:** `0` references to `calibration_pilot` inside `src/sleepwatch/`.

*(Automated `pytest` counts and protected SHA-256 checksums are recorded in `pre_pilot_code_inspection.md`, `stage_a_closure_plan.md`, and `stage_a_closure_signoff.md`.)*

---

## 2. Stage 0 Case Reconciliation (`0.1`–`0.8`)

- **Reconciliation Date:** `2026-12-06`
- **Actual Hardware / Setup Observed Across Stage A (`P001`–`P004`):** `Windows` / `Python 3.11.9` / `CAM_LAPTOP_01` (`640x480`, `30.0` requested FPS, local UI `127.0.0.1:8055`)
- **Dedicated `P000` Test Recordings in `outputs/calibration_pilot/`:** `0` *(no synthetic or operator `P000` captures were written into the pilot corpus)*

| Case ID | Test Description | Evidence Classification | Observed Basis & Exact Limitations |
| :--- | :--- | :--- | :--- |
| `0.1` | Local loopback UI (`127.0.0.1:8055`) & zero external network requests | **Verified by actual pilot evidence** + **Verified by automated tests** | Live Stage A captures operated cleanly over local loopback `127.0.0.1:8055` (`local_only=true`, `cloud_upload=false`); automated HTTP suite verified in `tests/test_phase4_9_calibration_pilot.py` (`test_http_ui_server_end_to_end_and_production_isolation`). |
| `0.2` | Unconsented raw video guard (`400`) & invalid ID rejection | **Verified by automated tests**; dedicated live `P000` negative UI probe **Not physically executed** | Enforced in `tests/test_phase4_9_calibration_pilot.py` (`test_anonymous_id_validation_and_duplicate_guard`, `test_privacy_defaults_consent_guard_and_raw_video_deletion`). All `6` live pilot captures ran with valid anonymous IDs and consent/raw video `OFF`. |
| `0.3` | Standard 30s neutral baseline capture (raw video OFF) | **Verified by actual pilot evidence** *(via Stage A captures; `P000` run **Not physically executed**)* | Executed cleanly across `6` `stage_a_technical` (`neutral_natural_blink`) webcam captures: observed durations `30.015s–30.047s`, effective rate `13.559–13.860` FPS, `2,478/2,478` valid timestamps (`0` anomalies), `raw_video_present=False`. |
| `0.4` | Duplicate recording ID rejection (`409 Conflict`, zero overwrite) | **Verified by actual pilot evidence** + **Verified by automated tests** | Directly observed during live pilot workflow duplicate-ID rejection on existing `P001/S001/R001` plus `--check-only` pre-capture uniqueness verification prior to `P003/S001/R002`, matching `test_anonymous_id_validation_and_duplicate_guard`; `P000` run **Not physically executed**. |
| `0.5` | Early stop recovery & partial measurement preservation (`P000/S001/R002`) | **Verified by automated tests**; live webcam early stop **Not physically executed** | Tested deterministically in `tests/test_phase4_9_calibration_pilot.py` (`test_capture_termination_and_failure_recovery`). Not physically exercised to avoid introducing an artificial partial `P000` directory into `outputs/calibration_pilot/` (documented as physical validation limitation). |
| `0.6` | Missing-face / lens-occlusion gap preservation & recovery (`P000/S001/R003`) | **Verified by actual pilot evidence** + **Verified by automated tests** | Organically observed in two real captures without fabricated occlusion: `P001__S001__R001` (`6,171 ms` missing-face gap, `Face < 80% [76.26%]`) and `P004__S002__R001` (`2,172 ms` missing-face gap), both preserving blank CSV cells, raising `completed_with_warnings`, recovering tracking (`97.85%` / `100%` post-gap), and logging `0` timestamp anomalies, plus `test_timestamp_anomalies_frame_gaps_and_missing_measurements_logged_without_silent_repair`. Artificial `P000` occlusion **Not physically executed**. |
| `0.7` | Raw video opt-in (with consent) & immediate deletion (`P000/S001/R004`) | **Not applicable to this Derived-Only pilot scope**; deletion/consent paths **Verified by automated tests**; opt-in `.avi` **Not physically executed** | Stage A strictly operated Derived-Only (`0` `.avi`/`.mp4` files created, `raw_video_recording_enabled=false`). Opt-in consent and `/api/raw_video/delete` verified in `test_privacy_defaults_consent_guard_and_raw_video_deletion`. |
| `0.8` | Multi-session setup (`S002`), camera-failure guard (`--camera-index 99`), & `analyze.py --reanalyze-all` | **Multi-session & `analyze.py` Verified by actual pilot evidence**; `--camera-index 99` guard **Verified by automated tests** and **Not physically executed** | Multi-session `S002` capture (`P001__S002__R001`, `P004__S002__R001`) and `analyze.py` manifest/summary generation executed across all `6` recordings (`0` corrupted dirs). Camera-unavailable failure handling (`503`/probe) verified in `tests/test_phase5_dashboard.py` (`test_monitoring_service_camera_unavailable_error_and_probe`) and `tests/test_phase4_9_calibration_pilot.py` (`test_capture_termination_and_failure_recovery`); CLI `--camera-index 99` skipped on `outputs/calibration_pilot/` to prevent an artificial `FAILED` folder. |

---

## 3. Observed Hardware Metrics Summary (Across 6 Real Stage A Captures)

- **Observed Effective Capture FPS:** `13.559–13.860` FPS (`640x480` on `CAM_LAPTOP_01`, mean frame interval `~72–74 ms` over `30.015s–30.047s`).
- **Observed Frame / Timestamp Anomalies:** `0` (`2,478 / 2,478` valid `monotonic_clock_ms` timestamps; `0` duplicate, non-monotonic, or invalid timestamps).
- **Observed UI / Workflow Friction Encountered:** Page initialization and **Suggest Next IDs** default to the next new participant ID (`P004` during the intended repeat attempt for `P001`), yielding `P004__S002__R001` with unconfirmed biological identity (`3–4` biological participants across `4` recorded IDs). Preserved untouched as an operational limitation.

---

## 4. Stage 0 Sign-Off Gate

- **Stage 0 Desk Validation Status:** **`CLOSED VIA LIMITED RECONCILIATION`** *(partial live pilot evidence + `120/120` `pytest` verification; unexecuted live `P000` checks `0.2`, `0.5`, and `0.8`-CLI plus out-of-scope `0.7` raw video opt-in documented honestly as Stage A limitations)*
- **Stage A Status:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`**
- **Stage B Status:** **`HOLD / NOT AUTHORIZED`**
