# Phase 4.1.10 — Stage A Technical Pilot Closure Plan

**Project:** SLEEPWATCH AI  
**Strategy:** Minimal, evidence-based closure prioritizing timely completion of the core final project with strict academic integrity  
**Mode:** Read-only audit & planning document (no code, threshold, model, dataset, recording, or manifest edits performed)  
**Primary Recommendation:** **`CLOSE AFTER MINIMUM ACTIONS`** (no additional webcam recordings required)  
**Stage B Authorization:** **`HOLD / NOT AUTHORIZED`**

---

## Executive Decision Summary

Based on a full read-only audit of the existing Stage A corpus (`6` completed recordings across `4` recorded participant IDs) and the `16` Phase 4.1.10 governance and review documents in `outputs/ml/phase4_10_stage_a/`, the project has **already collected sufficient technical instrumentation evidence** to close Stage A responsibly as a **limited technical pilot** without capturing additional participant or `P000` webcam footage.

1. **Recommendation — `CLOSE AFTER MINIMUM ACTIONS` (over `CONTINUE PILOT`):** Expanding Stage A with extra participants, repeat sessions, or fresh `P000` desk captures would delay core ML final-project completion without materially changing any Stage A technical conclusion. Instead, only targeted documentation reconciliation, honest limitation disclosure, `P004` identity governance, and final automated verification are needed before closing Stage A and resuming ML deliverables.
2. **Stage B Gate — `HOLD / NOT AUTHORIZED`:** Stage B (`main calibration / multi-condition pilot`, currently `PENDING_STAGE_A_REVIEW` in `pilot_summary.json`) **remains strictly NOT AUTHORIZED**. Even after Stage A closes under minimal final-project criteria, Stage B should remain deferred / unexecuted unless separately scoped, authorized, and reopened later.

---

## 1. Current Evidence Inventory

### 1.1 Pilot Corpus Summary (`outputs/calibration_pilot/`)

Verified directly against `outputs/calibration_pilot/pilot_manifest.csv` and `outputs/calibration_pilot/pilot_summary.json`:

| Metric | Verified Value |
|---|---|
| Total completed pilot recordings | `6` |
| Recorded participant IDs | `4` (`P001`, `P002`, `P003`, `P004`) |
| Biological participant count | **`3–4` (uncertain due to unresolved `P004` identity)** |
| Repeat-session / repeat recordings | `2` (`P001__S002__R001`, `P003__S001__R002`) |
| Total observations | `2,478` |
| Valid timestamps | `2,478` (`0` timestamp anomalies) |
| Total valid measurements | `2,120` |
| Capture status counts | `completed: 4`, `completed_with_warnings: 2` |
| Corrupted recording directories | `0` |
| Raw video files (`.avi` / `.mp4`) | `0` (`raw_video_present = False` across all `6` recordings) |
| Capture stage & condition | `100%` `stage_a_technical` / `neutral_natural_blink` |
| Camera setup / lighting / glasses | `100%` `CAM_LAPTOP_01` / `even_daylight` / `glasses_worn=none` |
| Target vs observed duration | Target `30.0s`; observed `30.015s–30.047s` (`13.559–13.860` effective FPS) |
| Stage B status in summary | `PENDING_STAGE_A_REVIEW` (`HOLD / NOT AUTHORIZED`) |

### 1.2 Recording-Level Evidence Table

| Recording ID | Camera Position | Capture Status | Face Coverage / Max Missing Gap | Valid Measurement Coverage | Partial Landmarks | EAR Median / IQR | NeutralCalibrator Outcome |
|---|---|---|---|---|---|---|---|
| `P001__S001__R001` | `laptop_low` | `completed_with_warnings` (`Face < 80% [76.26%]`, `gap 6,171 ms > 1,500 ms`) | `76.26%` / `6,171 ms` | `65.71%` (`274/417`) | `44` (`10.55%`) | `0.392203` / `0.042963` | **ACCEPTED** (`59.2%`, baseline `0.393825`) |
| `P001__S002__R001` | `laptop_low` | `completed` | `99.28%` / `188 ms` | `99.28%` (`411/414`) | `0` (`0.00%`) | `0.327149` / `0.087524` (open `>=0.25` med `0.343252`) | **ACCEPTED** (`53.1%`, baseline `0.350630`) |
| `P002__S001__R001` | `laptop_low` | `completed` | `97.10%` / `328 ms` | `89.37%` (`370/414`) | `32` (`7.73%`) | `0.350805` / `0.134571` | **REJECTED** (`39.6%`, `max_ear_std`) |
| `P003__S001__R001` | `laptop_low` | `completed` | `100.0%` / `0 ms` (`pose dropout 2,375 ms`) | `69.54%` (`290/417`) | `127` (`30.46%`) | `0.185510` / `0.137918` (open `>=0.25` med `0.319409`, `n=70`, `iqr=0.052843`) | **REJECTED** (`15.8%`, `min_acceptance_ratio`) |
| `P003__S001__R002` | `eye_level` | `completed` | `98.77%` / `140 ms` | `98.28%` (`401/408`) | `2` (`0.49%`, `max gap 297 ms`) | `0.308820` / `0.061176` (open `>=0.25` med `0.317288`, `n=346`, `iqr=0.052728`) | **ACCEPTED** (`73.5%`, baseline `0.312392`) |
| `P004__S002__R001` | `laptop_low` | `completed_with_warnings` (`gap 2,172 ms > 1,500 ms`) | `91.67%` / `2,172 ms` | `91.67%` (`374/408`) | `0` (`0.00%`) | `0.337146` / `0.049943` | **ACCEPTED** (`66.7%`, baseline `0.341422`) |

### 1.3 Existing Phase 4.1.10 Documentation Inventory (`16` files)

- **Active Analysis & Protocol Reviews (`11` files):**
  - `pre_pilot_code_inspection.md`, `desk_validation_protocol.md`, `stage_a_participant_protocol.md`
  - `stage_a_preliminary_quality_review.md`, `controlled_followup_plan.md`, `p003_quality_review.md`, `p004_quality_review.md`, `p001_repeatability_review.md`, `p003_camera_diagnostic_preflight.md`, `p003_camera_position_review.md`, `stage_a_limitations.md`
- **Documents Requiring Reconciliation Due to Stale Pre-Pilot Markers (`5` files):**
  1. `desk_validation_results.md` — still marks `Status: PENDING`, Cases `0.1`–`0.8` = `PENDING`, and `Cleared to Start Stage A = NO` (pre-capture state).
  2. `stage_a_data_quality_report.md` — still carries stale pre-pilot header `Status: NOT_STARTED — GATED BEHIND STAGE 0 DESK VALIDATION` and states `outputs/calibration_pilot/ currently contains 0 recordings`.
  3. `stage_a_repeatability_report.md` — still carries stale pre-pilot header `Status: NOT_STARTED — GATED BEHIND STAGE 0 DESK VALIDATION` and states `Zero Stage A participant sessions collected yet`.
  4. `phase4_10_readiness_decision.md` — still reflects pre-pilot `Stage A = NO-GO / HELD PENDING STAGE 0 PASS`.
  5. `phase4_10_summary.md` — pre-pilot Tiers 1–5 table sits above later Section 3 post-capture reviews and needs a clean reconciliation banner upon Stage A closure.

---

## 2. Unresolved `P004` Identity Issue & Participant Count Certainty

- **Verified Facts Only:** `P004__S002__R001` was recorded under participant ID `P004` and session `S002` during an attempted workflow intended for `P001/S002/R001`. Existing logs and metadata cannot establish whether the physical person in front of the camera was genuinely `P001` (with `Suggest Next IDs` or UI state advancing to `P004`) or a distinct fourth person recorded with an `S002` session label.
- **Integrity Rules Followed:** `P004__S002__R001` has **not** been renamed, deleted, or reassigned, and `P004` is **not** assumed either independent from or identical to `P001`.
- **Mandatory Reporting Convention:** All Stage A closure summaries and the final academic report MUST state:
  - **`4` recorded participant IDs (`P001`, `P002`, `P003`, `P004`)**, representing **`3–4` biological participants (uncertain)**.
- **Why This Does NOT Require Another Recording:**
  - `P001`, `P002`, and `P003` are three confirmed independent participants (`N = 3`). Even under the conservative lower bound (`3` biological participants, i.e., if `P004` were biologically `P001`), the corpus already contains `3` confirmed independent participants plus verified pipeline captures, satisfying minimal technical pilot demonstration without pooling `P004` into `P001`.
  - If the project owner has direct offline knowledge of who sat for `P004__S002__R001`, recording that factual confirmation in a short closure note is welcome; if not, formally locking `3–4 biological participants (uncertain)` as a documented limitation preserves full academic integrity without modifying `outputs/calibration_pilot/`.

---

## 3. Audit & Classification of Stage 0 Desk Validation (`desk_validation_results.md`)

**Core Rule:** Untested `P000` live-webcam scenarios in `desk_validation_results.md` (Cases `0.1`–`0.8`) MUST **NOT** be retroactively marked `PASS` without factual execution evidence. Furthermore, running artificial `P000` failure or raw-video recordings inside `outputs/calibration_pilot/` at this stage risks polluting the clean `6`-recording Stage A corpus.

### Classification of the Five Specific Stage 0 Requirements

| Stage 0 Requirement (`desk_validation_results.md` Ref) | Verified Automated / Live Evidence | Classification | Exact Action / Handling |
|---|---|---|---|
| **1. Duplicate recording protection (`409`)** (`Case 0.4`) | Covered by `tests/test_phase4_9_calibration_pilot.py` (`test_anonymous_id_validation_and_duplicate_guard`) AND directly observed during real pilot workflow rejections (`P001/S001/R001` existing-recording rejection and `--check-only` uniqueness guards prior to `P003/S001/R002`). | **Mandatory before Stage A closure (documentation reconciliation only)** | Reconcile `desk_validation_results.md` citing the verified automated tests + real pilot duplicate-rejection observations. **No new `P000` capture needed.** |
| **2. Missing-face gap handling** (`Case 0.6`) | Covered by `tests/test_phase4_9_calibration_pilot.py` (`test_timestamp_anomalies_frame_gaps_and_missing_measurements_logged_without_silent_repair`) AND directly observed organically in two real recordings: `P001__S001__R001` (`6,171 ms` missing-face gap, `Face < 80% [76.26%]` warning) and `P004__S002__R001` (`2,172 ms` missing-face gap warning), both preserving clean `measurements.csv` rows with `0` timestamp anomalies. | **Mandatory before Stage A closure (documentation reconciliation only)** | Reconcile `desk_validation_results.md` citing organic `P001` / `P004` evidence + automated tests. **No artificial hand-occlusion `P000` capture needed.** |
| **3. Early-stop partial save** (`Case 0.5`) | Verified in `tests/test_phase4_9_calibration_pilot.py` (`test_capture_termination_and_failure_recovery`); **not** manually executed as a `P000` live webcam capture. | **Can be documented as a limitation** *(Optional manual verification outside pilot corpus if owner chooses)* | Mark live-webcam early-stop execution as **NOT RUN on hardware / covered by automated tests** in `desk_validation_results.md` and `stage_a_limitations.md`. Do **not** pollute `outputs/calibration_pilot/`. *(See optional owner check note below.)* |
| **4. Raw-video opt-in and deletion behavior** (`Case 0.7`) | Verified in `tests/test_phase4_9_calibration_pilot.py` (`test_privacy_defaults_consent_guard_and_raw_video_deletion`, plus unconsented `400` guard). Stage A intentionally operated 100% Derived-Only (`0` `.avi`/`.mp4` files, `raw_video_present=False`). | **Not necessary for this limited final-project scope** | Document explicitly that opt-in raw video creation was intentionally omitted during Stage A to preserve strict Derived-Only privacy compliance; rely on unit/API tests (`pytest`) for the opt-in/delete code paths. |
| **5. CLI camera-unavailable check (`acquire.py --camera-index 99`)** (`Case 0.8` partial) | Verified in `tests/test_phase5_dashboard.py` (`test_monitoring_service_camera_unavailable_error_and_probe`) and `tests/test_phase4_9_calibration_pilot.py` (`test_capture_termination_and_failure_recovery`); running against `outputs/calibration_pilot/` would inject an unwanted `FAILED` artifact directory. | **Not necessary for this limited final-project scope / Can be documented as a limitation** | Document as **covered by automated tests / skipped via CLI to avoid injecting an artificial `FAILED` directory into `outputs/calibration_pilot/`**. *(See optional isolated owner check below if desired.)* |

### Non-Fabricating Optional Owner Instructions (Strictly If Desired — Not Required to Close Stage A)

Running live `P000` hardware checks is **not required** under the minimal closure plan. However, if the project owner explicitly wants live execution evidence before marking Stage A closed:
- **Always isolate from `outputs/calibration_pilot/`:** Use a separate temporary directory (for example `outputs/calibration_pilot_desk_check/`) via CLI `--pilot-dir`, or delete any `P000` test folder outside the main corpus afterward so `outputs/calibration_pilot/` retains its exact `6` real recordings and `corrupted_recording_dirs = 0`.
- **Example safe isolated CLI camera-unavailable probe (isolated directory outside `outputs/calibration_pilot/`):**
  `.\.venv\Scripts\python.exe scripts/calibration_pilot/acquire.py --participant-id P000 --session-id S001 --recording-id R099 --camera-index 99 --pilot-dir outputs/calibration_pilot_desk_check`
  Record the exact exit status and remove `outputs/calibration_pilot_desk_check` only after inspection (never touch `outputs/calibration_pilot/`).
- **Never** mark a Stage 0 row `PASS` based on memory or inference; label each row strictly as `PASS (automated tests)`, `PASS (live pilot empirical)`, or `NOT RUN on hardware (limitation / out of limited scope)`.

---

## 4. Sufficiency Assessment for a Minimal Stage A Technical Closure

Evaluating whether current evidence supports technical closure **without new webcam recordings**:

1. **Participant Count Uncertainty (`4` IDs / `3–4` biological participants):**
   - **Sufficient.** Three independent confirmed participants (`P001`, `P002`, `P003`) demonstrate multi-subject pipeline behavior, while `P004__S002__R001` is preserved untouched with explicit uncertainty disclosure (`3–4` biological participants). No further subjects are required for a technical instrumentation pilot.
2. **Capture Quality (`6` recordings, `2,478` observations):**
   - **Sufficient.** Effective capture rates stabilized tightly at `13.559–13.860` FPS across `30.015s–30.047s` actual duration with `0` timestamp anomalies, proving timing stability, clean CSV logging, and automated warning attribution (`completed_with_warnings` for genuine tracking drops).
3. **Calibration Acceptance & Rejection Behavior:**
   - **Sufficient.** The corpus empirically demonstrates **both** acceptance (`4/6` recordings: `53.1%–73.5%` acceptance ratios, baselines `0.312392–0.393825`) **and** fail-safe rejection (`2/6` recordings: `P002__S001__R001` rejected via `max_ear_std` at `39.6%`; `P003__S001__R001` rejected via `min_acceptance_ratio` at `15.8%`). This validates that `NeutralCalibrator` blocks noisy or pose-degraded streams rather than silently calibrating on bad data.
4. **Repeat-Session Evidence (`P001 S001` vs `S002`):**
   - **Sufficient for limited descriptive pilot evidence (with strict non-claim boundary).** Comparing `P001__S001__R001` vs `P001__S002__R001` shows clear technical capture improvement (`65.71% -> 99.28%` valid coverage; `44 -> 0` partial landmarks; `6,171 ms -> 188 ms` max gap) alongside natural/session EAR shift (`0.392203 -> 0.327149`, IQR `0.042963 -> 0.087524`). Because `n = 2` on one participant ID cannot establish statistical repeatability, this must be reported purely descriptively rather than collecting another longitudinal series.
5. **Camera-Position Diagnostic (`laptop_low` vs `eye_level`, Strictly Stratified):**
   - **Sufficient as a single-subject technical diagnostic.** Comparing `P003__S001__R001` (`laptop_low`) against `P003__S001__R002` (`eye_level`)—**strictly separated and never pooled**—yielded a decisive within-sitting measurement contrast:
     - Partial-landmark rate dropped from `30.46%` (`127/417`, max pose dropout `2,375 ms`) to `0.49%` (`2/408`, max invalid gap `297 ms`).
     - Valid measurement coverage rose from `69.54%` (`290/417`) to `98.28%` (`401/408`).
     - `NeutralCalibrator` shifted from `REJECTED` (`15.8%`, `min_acceptance_ratio`) to `ACCEPTED` (`73.5%`, baseline `0.312392`).
     - Critically, the open-eye (`ear >= 0.25`) median remained nearly identical (`0.319409`, `n=70` vs `0.317288`, `n=346`), distinguishing genuine tracking/pose recovery from behavioral EAR artifact while noting limitations (`n=1` participant, `2` recordings, non-causal, non-generalizable).
   - **Analyzer Pooling Caveat (Document Without Code Changes):** `analyzer.py` currently aggregates by `participant_id` without stratifying by `camera_position`, so post-capture position comparisons (`p003_camera_position_review.md`) must remain the source of truth rather than pooled summaries.
6. **Privacy & Storage Integrity:**
   - **Sufficient (`100%` compliant).** Zero `.avi`/`.mp4` files exist anywhere in `outputs/calibration_pilot/`, `raw_video_present = False` on every recording, `corrupted_recording_dirs = 0`, and local loopback binding (`127.0.0.1:8055`) is enforced.

**Overall Sufficiency Conclusion:** Stage A achieves every technical objective appropriate for a limited final-project instrumentation pilot **with ZERO additional webcam recordings**.

---

## 5. Minimal Defensible Closure Criteria & Decision

### 5.1 Smallest Defensible Closure Criteria (`Stage A` Limited Scope)

Stage A can be formally marked **`CLOSED (LIMITED TECHNICAL PILOT COMPLETE)`** once all five lightweight gates below are satisfied:

1. **Identity Accounting Locked:** `P004__S002__R001` remains preserved verbatim without renaming, deletion, or pooling, and all closure documents state **`4` recorded participant IDs (`3–4` biological participants uncertain)** (or record any factual owner identity confirmation offline if independently verified).
2. **Stale Pre-Pilot Documents Reconciled:** `desk_validation_results.md`, `stage_a_data_quality_report.md`, `stage_a_repeatability_report.md`, `phase4_10_readiness_decision.md`, and the summary header of `phase4_10_summary.md` are updated so no Phase 4.1.10 document still claims `NOT_STARTED`, `0 recordings`, or `Stage A blocked behind unstarted Stage 0`—while explicitly labeling non-executed hardware `P000` branches as automated-test-verified limitations.
3. **Stratification & Non-Generalizability Preserved:** `P003 laptop_low` (`R001`) and `eye_level` (`R002`) remain strictly separated in all closure reports (`analyzer.py` unstratified aggregation flagged as a known code limitation).
4. **Honest Limitations Consolidated:** All technical, sample-size, hardware, Stage 0 hardware-skip, and Stage B-scope limitations are recorded clearly for inclusion in the final project report.
5. **Final Verification & Artifact Integrity Passed:** Full regression test suite (`.\.venv\Scripts\python.exe -m pytest -v`) passes with zero failures, and SHA-256 checksums match across all `27` files in `outputs/calibration_pilot/` plus protected source, dataset, and ML model artifacts.

### 5.2 Explicit Governance Decision

- **Choice:** **`CLOSE AFTER MINIMUM ACTIONS`** *(reject `CONTINUE PILOT`)*.
- **Stage B Authorization:** **`HOLD / NOT AUTHORIZED`**. Even after closing Stage A under this minimal final-project plan, Stage B (`fatigue` / `glasses` / varied-lighting multi-participant calibration study) is **NOT authorized** unless a separate future phase explicitly reopens and scopes Stage B data collection.

---

## 6. Limitations to Acknowledge in the Final Project Report

1. **Participant Count Uncertainty (`3–4` Biological Participants):** Four anonymous IDs (`P001`–`P004`) exist, but `P004__S002__R001` cannot be attributed from logs as definitively independent from `P001`.
2. **Single Hardware, Lighting, and Accessory Stratum:** All `6` recordings used `CAM_LAPTOP_01`, `even_daylight`, `neutral_natural_blink`, and `glasses_worn=none`; results do not establish performance under low light, glasses glare, fatigue conditions, or external webcams.
3. **No Statistical Repeatability Claim:** `P001 S001` vs `S002` (`n=2` recordings) documents session-to-session capture variance descriptively only and cannot estimate within-subject statistical reliability.
4. **Non-Generalizable Camera-Position Finding:** The `laptop_low` vs `eye_level` comparison (`P003__S001__R001` vs `P003__S001__R002`) reflects one participant in one sitting; `eye_level` is promising for partial-landmark reduction (`30.46% -> 0.49%`) but is not a universally validated protocol, and `analyzer.py` pools recordings across camera positions unless stratified externally.
5. **Stage 0 Live-Hardware Omissions:** Early-stop partial save (`0.5`), raw-video opt-in/deletion (`0.7`), and CLI `--camera-index 99` failure generation (`0.8`) were verified in automated `pytest` suites rather than executed physically as `P000` webcam captures so as not to contaminate `outputs/calibration_pilot/` or create raw `.avi` footage under strict Derived-Only execution.
6. **Runtime Classifier / ML Thresholds Unchanged:** Stage A evaluated real-webcam front-end extraction (`MediaPipe` landmarks, EAR/MAR, head pose) and `NeutralCalibrator` readiness only; it did not collect labeled drowsiness events or validate downstream ML/rule classification thresholds in live deployment (**Stage B remains `HOLD / NOT AUTHORIZED`**).

---

## 7. Prioritized Minimum Remaining Actions (No New Recordings)

| Priority | Action | Target Files / Scope | Owner / Execution |
|---|---|---|---|
| **1 (Decision Gate)** | **Lock `P004` Identity Accounting Statement** | Governance record / closure report (DO NOT rename, delete, or alter `outputs/calibration_pilot/participants/P004/`) | Confirm whether owner has offline certainty on `P004`; otherwise lock wording as `4 recorded participant IDs (3–4 biological participants uncertain)`. |
| **2 (Mandatory)** | **Reconcile Stale Stage 0 & Stage A Status Docs** | `desk_validation_results.md`, `stage_a_data_quality_report.md`, `stage_a_repeatability_report.md`, `phase4_10_readiness_decision.md`, `phase4_10_summary.md` | Replace stale `NOT_STARTED` / `0 recordings` / `PENDING` pre-pilot text with verified `6`-recording corpus evidence; mark Cases `0.5`, `0.7`, `0.8`-CLI honestly as automated-test-verified / not physically captured (zero fabrication). |
| **3 (Mandatory)** | **Issue Concise Final Stage A Closure Sign-Off** | Consolidated Stage A summary + `stage_a_limitations.md` sync | Record `STAGE A CLOSED (LIMITED TECHNICAL PILOT)`, `laptop_low` vs `eye_level` non-pooling rule, final limitations list, and explicit **`Stage B: HOLD / NOT AUTHORIZED`** status. |
| **4 (Mandatory Verification)** | **Run Final Regression Tests & Integrity Check** | `.\.venv\Scripts\python.exe -m pytest -v`, SHA-256 verification (`27` files in `outputs/calibration_pilot/` + `src/`, `data/`, `models/`), `git status` | Confirm full test suite passes cleanly and zero unintended modifications occurred before resuming ML final-project tasks. |
