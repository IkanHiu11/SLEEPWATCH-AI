# Phase 4.1.10 — Stage A Technical Pilot Closure Summary

**Closure Date:** `2026-12-06`  
**Final Stage A Status:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`** *(following `CLOSE AFTER MINIMUM ACTIONS` audit)*  
**Stage B Authorization:** **`HOLD / NOT AUTHORIZED`** (`PENDING_STAGE_A_REVIEW`)  
**Participant Accounting:** **`4` recorded participant IDs (`P001`–`P004`), representing `3–4` biological participants (identity uncertain due to `P004`)** — does **not** claim `4` independent participants.

---

## 1. Execution Tier Summary (Reconciled Final State)

| Tier | Description | Final Status | Verified Outcome & Boundaries |
| :--- | :--- | :--- | :--- |
| **Tier 1: Code, Privacy & Safety Inspection** | Static review of `scripts/calibration_pilot/`, `web/`, and Phase 4.1.9 tests/docs | **`COMPLETED (PASSED)`** | All 10 privacy, anonymity, non-overwriting storage, missing-data, cleanup, and `src/sleepwatch/` isolation criteria verified (`0` pilot refs in `src/sleepwatch/`). |
| **Tier 2: Automated Verification Suite** | Full `pytest` suite, CLI `--check-only` validation, and SHA-256 baseline verification | **`COMPLETED (PASSED)`** | `120 passed` (`0` failed, `0` skipped; `tests/test_phase4_9_calibration_pilot.py` `7 passed`); protected source, dataset, model, and pilot recording SHA-256 hashes verified unchanged. |
| **Tier 3: Stage 0 Desk Validation Reconciliation** | Case-by-case reconciliation (`0.1`–`0.8`) without fabricated `P000` pass entries | **`CLOSED VIA LIMITED RECONCILIATION`** | `0.1`, `0.3`, `0.4`, `0.6`, & `0.8` (`S002`/`analyze.py`) evidenced via live pilot captures + `pytest`; `0.2`, `0.5`, & `0.8`-CLI (`--camera-index 99`) **Verified by automated tests** / **Not physically executed**; `0.7` raw-video opt-in **Not applicable to this Derived-Only pilot scope** ([desk_validation_results.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/desk_validation_results.md)). |
| **Tier 4: Stage A Limited Technical Pilot** | Real Derived-Only webcam captures (`P001`–`P004`), quality & calibration audits, repeat/angle diagnostics | **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`** | `6` completed recordings, `2,478` obs (`2,478` valid timestamps, `2,120` valid measurements, `0` corrupted dirs, `0` `.avi`/`.mp4` files), `4` calibration `ACCEPTED` & `2` `REJECTED`, `P001 S001/S002` repeat contrast, strictly separated `P003 laptop_low`/`eye_level` diagnostic ([stage_a_closure_signoff.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_closure_signoff.md)). |
| **Tier 5: Stage B / Production Thresholds & ML Artifacts** | Main calibration study or modifications to `src/sleepwatch/`, datasets, or trained models | **`HOLD / NOT AUTHORIZED`** | Production code, calibration criteria, datasets, and trained models remain frozen and byte-for-byte verified unchanged; Stage B explicitly stays **NOT AUTHORIZED**. |

---

## 2. Final Phase 4.1.10 Deliverable Index (`outputs/ml/phase4_10_stage_a/`)

- **Baseline & Protocols:** [pre_pilot_code_inspection.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/pre_pilot_code_inspection.md), [desk_validation_protocol.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/desk_validation_protocol.md), [stage_a_participant_protocol.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_participant_protocol.md)
- **Stage 0 & Recording Reviews:** [desk_validation_results.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/desk_validation_results.md), [stage_a_preliminary_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_preliminary_quality_review.md), [controlled_followup_plan.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/controlled_followup_plan.md), [p003_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p003_quality_review.md), [p004_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p004_quality_review.md), [p001_repeatability_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p001_repeatability_review.md), [p003_camera_diagnostic_preflight.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p003_camera_diagnostic_preflight.md), [p003_camera_position_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p003_camera_position_review.md)
- **Consolidated Reconciled Reports & Closure Sign-Off:** [stage_a_data_quality_report.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_data_quality_report.md), [stage_a_repeatability_report.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_repeatability_report.md), [stage_a_limitations.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_limitations.md), [phase4_10_readiness_decision.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/phase4_10_readiness_decision.md), [stage_a_closure_plan.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_closure_plan.md), [stage_a_closure_signoff.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_closure_signoff.md), [phase4_10_summary.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/phase4_10_summary.md)

---

## 3. Verified Final Stage A Corpus (`6` Derived-Only Recordings)

`outputs/calibration_pilot/` holds **`6` completed Derived-Only recordings** across **`4` recorded anonymous participant IDs (`P001`–`P004`; `3–4` biological participants, identity uncertain due to `P004`)**:

| Recording Key | Camera Position | Status | Valid % / Face % | EAR Median (`IQR`) | Pose Invalid % | `NeutralCalibrator` | Review Document |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `P001__S001__R001` | `laptop_low` | `completed_with_warnings` | `65.71%` / `76.26%` | `0.392203` (`0.042963`) | `10.55%` (`44/417`) | `ACCEPTED` (`59.2%`) | [stage_a_preliminary_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_preliminary_quality_review.md) |
| `P001__S002__R001` | `laptop_low` | `completed` | `99.28%` / `99.28%` | `0.327149` (`0.087524`) | `0.00%` (`0/414`) | `ACCEPTED` (`53.1%`) | [p001_repeatability_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p001_repeatability_review.md) |
| `P002__S001__R001` | `laptop_low` | `completed` | `89.37%` / `97.10%` | `0.350805` (`0.134571`) | `7.73%` (`32/414`) | `REJECTED` (`39.6%`) | [stage_a_preliminary_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/stage_a_preliminary_quality_review.md) |
| `P003__S001__R001` | `laptop_low` | `completed` | `69.54%` / `100.0%` | `0.185510` (`0.137918`) | `30.46%` (`127/417`) | `REJECTED` (`15.8%`) | [p003_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p003_quality_review.md) |
| `P003__S001__R002` | `eye_level` | `completed` | `98.28%` / `98.77%` | `0.308820` (`0.061176`) | `0.49%` (`2/408`) | `ACCEPTED` (`73.5%`) | [p003_camera_position_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p003_camera_position_review.md) |
| `P004__S002__R001` | `laptop_low` | `completed_with_warnings` | `91.67%` / `91.67%` | `0.337146` (`0.049943`) | `0.00%` (`0/408`) | `ACCEPTED` (`66.7%`) | [p004_quality_review.md](file:///C:/Users/Al/OneDrive/Dokumen/SLEEPWATCHAI/outputs/ml/phase4_10_stage_a/p004_quality_review.md) |

- **Final Governance State:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`**; **`Stage B: HOLD / NOT AUTHORIZED`**. Project focus returns to core ML / final-project development.
