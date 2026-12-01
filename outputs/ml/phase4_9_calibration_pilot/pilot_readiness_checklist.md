# SLEEPWATCH AI — Phase 4.1.9: Pilot Readiness Checklist

## 1. Stage A Technical Pilot (`3–5` Independent Participants) Readiness

| Check Item | Status | Verification Evidence |
|---|---|---|
| **Isolated pilot package & outputs** | **READY** | Lives strictly in `scripts/calibration_pilot/` -> `outputs/calibration_pilot/`; zero imports from `src/sleepwatch/`. |
| **Pre-flight webcam & MediaPipe check** | **READY** | `run_pilot_ui.py --check-only` & `acquire.py --check-only` exit `0` with MediaPipe model verified. |
| **Anonymous IDs & PII prevention** | **READY** | Regex & PII blocklist verified for `P001`/`S001`/`R001` & camera setup tags; duplicate `(P, S, R)` raises `409` / `DuplicateIdentifierError`. |
| **Privacy defaults (Raw video OFF)** | **READY** | `PilotPrivacyConfig.record_raw_video=False` default, opt-in consent requirement, local-only lock, and `delete_raw_video()` verified. |
| **Timestamp integrity & missingness logs** | **READY** | Duplicate, backwards, invalid timestamps and face dropouts preserved cleanly in `measurements.csv` without silent mutation. |
| **Early termination & failure retry** | **READY** | Safe early stop (`STOPPED_EARLY`), camera error/disconnect persistence (`FAILED`), and automatic retry slot (`R002`) verified. |
| **Standalone exploratory analyzer** | **READY** | `analyze.py` computes coverage, gaps, EAR/MAR/Pose distributions (mean/std/median/IQR/MAD/percentiles), `5s` segments, and participant-grouped summaries without touching thresholds. |
| **Stage A Physical Webcam Sanity Check** | **OPERATOR STEP** | Conduct 1 internal desk smoke test (`python scripts/calibration_pilot/run_pilot_ui.py`) on physical webcam prior to inviting `3–5` Stage A volunteers. |

**Stage A Readiness Verdict**: **`READY FOR STAGE A TECHNICAL PILOT (3–5 PARTICIPANTS)`**.

---

## 2. Stage B Main Pilot (`25–30+` Independent Participants) Gate Status

| Gate Prerequisite | Current Status | Requirement to Unlock |
|---|---|---|
| Stage A technical pilot completed (`3–5` real subjects) | `PENDING` | Acquire & inspect `3–5` real technical pilot participants across varied lighting/angles. |
| Stage A camera reliability, timestamp continuity & UI instructions reviewed | `PENDING` | Confirm zero unexpected frame drops/timing bugs and confirm participants understand natural-blinking prompt. |
| Formal operator sign-off to initiate Stage B | `LOCKED` (`PENDING_STAGE_A_REVIEW`) | User/researcher explicitly approves Stage B collection after reviewing Stage A `pilot_summary.json` / `.md`. |

**Stage B Verdict**: **`PENDING STAGE A REVIEW (DO NOT START AUTOMATICALLY)`**.

---

## 3. Production Calibration Thresholds & ML Retraining

- **`CalibrationQualityConfig` modification**: **`HELD / NOT AUTHORIZED`** (`min_ear=0.18`, `max_ear_std=0.06`, etc. unchanged).
- **ML retraining / model promotion**: **`HELD / NOT AUTHORIZED`** until Stage B authentic multi-subject corpus analysis completes under Phase A/B/C of [validation_plan.md](../phase4_7_calibration_protocol/validation_plan.md).
- **Clinical validity / deployment**: **`NOT CLINICALLY VALIDATED / NOT APPROVED FOR DEPLOYMENT`**.
