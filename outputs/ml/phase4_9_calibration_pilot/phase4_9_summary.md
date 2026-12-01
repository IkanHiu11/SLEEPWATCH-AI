# SLEEPWATCH AI — Phase 4.1.9 Summary: Calibration Pilot Acquisition Infrastructure

## 1. Architecture & Components Summary

- **Isolated Package (`scripts/calibration_pilot/`)**: Completely decoupled from production `src/sleepwatch/` monitoring (`MonitoringService` & `discover_available_ml_models()` never inspect or load pilot outputs).
- **Reused Core Primitives (Read-Only)**: `VideoInput`, `FaceLandmarkerWrapper`, `draw_face_landmarks`, `FeatureExtractor`, `FrameFeatures`, `sleepwatch.__version__`, `FaceLandmarkerConfig`, `CALIBRATION_SCHEMA_VERSION`, and shadow diagnostic `NeutralCalibrator` (unchanged Phase 4.1.8 implementation).
- **Privacy-First Defaults**: Derived CSV measurements (`EAR`, `L/R EAR`, `MAR`, `Pitch/Yaw/Roll`, validity, gaps, timestamp dispositions) + anonymous metadata only (`P001/S001/R001`). Raw video OFF by default, opt-in requires explicit `consent_confirmed=True`, strictly local (`cloud_upload=False`), zero PII in filenames, and one-click `delete_raw_video()`.
- **Local Interfaces**: Threading HTTP + MJPEG acquisition & inventory UI (`run_pilot_ui.py` -> `http://127.0.0.1:8055`) plus headless CLI runners (`acquire.py` and standalone `analyze.py`).

## 2. Files Created & Verified

- **Pilot Modules (`scripts/calibration_pilot/`)**:
  - `__init__.py`, `models.py`, `storage.py`, `analyzer.py`, `capture.py`, `server.py`, `run_pilot_ui.py`, `acquire.py`, `analyze.py`, and `web/{index.html, styles.css, app.js}`.
- **Automated Tests (`tests/test_phase4_9_calibration_pilot.py`)**: `7` headless/synthetic + HTTP/CLI tests covering PII guards, duplicate blocking, privacy opt-in/deletion, timestamp anomaly audit, failure recovery, repeat-session participant independence, and production preservation.
- **Deliverable Reports (`outputs/ml/phase4_9_calibration_pilot/`)**:
  - `pilot_tool_architecture.md`, `pilot_capture_protocol.md`, `pilot_data_dictionary.md`, `privacy_and_data_handling.md`, `pilot_testing_report.md`, `pilot_readiness_checklist.md`, `phase4_9_summary.md`.
- **Files Modified in `src/sleepwatch/`, `data/`, `models/`**: **None (`0` production or historical artifacts altered)**.

## 3. Limitations & Governance Boundaries

1. Physical live webcam streaming could not be exercised automatically in CI/headless pytest (mitigated via injectable `_FakeVideo` / `_FakeLandmarker` HTTP/service tests and pre-flight runtime checks; operator should run 1 desk smoke test before Stage A subjects).
2. All exploratory statistics (`ear_relative_iqr`, MAD outlier fractions, `5s` segments) are **unvalidated hypotheses**; zero automatic threshold optimization or selection exists.
3. SLEEPWATCH AI carries **no clinical or medical validation** and is NOT approved for deployment.

## 4. Verification & Stage Readiness

- **Full Test Suite**: `120 passed in 97.25s (0:01:37)` (`0` failed, `0` skipped) via `.\.venv\Scripts\python.exe -m pytest -v`.
- **Protected Assets**: All `18` inspected source, config, calibration JSON, dataset, CV report, and ML model SHA-256 digests unchanged.
- **Stage A Technical Pilot (`3–5` participants)**: **READY** (`python scripts/calibration_pilot/run_pilot_ui.py`).
- **Stage B Main Pilot (`25–30+` participants)**: **PENDING STAGE A REVIEW** (do not start automatically prior to Stage A review).
