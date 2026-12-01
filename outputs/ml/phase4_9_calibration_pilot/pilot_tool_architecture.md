# SLEEPWATCH AI — Phase 4.1.9: Calibration Pilot Tool Architecture

## 1. Design Goals & Production Isolation

The Phase 4.1.9 calibration pilot acquisition tool under `scripts/calibration_pilot/` provides an **isolated experimental research workflow** for collecting authentic neutral-face calibration recordings across independent participants and repeat sessions.

### Strict Architectural Isolation
- **Code separation**: Located strictly in `scripts/calibration_pilot/` rather than `src/sleepwatch/`. Zero production modules (`config.py`, `calibration.py`, `classification/`, `temporal/`, `dashboard/`, `ml/`) import from `scripts/calibration_pilot/`.
- **Storage separation**: Pilot data defaults to `outputs/calibration_pilot/`, completely separate from:
  - `outputs/calibration/neutral_baseline.json` (live read-only baseline),
  - `outputs/sessions/` (Phase 5 session history),
  - `data/processed/` and `models/ml/` (historical ML artifacts),
  - `outputs/ml/phase4_9_calibration_pilot/` (documentation deliverables only).
- **No automatic production discovery**: Neither `MonitoringService` (`src/sleepwatch/dashboard/monitor_service.py`) nor `discover_available_ml_models()` scans or loads `outputs/calibration_pilot/`.
- **Zero threshold mutation**: Production `CalibrationQualityConfig` (`min_ear=0.18`, `max_ear_std=0.06`, etc.) and `DEFAULT_CALIBRATION_DURATION_SEC = 6.0` remain completely untouched. During pilot acquisition, `NeutralCalibrator` is instantiated strictly as a **read-only shadow observer** whose rejection never blocks saving raw pilot measurements!

---

## 2. Reused vs New Components

| Component | Reuse Source (`src/sleepwatch/`) or New Module (`scripts/calibration_pilot/`) | Responsibility |
|---|---|---|
| Camera & Video Reader | **Reused**: `sleepwatch.video_io.VideoInput` | OpenCV camera/video reading with monotonic timestamps & injectable test factories |
| Face Landmarker | **Reused**: `sleepwatch.face_landmarker.{FaceLandmarkerWrapper, draw_face_landmarks}` | 478-landmark MediaPipe Tasks detection & safe preview overlay |
| Geometric Extractor | **Reused**: `sleepwatch.features.{FeatureExtractor, FrameFeatures}` | Pure geometric EAR (`left_ear`, `right_ear`, `average_ear`), MAR, & solvePnP Pose (`pitch`, `yaw`, `roll`) |
| Production Reference | **Reused (Read-Only)**: `sleepwatch.calibration.NeutralCalibrator` | Shadow diagnostic recording what current Phase 4.1.8 rules would decide |
| Version Provenance | **Reused**: `sleepwatch.__version__`, `CALIBRATION_SCHEMA_VERSION`, `FaceLandmarkerConfig` | Metadata provenance tracking |
| Models & PII Guards | **New**: `scripts/calibration_pilot/models.py` | Anonymous `P001`/`S001`/`R001` regex guards, anti-PII checks, privacy opt-in validation, CSV/JSON dataclasses |
| Collision-Safe Storage | **New**: `scripts/calibration_pilot/storage.py` | Atomic `os.replace` writes, duplicate `(P, S, R)` blocking, sequential ID suggestion, raw video delete API |
| Standalone Analyzer | **New**: `scripts/calibration_pilot/analyzer.py` | Monotonic timestamp auditing, exploratory distributions (IQR, MAD, percentiles), 5s time bins, corpus summary |
| Acquisition Service | **New**: `scripts/calibration_pilot/capture.py` | Background capture thread + deterministic `run_stream_pilot_capture()` for headless tests |
| Local Pilot Web UI | **New**: `scripts/calibration_pilot/server.py`, `run_pilot_ui.py`, `web/*` | Lightweight stdlib `ThreadingHTTPServer` (`127.0.0.1:8055`) + MJPEG stream + vanilla HTML/CSS/JS UI |
| Standalone CLIs | **New**: `scripts/calibration_pilot/acquire.py`, `analyze.py` | Terminal acquisition and offline quality report regeneration utilities |

---

## 3. Directory & Recording Layout (`outputs/calibration_pilot/`)

```text
outputs/calibration_pilot/
├── participants/
│   └── P001/
│       └── sessions/
│           └── S001/
│               └── recordings/
│                   ├── R001/
│                   │   ├── metadata.json
│                   │   ├── measurements.csv
│                   │   ├── quality_report.json
│                   │   └── quality_report.md
│                   └── R002/                  # Same-session repeat recording (without collision)
│                       └── ...
│           └── S002/                          # Later-session repeat / changed camera setup
│               └── recordings/
│                   └── R001/
│                       └── ...
├── pilot_manifest.csv
├── pilot_summary.json
└── pilot_summary.md
```

**Layout Adaptation Rationale**: Nesting `recordings/<recording_id>/` inside `sessions/<session_id>/` prevents identifier collisions when a participant completes **multiple recordings within the same session `S001`** (e.g., camera adjustment, condition control, or recovery retry `R002` after failed `R001`) while keeping every recording independently identifiable via `(participant_id, session_id, recording_id)`.
