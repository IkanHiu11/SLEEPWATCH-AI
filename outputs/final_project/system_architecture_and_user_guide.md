# SLEEPWATCH AI — System Architecture, Installation & User Guide

**Document Type:** Final Project Technical Packaging & Operations Manual  
**System Version Status:** Research Prototype Ready for Demonstration (`RuleClassifier` Primary; ML Frozen Offline Reference Only)

---

## 1. End-to-End Runtime & Research Architecture

```mermaid
flowchart TD
    Cam["Webcam Index 0 or Video File (VideoInput)"] --> MP["MediaPipe FaceLandmarkerWrapper (478 Landmarks + Matrix)"]
    MP --> Feat["FeatureExtractor (EAR, MAR, Pitch/Yaw/Roll)"]
    Feat --> CalGate{"Personal Calibration? (NeutralCalibrator)"}
    CalGate -- "ACCEPTED Baseline" --> Pipe["TemporalAnalysisPipeline (30s Window, PERCLOS, Blinks, Yawns, Nods)"]
    CalGate -- "Uncalibrated / REJECTED" --> Pipe
    Pipe --> Rules["RuleClassifier (Hysteresis, UNKNOWN / POSSIBLE_SLEEP)"]
    Pipe --> MLGate{"Optional Advisory ML? (Default: ml_enabled = False, 1000 ms Throttle)"}
    Rules --> State["MonitoringService State Snapshot + MJPEG Frame"]
    MLGate -. "Advisory Telemetry Only" .-> State
    State --> UI["Loopback HTTP/MJPEG Dashboard (127.0.0.1:8050)"]
    State --> Store["SessionStore (CSV/JSON Numeric Summaries Only - No Raw Video)"]
```

### Offline Research vs Runtime Separation

```mermaid
flowchart LR
    UTA["UTA-RLDD Fold 1 (12 Participants, 36 Videos)"] --> Ext["extract_ml_features.py"]
    Ext --> V21["V2.1 Clean CSV (702w, 13 Features)"]
    V21 --> SGKF["Participant-Grouped SGKF / LOPO"]
    SGKF --> Ref["Frozen Offline ML Reference (V2.1 Random Forest)"]
    SGKF --> Exp["Isolated V2.2 Research (run_v2_2_experiment.py)"]
    Pilot["Stage A Pilot UI (outputs/calibration_pilot)"] -. "Strictly Isolated (Never Mixed With ML)" .-> Audit["Stage A Closure & Diagnostics"]
```

---

## 2. Clean Installation & Environment Verification

### Prerequisites

- Windows workstation (10/11), **Python `3.11.x`** (`3.11.9` verified)
- Standard UVC webcam (for live camera demonstration)
- Internet access once during setup to install wheels and fetch `models/face_landmarker.task`

### Step-by-Step Installation

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install exact verified package set
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
# Expected output: No broken requirements found.

# 3. Download official MediaPipe Face Landmarker float16 bundle (~3.76 MB)
.\.venv\Scripts\python.exe scripts/download_model.py

# 4. Run full environment + MediaPipe IMAGE/VIDEO smoke tests
.\.venv\Scripts\python.exe scripts/check_env.py

# 5. Optional physical camera test (requires camera access)
.\.venv\Scripts\python.exe scripts/check_env.py --check-webcam

# 6. Pre-flight UI checks without spawning HTTP sockets
.\.venv\Scripts\python.exe scripts/run_dashboard.py --check-only
.\.venv\Scripts\python.exe scripts/calibration_pilot/run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot
```

### Verified Package Versions in `.venv`

- `Python 3.11.9`
- `mediapipe 1.2.3`
- `opencv-contrib-python 5.0.0.93`
- `numpy 2.4.6`
- `pandas 3.1.1`
- `scikit-learn 1.9.1`
- `scipy 1.17.1`
- `matplotlib 3.11.2`
- `joblib 1.6.0`
- `pytest 9.2.0`

---

## 3. Core Module Map (`src/sleepwatch/`)

| Module / Package | Primary Symbols | Responsibility |
|---|---|---|
| `src/sleepwatch/config.py` | `SleepWatchConfig`, `TemporalConfig`, `VideoConfig`, `FaceLandmarkerConfig`, `MLConfig`, `DashboardConfig` | Immutable thresholds, landmark index groups, offline ML defaults (`MLConfig`), and dashboard `ml_inference_interval_ms=1000` (`DashboardConfig`). |
| `src/sleepwatch/video_io.py` | `VideoInput`, `VideoFrame`, `VideoInputError`, `bgr_to_rgb` | Deferred OpenCV `VideoCapture` opening, monotonic timestamps, clean shutdown, safe EOF/`None` read semantics. |
| `src/sleepwatch/face_landmarker.py` | `FaceLandmarkerWrapper`, `DetectedFace`, `FaceLandmarkerOutput`, `draw_face_landmarks` | MediaPipe Tasks `FaceLandmarker` wrapper for `IMAGE` and `VIDEO` tracking with facial transformation matrices. |
| `src/sleepwatch/features/` | `FeatureExtractor`, `FrameFeatures`, `calculate_ear`, `calculate_eye_features`, `calculate_mar`, `calculate_mouth_features`, `estimate_head_pose` | Per-frame bilateral EAR, MAR, and pitch/yaw/roll pose extraction with failure-mode flags. |
| `src/sleepwatch/calibration.py` | `NeutralCalibrator`, `CalibrationBaseline`, `CalibrationState`, `CalibrationResult` | Neutral baseline fitting with blink/mouth/pose gating, IQR outlier trimming, and `ACCEPTED` / `REJECTED` / `INSUFFICIENT_DATA` verdicts. |
| `src/sleepwatch/temporal/` | `TemporalAnalysisPipeline`, `TemporalTracker`, `WindowAnalyzer`, `BlinkDetector`, `YawnDetector`, `HeadNodDetector`, `calculate_perclos` | Rolling `30s` time-window statistics, PERCLOS (`< 80%` relative EAR threshold), blink rate/duration, yawns, and head nods independent of camera I/O. |
| `src/sleepwatch/classification/` | `RuleClassifier`, `AlertnessState`, `ClassificationResult` | Hysteresis-stabilized state transitions across `UNKNOWN`, `ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`. |
| `src/sleepwatch/dashboard/` | `MonitoringService`, `SleepWatchDashboardServer`, `SessionStore`, `SessionRecorder` | Non-blocking worker loop, MJPEG streaming (`/api/stream`), REST state/settings/history/CSV/JSON endpoints, loopback `127.0.0.1` binding. |
| `src/sleepwatch/ml/` | `feature_builder`, `preprocessing`, `data_splitter`, `train`, `evaluate`, `compare`, `predictor`, `phase4_2_v2_2_experiment` | Offline UTA-RLDD ML pipeline, `ZeroBlinkDurationImputer` legacy pickle safety, single-pass `MLPredictor` advisory inference, SGKF/LOPO evaluation. |

---

## 4. User Guide — Operating the Monitoring Dashboard

### Launching the Dashboard

```cmd
launch_sleepwatch.bat
```
or:
```powershell
.\.venv\Scripts\python.exe scripts/run_dashboard.py --port 8050
```

1. Wait for `Pre-Flight Check Passed` and open `http://127.0.0.1:8050` in a local browser.
2. Confirm top notice displays non-clinical research disclaimer and **`Inference Mode: RULE_BASED`** (`ml_enabled = False`).
3. **Probe / Select Camera:** Use camera selector (`0` default integrated webcam) and click **Start Monitoring**.
4. **Understand Initial Warmup (`UNKNOWN`):** During the first `10.0s` (`min_valid_observation_ms`), `RuleClassifier` intentionally holds **`UNKNOWN`** rather than jumping to conclusions from isolated frames.
5. **Interpret States:**
   - `ALERT`: Normal open-eye EAR, low PERCLOS, stable gaze/pose.
   - `SLIGHTLY_DROWSY` / `HIGHLY_DROWSY`: Elevated rolling PERCLOS, prolonged closures, yawns, or head nods exceeding temporal hysteresis thresholds.
   - `POSSIBLE_SLEEP`: Sustained continuous low-EAR closure with supporting cues — **heuristic warning only, non-diagnostic**.
   - `UNKNOWN`: Startup `< 10s`, excessive missing-face percentage, or `> 3.0s` continuous tracking loss.
6. **Stop & Export:** Click **Stop Monitoring**. Session summaries and time-series records save under `outputs/sessions/<session_id>/` and can be exported via UI buttons or `GET /api/sessions/<id>/export/csv` / `json`. **No raw `.avi` or `.mp4` video is ever recorded.**

### HTTP REST & MJPEG API Reference

- `GET /` & `/static/{asset}` — Single-page dashboard UI (`index.html`, `styles.css`, `app.js`).
- `GET /api/state` — Live monitoring state, current metrics, temporal summary, advisory ML status, and `last_error`.
- `GET /api/settings` — Current `ml_enabled` flag, active ML model, `ml_inference_interval_ms`, calibration status, and available models.
- `GET /api/stream` — Live `multipart/x-mixed-replace; boundary=frame` JPEG landmark overlay stream.
- `POST /api/monitoring/start` / `POST /api/monitoring/stop` — Start/stop camera acquisition cleanly.
- `GET /api/sessions` / `GET /api/sessions/{id}/export/csv` — Inspect and export persisted session logs.

---

## 5. User Guide — Isolated Stage A Pilot Acquisition UI

Although Stage A is formally **`CLOSED`** and Stage B is **on HOLD**, the isolated Stage A acquisition tool can still be inspected safely in read/check mode:

```powershell
.\.venv\Scripts\python.exe scripts/calibration_pilot/run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot
```

This tool writes only structured per-frame numeric features (`landmarks`/`EAR`/`MAR`/`pose`) and metadata into `outputs/calibration_pilot/`; it never touches `outputs/calibration/neutral_baseline.json` or ML datasets.

---

## 6. Reproducibility & Verification Guide

| Task | Exact Command | Notes |
|---|---|---|
| Environment + Model Check | `.\.venv\Scripts\python.exe scripts/check_env.py` | Verifies dependencies and MediaPipe IMAGE/VIDEO graph smoke frames. |
| Webcam Hardware Check | `.\.venv\Scripts\python.exe scripts/check_env.py --check-webcam` | Opens camera index `0` and verifies `640x480` RGB frame capture. |
| Performance Benchmark | `.\.venv\Scripts\python.exe scripts/benchmark_pipeline.py` | Measures synthetic MediaPipe FPS, `9,000`-frame temporal pipeline throughput, RSS growth, and concurrent `/api/state` latency. |
| Automated Test Suite | `.\.venv\Scripts\python.exe -m pytest -v` | Executes full regression, unit, schema, legacy pickle, V2.2, pilot, and dashboard test suite. |
| Re-run V2.2 Experiment | `.\.venv\Scripts\python.exe scripts/run_v2_2_experiment.py` | Reproduces Phase 4.2c offline feature comparison identically (`random_state=42`). |
| Evaluate Frozen ML Model | `.\.venv\Scripts\python.exe scripts/evaluate_ml.py --model-name random_forest --split-json outputs/ml/fold1_cv_split_assignments.json --fold 0` | Evaluates on held-out/CV fold test participants only. |
