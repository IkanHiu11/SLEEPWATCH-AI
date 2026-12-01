# Phase 5 — SLEEPWATCH AI Dashboard & Session Analytics

## 1. Overview

Phase 5 adds a local dark-themed web dashboard and persistent session analytics layer to **SLEEPWATCH AI** while keeping Phase 1–4 detection, feature extraction, calibration, and rule-based classification intact.

- **Primary Classifier:** Phase 3 `RuleClassifier` (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`, `UNKNOWN`).
- **Optional ML Integration:** Phase 4 `MLPredictor` stays disabled by default and is only unlockable in Settings if a valid, schema-compatible model artifact exists under `models/ml/`.
- **Privacy & Disclaimer:** Processing runs locally in Python using the configured webcam; raw video is never recorded or uploaded. Outputs estimate visible facial cues for academic study only and are **not** medical diagnoses.

---

## 2. Framework Choice & Architecture

SLEEPWATCH AI uses Python's standard library **`http.server.ThreadingHTTPServer`** + **MJPEG** (`/api/stream`) paired with a local **HTML5 / CSS3 / Vanilla JS + Canvas2D** single-page application (`src/sleepwatch/dashboard/web/`), rather than introducing Streamlit/WebRTC or heavy GUI frameworks.

**Why this architecture:**
1. **Environment stability:** Adds zero third-party `pip` dependencies to `.venv`, avoiding wheel/ABI conflicts with `mediapipe==1.2.3`, `opencv-contrib-python==5.0.0.93`, `numpy==2.4.6`, and `pandas==3.1.1`.
2. **Single-camera ownership:** One background `MonitoringService` thread owns the `VideoInput` and `FaceLandmarkerWrapper` lifecycle, preventing concurrent webcam handle contention during browser refreshes or polling.
3. **Resilient local UI:** No external CDNs, cloud services, or WebRTC peer-negotiation failures. Works offline inside a standard desktop browser.

### Core Phase 5 Modules

| File | Responsibility |
|---|---|
| [src/sleepwatch/config.py](../src/sleepwatch/config.py) | Adds `SESSIONS_DIR` (`outputs/sessions/`) and `DashboardConfig` defaults (`host`, `port`, `stream_max_fps`, sampling & buffer bounds). |
| [src/sleepwatch/dashboard/session_store.py](../src/sleepwatch/dashboard/session_store.py) | `SessionRecorder`, `SessionSummary`, and `SessionStore` for deduplicated event tracking, chronological `session_YYYYMMDD_HHMMSS_<hex>` IDs, non-overwriting storage, history loading, and CSV/JSON exports. |
| [src/sleepwatch/dashboard/monitor_service.py](../src/sleepwatch/dashboard/monitor_service.py) | Thread-safe `MonitoringService`, camera availability probing when idle, `CalibrationStatus` inspection, and `MLPredictor` discovery without altering Phase 2/3 thresholds. |
| [src/sleepwatch/dashboard/server.py](../src/sleepwatch/dashboard/server.py) | `SleepWatchDashboardServer` exposing REST endpoints, MJPEG video streaming, static assets, and coordinated teardown on shutdown. |
| [src/sleepwatch/dashboard/web/](../src/sleepwatch/dashboard/web/index.html) | Dark UI (`index.html`, `styles.css`, `app.js`) implementing Sections A–G and four interactive Canvas2D charts. |
| [scripts/run_dashboard.py](../scripts/run_dashboard.py) | CLI entry point launching the server on `http://127.0.0.1:8050` with clean `Ctrl+C` cleanup. |

---

## 3. Data Flow (Webcam -> Dashboard -> Session History)

```text
VideoInput (webcam index)
  └─> FaceLandmarkerWrapper.detect_video(...)
        └─> FeatureExtractor.extract(...) -> FrameFeatures (EAR, MAR, Pitch, Yaw, Roll)
              └─> TemporalAnalysisPipeline.process(...) -> WindowSummary + RuleClassifier State
                    ├─> [Optional if enabled & model exists] MLPredictor.predict_from_window(...)
                    ├─> SessionRecorder.record(...) -> Timeline rows + deduplicated alerts
                    ├─> draw_face_landmarks(...) + JPEG encode -> /api/stream (MJPEG)
                    └─> Thread-safe state snapshot -> /api/state (UI live polling)

On Stop / Shutdown:
  VideoInput.close() + FaceLandmarkerWrapper.close()
    └─> SessionRecorder.finalize(stop_reason)
          └─> SessionStore.save_session(...) -> outputs/sessions/<session_id>/{summary.json, timeline.csv}
```

### HTTP API Endpoints

- `GET /`, `GET /static/<file>` — Local SPA HTML, CSS, JS assets.
- `GET /api/state` — Live status, camera connection, metrics (`None` serialized as JSON `null` and rendered as `N/A`), active state/explanation, recent chart samples, alerts, and last completed summary.
- `GET /api/stream` — Multipart JPEG live preview with overlaid facial contours & irises while active.
- `POST /api/monitoring/start`, `POST /api/monitoring/stop` — Start/stop monitoring lifecycle (`409` on duplicate start, `503` if camera/landmarker fails to open).
- `GET /api/settings`, `POST /api/settings` — View calibration/ML status; update camera index or optional ML selection while idle (`409` if monitoring is running, `400` on unavailable ML model or invalid camera index).
- `POST /api/cameras/probe` — Sequential camera device check across indices `0..3` when idle.
- `GET /api/sessions`, `GET /api/sessions/<id>` — List saved sessions newest-first or fetch full summary + timeline rows.
- `GET /api/sessions/<id>/export/csv`, `GET /api/sessions/<id>/export/json` — Download timeline CSV or complete JSON report.

---

## 4. Dashboard Sections (A–G)

- **A. Overview Strip:** Displays monitoring status (`IDLE`, `STARTING`, `MONITORING`, `STOPPING`, `ERROR`), camera state, face detection status, active alertness state pill, session timer, and active classifier mode (`Rule-Based` vs. experimental ML alongside Rule-Based).
- **B. Live Monitoring:** Webcam index selector, Start/Stop buttons, MJPEG annotated camera feed, FPS counter, active state badge, confidence score, rule explanation, and optional experimental ML readout.
- **C. Real-Time Metrics:** Displays `N/A` whenever face detection is lost or rolling temporal requirements (e.g., 10s valid observation for PERCLOS or blink rate) are not met. Includes Average/Left/Right EAR, MAR, 30s PERCLOS, Blinks (window & cumulative), Blink Rate/min, Average Blink Duration, Prolonged Closures, Possible Yawns, Head Nods, Pitch/Yaw/Roll, Observation Quality, and a live PERCLOS & EAR mini trend chart.
- **D. Alert System:** Displays legend badges for all 5 states (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`, `UNKNOWN`) and records chronological state transitions with timestamps, confidence, and rule explanations.
- **E. Session Analytics:** Summarizes total/valid/missing duration, observation quality %, average blink rate, yawns, nods, and prolonged closures alongside 4 Canvas2D charts:
  1. Alertness State Distribution (horizontal bar breakdown + percentages).
  2. Alertness Timeline (color-coded state timeline with hover inspection).
  3. PERCLOS Over Time (%) with gaps preserved whenever PERCLOS is `null`.
  4. Cumulative Blink Activity Over Time.
- **F. Session History:** Lists saved sessions from `outputs/sessions/`, loads any past session into Section E for inspection, and provides one-click CSV and JSON downloads without modifying earlier sessions.
- **G. Settings:** Configures camera index, probes indices `0..3` sequentially when idle, shows session storage path, manages optional Phase 4 ML inference (disabled when `models/ml/` is empty), and displays neutral calibration status with an explicit notice that EAR, MAR, PERCLOS, calibration medians, and Phase 3 rule thresholds cannot be silently altered from the UI.

---

## 5. Session Storage Schema

Each completed session (`frames_processed > 0`) is saved atomically into a unique folder under `outputs/sessions/<session_id>/`:

1. **`summary.json`:**
   - `schema_version` (`"1.0"`), `session_id`, `start_time_utc`, `end_time_utc`
   - `total_duration_ms`, `valid_observation_ms`, `missing_face_ms`, `observation_quality_pct`
   - `camera_index`, `inference_mode`, `ml_model_name`, `calibrated`, `frames_processed`
   - `state_durations_ms`, `state_percentages`
   - `total_blinks`, `blink_rate_per_min` (`null` if valid observation < 10s), `possible_yawns`, `head_nods`, `prolonged_closures`
   - `alert_events`, `stop_reason`, `non_medical_disclaimer`

2. **`timeline.csv`:**
   - Columns (`TIMELINE_COLUMNS`): `timestamp_ms`, `elapsed_sec`, `face_detected`, `average_ear`, `left_ear`, `right_ear`, `mar`, `pitch`, `yaw`, `roll`, `perclos`, `blink_count_window`, `cumulative_blinks`, `cumulative_yawns`, `cumulative_nods`, `cumulative_prolonged_closures`, `alertness_state`, `rule_confidence`, `explanation`, `ml_predicted_label`, `ml_max_probability`.
   - Unavailable measurements are serialized as empty cells (`""`) rather than fabricated zeros.

---

## 6. How to Launch & Test

From the project root in PowerShell with `.venv` activated:

```powershell
# Launch the local dashboard (opens browser at http://127.0.0.1:8050)
python scripts/run_dashboard.py

# Optional flags
python scripts/run_dashboard.py --port 8055 --camera-index 0 --no-browser
```

Run automated tests (no physical webcam required):

```powershell
# Run Phase 5 dashboard tests
pytest tests/test_phase5_dashboard.py -v

# Run full Phase 1-5 test suite
pytest -v
```

---

## 7. Known Limitations

- **No trained ML model yet:** `models/ml/` contains no real-data trained model artifact, so ML inference remains unavailable/disabled until Phase 4 training is run on an external dataset (such as UTA-RLDD).
- **Single local workstation target:** Bound to `127.0.0.1` without authentication; intended for single-user local execution rather than multi-user remote hosting.
- **No live calibration wizard in browser:** Uses an existing calibration profile at `outputs/calibration/neutral_baseline.json` (generated via `scripts/test_phase2_features.py`) or Phase 3 fallback thresholds if uncalibrated.
- **Lighting & occlusion sensitivity:** Low lighting, extreme head yaw, or reflections can trigger missing-face/unreliable intervals (`UNKNOWN` state).
