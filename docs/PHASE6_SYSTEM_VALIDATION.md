# Phase 6 — System Validation, Optimization & Deployment

## 1. System Architecture Overview

SLEEPWATCH AI runs locally on Windows (Python 3.11 inside `.venv`) with all camera capture, MediaPipe landmark extraction, feature calculation, temporal aggregation, rule-based alertness classification, dashboard serving, and session persistence kept 100% on-device:

```text
launch_sleepwatch.bat / scripts/run_dashboard.py (Pre-flight readiness + directory setup)
  └─> SleepWatchDashboardServer (http://127.0.0.1:8050, ThreadingHTTPServer + MJPEG)
        └─> MonitoringService (single background worker + webcam lock)
              ├─> VideoInput (cv2.VideoCapture, monotonic timestamps, BGR -> RGB)
              ├─> FaceLandmarkerWrapper (models/face_landmarker.task, VIDEO mode)
              ├─> FeatureExtractor (left/right/avg EAR, MAR, solvePnP pitch/yaw/roll)
              ├─> CalibrationBaseline (outputs/calibration/neutral_baseline.json, optional)
              ├─> TemporalAnalysisPipeline
              │     ├─> TemporalTracker (rolling 60s history buffer, NaN/missing sanitization)
              │     ├─> BlinkDetector, YawnDetector, HeadNodDetector, WindowAnalyzer (30s window)
              │     └─> RuleClassifier (ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY, POSSIBLE_SLEEP, UNKNOWN)
              ├─> [Optional if trained artifacts exist] MLPredictor (disabled by default)
              └─> SessionRecorder -> SessionStore (atomic staged write to outputs/sessions/<id>/)
```

- **Primary Classifier:** Phase 3 `RuleClassifier` remains active and authoritative.
- **ML Status:** UTA-RLDD has **not** been downloaded and no real ML model exists under `models/ml/`. Optional ML toggles remain disabled until real training is completed.
- **Non-Medical & Privacy Guarantee:** Frames stay in volatile RAM and are discarded after annotation/inference. Raw video files (`.mp4`/`.avi`/etc.) are never recorded or uploaded.

---

## 2. End-to-End Validation Results

Full pipeline validation covered both automated integration tests ([tests/test_phase6_validation.py](../tests/test_phase6_validation.py)) and a real recorded physical-webcam Phase 5 user session ([outputs/sessions/session_20261123_114147_53fdd4/summary.json](../outputs/sessions/session_20261123_114147_53fdd4/summary.json)):

1. **Data Flow & Timestamp Monotonicity:** Strictly increasing millisecond timestamps flow end-to-end from `VideoInput` -> `FaceLandmarkerWrapper.detect_video` -> `FeatureExtractor` -> `TemporalAnalysisPipeline` -> `SessionRecorder`.
2. **Missing-Face & Invalid Metric Handling:** Lost tracking frames (`face_detected=False`) produce `None` metrics in `FrameFeatures`, serialize as JSON `null` in `/api/state` and JSON exports, display as `N/A` in the dashboard UI, and serialize as empty cells (`""`) in `timeline.csv` rather than fabricated `0.0` placeholders. Verified across both synthetic sequences and real session `timeline.csv` rows.
3. **Calibration & Hysteresis Preservation:** Valid personalized `CalibrationBaseline` profiles scale eye-closure/mouth-yawn/nod thresholds; rule transitions adhere to `escalation_persistence_ms`, `recovery_persistence_ms`, and `possible_sleep_persistence_ms`.
4. **Summary & Export Consistency:** Verified exact agreement between `MonitoringService` completion summaries, persisted `summary.json`/`timeline.csv`, `GET /api/sessions/<id>`, `GET /api/sessions/<id>/export/csv`, and `GET /api/sessions/<id>/export/json`.
5. **Real Physical-Webcam Evidence:** Existing local session `session_20261123_114147_53fdd4` (recorded earlier by the user via Phase 5) processed **823 frames over 59.672s (~13.79 FPS)**, achieved **91.36%** observation quality, tracked all 5 states (`UNKNOWN`, `ALERT`, `SLIGHTLY_DROWSY`, `POSSIBLE_SLEEP`, `HIGHLY_DROWSY`), recorded `5` blinks, `1` possible yawn, `2` prolonged closures, and exited cleanly via `stopped_by_user`.

---

## 3. Performance Profiling & Focused Optimizations

Profiling was performed on Windows (Python 3.11.9 `.venv`) using [scripts/benchmark_pipeline.py](../scripts/benchmark_pipeline.py) (`.\.venv\Scripts\python.exe scripts\benchmark_pipeline.py`) without altering any EAR, MAR, PERCLOS, blink, yawn, or head-nod math.

### Identified Bottlenecks & Applied Optimizations

1. **Repeated calibration file I/O in `/api/state` & `/api/stream`:**
   - *Before:* `MonitoringService.get_state_snapshot()` opened and JSON-parsed `neutral_baseline.json` on every call (`~0.728 ms` avg), and `/api/stream` called `get_state_snapshot()` every `30ms` while streaming.
   - *Fix:* Added stat-keyed calibration caching (`_get_cached_calibration_status()`) in [monitor_service.py](../src/sleepwatch/dashboard/monitor_service.py) and lightweight `is_streaming_active()` status checking + server shutdown wake-up in [server.py](../src/sleepwatch/dashboard/server.py).
2. **Double window scanning & NumPy allocation per frame in `WindowAnalyzer`:**
   - *Before:* `WindowAnalyzer.analyze()` fetched window samples twice (`get_window_samples()` + `compute_observation_stats()`) and called `np.mean()` 6 times per frame on tiny Python lists (`2.031 ms` avg, `3.544 ms` p95).
   - *Fix:* Passed pre-fetched `window_samples` cleanly into `TemporalTracker.compute_observation_stats()` and computed exact Python arithmetic means in a single pass inside [window_analyzer.py](../src/sleepwatch/temporal/window_analyzer.py).
3. **Unnecessary ML feature history maintenance in Rule-Based mode:**
   - *Fix:* Switched `frame_history` in `MonitoringService._run_loop` from `list.pop(0)` to `collections.deque` populated **only** when optional `ml_predictor` is active.

### Actual Measured Performance

| Workload / Stage | Baseline (Before) | Optimized (After) | Notes |
|---|---:|---:|---|
| MediaPipe init (`face_landmarker.task`) | `97.70 ms` | `77.46 ms` | Real `FaceLandmarkerWrapper` XNNPACK CPU |
| `bgr_to_rgb` (640×480) | `0.380 ms` | `0.290 ms` | OpenCV C++ conversion |
| MediaPipe `detect_video` (640×480 synthetic oval) | `3.603 ms` avg (`4.666 ms` p95) | `3.211 ms` avg (`3.895 ms` p95) | Blank/oval input triggers BlazeFace check only |
| `draw_face_landmarks` + JPEG encode (Q=80) | `2.750 + 1.005 ms` | `2.453 + 0.881 ms` | Throttled to `15 FPS` for MJPEG preview |
| `FeatureExtractor.extract` | `0.576 ms` | `0.604 ms` | EAR + MAR + `solvePnP` 478-pt face |
| `TemporalAnalysisPipeline.process` | `2.031 ms` (`3.544 ms` p95) | **`1.638 ms`** (`2.454 ms` p95) | **-19.3% avg / -30.8% p95** |
| `SessionRecorder.record` | — | `0.0095 ms` | ~10 microseconds/frame |
| `MonitoringService.get_state_snapshot()` | `0.728 ms` (`0.961 ms` p95) | **`0.184 ms`** (`0.278 ms` p95) | **~4.0x faster** via stat cache |
| In-process `GET /api/state` HTTP latency (idle/avg) | — | **`0.329 ms`** (`0.466 ms` p95) | Live concurrent at 27.8 FPS: `0.781 ms` avg |
| Paced 27.78 FPS live loop + 100ms `/api/state` polls | — | **6.8% CPU** (single-core equiv) | Unpaced 9,000-frame saturate: `98.8%` |
| Physical webcam end-to-end FPS (`session_20261123_114147_53fdd4`) | `13.79 FPS` (`823 frames / 59.67s`) | Hardware + real-face MediaPipe | Real user session before Phase 6 edits |
| Extended 9,000-frame (~297s) RSS RAM trajectory | `211.82 -> 214.19 MB` (3,600f) | `211.86 -> 215.66 MB` (9,000f) | Bounded (+3.80 MB over 5 simulated min) |
| Persistent session storage growth | `12.14 KB/min` (real 1m session) | `6.49 KB/min` (5m synthetic) | `~0.4–0.7 MB/hour`; zero video files written |

---

## 4. Reliability, Error Handling & Data Integrity

All 10 target failure & edge-case scenarios were inspected, hardened where gaps existed, and verified by automated tests:

1. **Webcam unavailable:** Returns clear error (`VideoInputError` / HTTP `503`), releases failed capture handle, transitions service to `ERROR`.
2. **Webcam disconnected mid-monitoring:** Worker closes video & landmarker cleanly, persists partial recorded frames (`stop_reason="camera_disconnected_or_stream_ended"`), sets `ERROR` banner message, and releases hardware.
3. **No face detected:** Publishes `face_detected=False`, keeps unavailable metrics as `None` (`N/A` in UI, empty string in CSV), transitions to `UNKNOWN` after `max_face_absent_ms`.
4. **Multiple faces detected:** Added `num_faces` and `multi_face_detected` telemetry plus a visible UI warning (`#multiFaceNotice`) when `num_faces > 1`, tracking primary face #1 safely without crashing.
5. **Missing or corrupted calibration JSON / unreadable binary:** `load_calibration()` now converts `(json.JSONDecodeError, UnicodeDecodeError, OSError)` into `CalibrationError`; monitoring falls back seamlessly to Phase 3 uncalibrated thresholds.
6. **Unexpected mid-session processing / save failure:** Pipeline exceptions are isolated cleanly inside `_run_loop`, preview drawing errors fall back to raw frames without terminating monitoring, session saves use atomic temporary staging directories (`..<session_id>.<hex>.tmp` -> replace), and `SessionStore` errors cannot leave `_status` stuck in `MONITORING`/`STOPPING`.
7. **Server shutdown while active/streaming:** `SleepWatchDashboardServer.shutdown()` signals `_shutdown_event`, terminating `/api/stream` handlers immediately, stopping the worker thread, and releasing camera/MediaPipe handles.
8. **Multiple repeated Start/Stop sessions:** Verified clean 3-cycle Start -> Stop transitions with unique `session_YYYYMMDD_HHMMSS_<hex>` IDs, balanced `open_count == close_count == 1`, zero cross-session state leakage, and non-overwriting history (`FileExistsError`).
9. **Session export errors & corrupted files:** Added `CorruptedSessionError` with strict validation of `summary.json` required fields and `timeline.csv` column schema (`TIMELINE_COLUMNS`); `list_sessions_report()` surfaces corrupted directories explicitly (`corrupted_sessions` warning banner in History); export routes return structured HTTP `422`/`404`/`400` JSON errors; UI `app.js` uses `fetch()` Blob downloads so failed exports show `#alertBanner` errors instead of silently downloading malformed files.
10. **ML model unavailable:** `models/ml/` stays empty -> `ml_available=False`, checkbox disabled in Settings, enable POST returns `400`, `RULE_BASED` runs normally.

---

## 5. Windows Deployment Approach

### Packaging Decision (`.venv` Pre-Flight Launcher vs Standalone PyInstaller EXE)

A **standalone EXE (`PyInstaller`) was evaluated and intentionally deferred** for this phase:
- **Technical rationale:** `mediapipe==1.2.3` bundles native C++ `_framework_bindings.pyd` modules, TFLite XNNPACK delegates, protobuf graphs, and an external `.task` binary alongside `opencv-contrib-python==5.0.0.93`. Bundling these cleanly requires adding PyInstaller into the verified `.venv` plus brittle native-binary hooks, risking environment breakage (`Phase 0` verified wheels).
- **Selected Reliable Solution:**
  - Root Windows launcher **[launch_sleepwatch.bat](../launch_sleepwatch.bat)** (double-clickable from File Explorer or CMD from any directory).
  - Pre-flight readiness checks in **[scripts/run_dashboard.py](../scripts/run_dashboard.py)** (`ensure_runtime_readiness()` + `--check-only` flag): automatically creates `outputs/sessions/`, `outputs/calibration/`, and `models/ml/`, verifies `mediapipe`/`cv2`/`numpy` imports, validates `models/face_landmarker.task` presence and minimum file size before binding the HTTP port, and catches port-conflict `OSError`s with clear instructions.
  - Preserves existing PowerShell `.venv\Scripts\Activate.ps1` workflows untouched.

---

## 6. Test Suite Verification

Executed inside `.venv` (`.\.venv\Scripts\python.exe -m pytest -v`):

- **Total Tests:** **59 passed, 0 failed, 0 skipped** (`23.75s`)
  - Phase 1 (`test_phase1_core.py`): 11 passed
  - Phase 2 (`test_phase2_features.py`): 14 passed
  - Phase 3 (`test_phase3_temporal.py`): 9 passed
  - Phase 4 (`test_phase4_ml.py`): 8 passed
  - Phase 5 (`test_phase5_dashboard.py`): 11 passed
  - Phase 6 (`test_phase6_validation.py`): 6 passed (mocked video/landmarker devices & in-process HTTP dispatch; separate from physical hardware verification)

---

## 7. Known Limitations

1. **No real ML dataset/model yet:** UTA-RLDD has not been downloaded; no real-data ML classifier has been trained in `models/ml/`. Inference remains `RULE_BASED`.
2. **Real vs synthetic FPS difference:** Synthetic MediaPipe benchmarking without full face mesh localization measured `~3.21 ms` (`146 FPS` max), whereas real physical webcam inference on a visible human face (`session_20261123_114147_53fdd4`) ran at **`13.79 FPS`** due to camera frame delivery cadence plus full 478-point landmark + blendshape + matrix graph computation.
3. **Browser DevTools visual automation check:** Automated Chrome DevTools attachment was unavailable on this machine (`DevToolsActivePort` inactive), so interactive browser inspection relies on HTTP/SPA integration checks plus the user's manual browser verification in Phase 5.
4. **Local single-user host:** Bound to `127.0.0.1` without user authentication; intended only for single-workstation academic operation.

---

## 8. Launch Commands & Recommended Next Steps

### Launch Commands

**Option A — Double-click / CMD Launcher:**
```cmd
launch_sleepwatch.bat
```

**Option B — PowerShell (`.venv` activated):**
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_dashboard.py --check-only
python scripts/run_dashboard.py
```

Optional CLI flags: `--port 8055`, `--camera-index 0`, `--no-browser`, `--check-only`.  
Verify performance anytime with: `python scripts/benchmark_pipeline.py`

### Recommended Next Steps
1. Perform a final manual check on your Windows laptop using `launch_sleepwatch.bat` with your physical webcam connected (test start/stop, multiple sessions, and CSV/JSON download buttons in the browser).
2. When ready to train experimental Phase 4 ML baselines, obtain the UTA-RLDD dataset locally under `data/raw/`, run `scripts/build_dataset_manifest.py`, `scripts/extract_ml_features.py`, and `scripts/train_ml_baselines.py`, then evaluate rule vs ML models using `scripts/compare_classifiers.py`.
