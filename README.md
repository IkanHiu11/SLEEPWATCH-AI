# SLEEPWATCH AI

**Non-Clinical Research Prototype for Real-Time Alertness & Meeting Fatigue Monitoring**

> [!IMPORTANT]
> **Academic Scope & Clinical Disclaimer**  
> SLEEPWATCH AI is an academic software and research prototype designed for real-time webcam monitoring of observable alertness cues (eye aspect ratio, mouth aspect ratio, head pose, blinks, prolonged closures, yawns, and head nods). It is **NOT** a medical device, **NOT** a clinical diagnostic tool, **NOT** a substitute for polysomnography or clinical sleep evaluation, and **NOT** validated or certified for safety-critical drowsiness detection (including driving or industrial control). **`POSSIBLE_SLEEP`** is strictly a heuristic warning threshold triggered by sustained eye closure and related visual cues—it does not detect physiological sleep.  
> **Stage B Pilot Data Collection is on HOLD / NOT AUTHORIZED**, and **no ML model is approved for automated production decisions** (`NO_ML_MODEL_APPROVED_FOR_PRODUCTION_DECISIONS`).

---

## 1. Final Project Status Snapshot

| Subsystem | Final Status | Key Verified Evidence |
|---|---|---|
| **Core Vision & Temporal Pipeline (Phases 1–3)** | Complete & Operational | `VideoInput` -> `FaceLandmarkerWrapper` (478 landmarks + transformation matrix) -> `FeatureExtractor` -> `NeutralCalibrator` -> `TemporalAnalysisPipeline` -> hysteresis-stabilized `RuleClassifier` (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`, `UNKNOWN`). |
| **Monitoring Dashboard & Session Store (Phases 5–6)** | Complete & Verified | Loopback HTTP + MJPEG server (`127.0.0.1`, port `8050` default), default **`ml_enabled = False`** (`RULE_BASED` primary decision maker), `1,000 ms` ML advisory throttling (`ml_inference_interval_ms`), camera disconnect `ERROR` handling, graceful shutdown, and CSV/JSON session exports under `outputs/sessions/`. |
| **Calibration Pilot & Stage A (Phase 4.9–4.1.10)** | **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`** | `6` completed recordings across `4` recorded IDs (`3–4` biological participants due to unresolved `P004` identity), `2,478` observations (`2,120` valid measurements, `85.55%`), `0` corrupted directories, `0` raw `.avi`/`.mp4` video files, `4` ACCEPTED / `2` REJECTED calibrations; **`Stage B` remains on HOLD / NOT AUTHORIZED**. |
| **ML Research & Model Selection (Phases 4, 4.2b–4.2d)** | **Research Frozen** (`NO_ML_MODEL_APPROVED_FOR_PRODUCTION_DECISIONS`) | UTA-RLDD Fold 1 grouped evaluation (`12` participants, `36` videos): **`V1`** is retained solely as a leaked historical artifact; **`V2.1`** (`13` independent features, RF Video Acc `0.4167`, Macro F1 `0.4182`) is the **frozen offline reference**; **`V2.2`** is an isolated offline compact-feature research experiment only. |
| **Smart Audio & Offline Voice Alerts (Phases 7.1–7.5)** | Complete & Verified | Decoupled `AlertStateManager` + non-blocking `AudioEngine` (`WinsoundAudioBackend` tones) + local offline Windows `System.Speech` SAPI announcements (`WindowsSapiSpeechAnnouncer`); disabled by default (`audio_enabled = False`, `speech_enabled = False`, `muted = False`), driven strictly by authoritative `RuleClassifier` (`HIGHLY_DROWSY` / `POSSIBLE_SLEEP`), live dashboard `/api/audio*` controls without camera restart. |

---

## 2. Clean Installation & Environment Setup (Python 3.11)

Verified environment: **Windows**, **Python `3.11.9`**, isolated virtual environment `.venv`.

### 2.1 Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

> [!NOTE]
> `pyproject.toml` configures pytest (`pythonpath = ["src"]`, `testpaths = ["tests"]`). Standalone scripts in `scripts/` insert `src/` onto `sys.path` directly, so no editable install is required beyond installing `requirements.txt`.

### 2.2 Download Required MediaPipe Face Landmarker Bundle

```powershell
.\.venv\Scripts\python.exe scripts/download_model.py
```

Expected local asset: `models/face_landmarker.task` (`3,758,596` bytes; git-ignored, fetched directly from Google Storage).

### 2.3 Verify Environment, Webcam, and Launch Pre-Flight Checks

```powershell
# Verify Python packages, MediaPipe model, and IMAGE/VIDEO smoke tests
.\.venv\Scripts\python.exe scripts/check_env.py

# Optional: verify physical webcam index 0 capture (640x480)
.\.venv\Scripts\python.exe scripts/check_env.py --check-webcam

# Verify dashboard startup pre-flight without opening server/webcam
.\.venv\Scripts\python.exe scripts/run_dashboard.py --check-only

# Verify isolated Stage A pilot acquisition UI pre-flight
.\.venv\Scripts\python.exe scripts/calibration_pilot/run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot
```

---

## 3. Running SLEEPWATCH AI

### Option A — Windows Batch Launcher

```cmd
launch_sleepwatch.bat
```

Checks for `.venv`, runs startup readiness checks inside `scripts/run_dashboard.py`, and launches the local monitoring dashboard at `http://127.0.0.1:8050` (accepts pass-through flags such as `--port 8055` or `--check-only`).

### Option B — PowerShell CLI Launcher

```powershell
.\.venv\Scripts\python.exe scripts/run_dashboard.py
```

Useful options: `--host 127.0.0.1`, `--port 8050`, `--camera-index 0`, `--no-browser`, `--check-only`.

### Operational Behavior & Privacy Guarantees

- **Primary Inference Mode (`RULE_BASED`):** Starts with `ml_enabled = False` and keeps rule-based temporal classification as the sole primary decision source (`UNKNOWN`, `ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`).
- **ML Advisory Role:** Optional ML predictions (`models/ml/logistic_regression` or `random_forest`) are disabled by default, throttled (`ml_inference_interval_ms = 1000`), and displayed strictly as secondary advisory telemetry when enabled.
- **Privacy by Design:** Only loopback `127.0.0.1` HTTP binding; raw webcam video is **never** written to `.avi` or `.mp4` files. Session logs save only numeric/JSON/CSV summaries under `outputs/sessions/`.
- **Fail-Closed Handling:** Insufficient valid window time (`< 10s`), high missing-face percentage, or face dropout (`> 3s` absent) transitions safely to `UNKNOWN`. Camera stream disconnect triggers `status = "ERROR"`, closes hardware capture cleanly, and preserves session history.
- **Smart Audio & Offline Voice Defaults (`RULE_BASED`-Only):** Audio tones (`audio_enabled = False`) and offline Windows SAPI spoken guidance (`speech_enabled = False`) start disabled by default (`muted = False`) and react solely to authoritative `RuleClassifier` alerts (`HIGHLY_DROWSY -> WARNING`, `POSSIBLE_SLEEP -> CRITICAL`); `ALERT`, `SLIGHTLY_DROWSY`, `UNKNOWN`, camera disconnects, mutes, and disables silence playback immediately. ML predictions never trigger audio.

---

## 4. Repository Architecture & Key Documentation

```text
SLEEPWATCHAI/
├── launch_sleepwatch.bat               # Windows one-click launcher
├── pyproject.toml                      # Project metadata & pytest configuration
├── requirements.txt                    # Verified Python 3.11 dependencies
├── models/
│   ├── face_landmarker.task            # MediaPipe FaceLandmarker float16 asset (downloaded)
│   └── ml/                             # Frozen V1 & V2.1 offline ML artifacts (advisory/reference only)
├── scripts/
│   ├── run_dashboard.py                # Primary local monitoring dashboard launcher
│   ├── check_env.py                    # Environment & webcam hardware diagnostic
│   ├── benchmark_pipeline.py           # MediaPipe, temporal pipeline & HTTP state benchmark
│   ├── download_model.py               # MediaPipe model downloader
│   ├── evaluate_ml.py                  # Held-out & grouped-CV ML evaluator
│   ├── compare_classifiers.py          # RuleClassifier vs saved ML comparator
│   ├── run_v2_2_experiment.py          # Isolated Phase 4.2c V2.2 offline runner
│   └── calibration_pilot/              # Isolated Phase 4.1.9/4.1.10 pilot UI (metadata/CSV only)
├── src/sleepwatch/
│   ├── config.py                       # Thresholds, audio/ML defaults, and validators
│   ├── video_io.py                     # OpenCV VideoCapture wrapper & BGR->RGB conversion
│   ├── face_landmarker.py              # MediaPipe FaceLandmarkerWrapper (IMAGE/VIDEO)
│   ├── features/                       # EAR, MAR, and SolvePnP/matrix head pose extraction
│   ├── calibration.py                  # NeutralCalibrator (pose/blink gating & outlier trimming)
│   ├── temporal/                       # Rolling tracker, PERCLOS, blink/yawn/nod detectors, pipeline
│   ├── classification/                 # Hysteresis-stabilized RuleClassifier & AlertnessState
│   ├── audio/                          # AlertStateManager, AudioEngine, WAV tones & offline SAPI speech
│   ├── dashboard/                      # MonitoringService, ThreadingHTTPServer, SessionStore, Web UI
│   └── ml/                             # UTA-RLDD manifest, V1/V2.1/V2.2 schemas, SGKF/LOPO eval
├── tests/                              # 163 automated tests covering Phases 1–7.4 & 4.2b/4.2c
└── outputs/
    ├── final_project/                  # Final packaging, architecture/guide, defense & Phase 7.1–7.5 reports
    ├── ml/phase4_10_stage_a/           # Stage A Limited Technical Pilot closure & quality reviews
    ├── ml/phase4_2_ml_development/     # Phase 4.2 ML audit & 4.2b runtime hardening report
    ├── ml/phase4_2_v2_2/               # Phase 4.2c isolated V2.2 experiment report & outputs
    └── ml/phase4_2d_final_selection/   # Phase 4.2d frozen ML model selection, card & limitations
```

### Detailed Final Project Documents

- **[System Architecture, Installation & User Guide](outputs/final_project/system_architecture_and_user_guide.md)** — End-to-end architecture diagrams, module contracts, setup, dashboard usage, and reproducibility instructions.
- **[Academic Defense Package](outputs/final_project/academic_defense_package.md)** — Methodology evolution (`V1 -> V2.1 -> V2.2 -> Stage A -> Phase 4.2d`), verified benchmark & evaluation tables, scope boundaries, and examiner Q&A.
- **[Final Project Readiness Report](outputs/final_project/final_project_readiness_report.md)** — Complete verification audit across environment, live webcam, MediaPipe, HTTP/MJPEG dashboard, disconnect/shutdown, Stage A closure, ML freeze, and `pytest`.
- **[Phase 4.2d Final ML Selection](outputs/ml/phase4_2d_final_selection/final_ml_model_selection_report.md)**, **[ML Model Card](outputs/ml/phase4_2d_final_selection/final_ml_model_card.md)**, and **[ML Limitations](outputs/ml/phase4_2d_final_selection/final_ml_limitations.md)**.
- **[Stage A Closure Signoff](outputs/ml/phase4_10_stage_a/stage_a_closure_signoff.md)** and **[Stage A Limitations](outputs/ml/phase4_10_stage_a/stage_a_limitations.md)**.

---

## 5. Frozen ML & Stage A Research Summary

### 5.1 ML Experimental Findings (UTA-RLDD Fold 1, `12` Participants, `36` Videos)

| Model / Experiment | Protocol & Features | Video Accuracy | Video Macro F1 | Highly-Drowsy -> Alert | Research Status |
|---|---|---|---|---|---|
| **V1 Random Forest** | Leaked window-level baseline (`17` features) | `0.4167` | `0.3956` | `3 / 12` | Historical baseline only (contaminated split) |
| **V1 Logistic Regression** | Leaked window-level baseline (`17` features) | `0.4722` | `0.4735` | `3 / 12` | Historical baseline only (contaminated split) |
| **V2.1 Random Forest (Frozen Ref)** | Participant-grouped SGKF (`13` clean features) | **`0.4167`** | **`0.4182`** | **`2 / 12`** | **Frozen Offline ML Reference** (`CM = [[6,4,2],[5,4,3],[2,5,5]]`) |
| **V2.1 Matched V1-Split RF** | V2.1 features re-run on V1 split | `0.4167` | `0.4181` | `2 / 12` | Confirms minimal metric shift under clean features |
| **V2.2 Config B RF** | `sgkf_v21_primary` (exploratory compact set) | `0.4722` | `0.4375` | `5 / 12` | Exploratory only — did not beat constrained V2.1 RF on `sgkf_fold1_canonical` or `lopo_supplementary`, higher dangerous `HD -> ALERT` errors |

- **Final Decision (`final_ml_decision.json`):** **`NO_ML_MODEL_APPROVED_FOR_PRODUCTION_DECISIONS`**. All tested ML models hover around `~41.7%–47.2%` across `12` UTA-RLDD participants, with elevated `HIGHLY_DROWSY -> ALERT` confusion on compact schemas. `RuleClassifier` remains the sole production classifier.

### 5.2 Stage A Technical Pilot Closure (`outputs/ml/phase4_10_stage_a/`)

- **Designation:** **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`**
- **Recorded Corpus:** `6` recordings across `4` participant IDs (`P001` x2 sessions, `P002` x1, `P003` x2 camera-position runs `laptop_low` vs `eye_level`, `P004` x1 unconfirmed biological identity -> true count `3–4` participants).
- **Integrity & Privacy:** `2,478` observations, `2,478` valid timestamps, `2,120` valid measurements (`85.55%`), `0` corrupted directories, `0` raw `.avi`/`.mp4` video files, `4` calibration `ACCEPTED` and `2` `REJECTED`.
- **Disposition:** Stage A pilot data is strictly diagnostic/observational and **never** merged into ML training; **Stage B remains on HOLD / NOT AUTHORIZED**.

---

## 6. Verification, Benchmarks & Reproducibility Commands

### Automated Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified test suite scope (`163` automated tests across `tests/test_phase1_core.py` through `tests/test_phase7_4_voice_alerts.py`, including Phase 4.2b/4.2c hardening/experiment suites and Smart Audio Alert Phases 7.1–7.4) is documented in `outputs/final_project/phase7_5_final_validation_report.md` and `outputs/final_project/final_project_readiness_report.md`.

### Performance Benchmark

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_pipeline.py
```

### Offline ML Evaluation & Isolated V2.2 Experiment

```powershell
# Re-run isolated Phase 4.2c V2.2 experiment cleanly under outputs/ml/phase4_2_v2_2/
.\.venv\Scripts\python.exe scripts/run_v2_2_experiment.py

# Evaluate frozen V1/V2.1 bundle on a specific participant-disjoint split
.\.venv\Scripts\python.exe scripts/evaluate_ml.py --model-name random_forest --split-json outputs/ml/fold1_cv_split_assignments.json --fold 0
.\.venv\Scripts\python.exe scripts/compare_classifiers.py --model-name random_forest --split-json outputs/ml/fold1_cv_split_assignments.json --fold 0
```

---

## 7. License & Third-Party Notices

- **Original Code & Documentation**: Released under the [MIT License](LICENSE).
- **Third-Party Packages**: Installed externally via `requirements.txt` (`mediapipe`, `opencv-contrib-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pytest`) under their respective open-source licenses; no third-party binaries or wheels are redistributed inside this repository.
- **Pretrained Assets & Datasets**: Google MediaPipe `face_landmarker.task` and academic datasets (**UTA-RLDD**, **YawDD**, **NTHU-DDD**) are **not** covered by the MIT License and are **not** included in this repository. Users must obtain those resources independently from upstream providers and comply with all original license terms and citation obligations.
