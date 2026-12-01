# SLEEPWATCH AI

An academic computer vision and temporal modeling prototype for real-time seated webcam attentiveness and visible drowsiness indicator estimation using MediaPipe Face Landmarker, OpenCV, and Scikit-learn.

> **Research & Non-Medical Disclaimer**
> - SLEEPWATCH AI is an educational and research software prototype — **not a clinically validated diagnostic or medical device**, and not an overnight polysomnography or sleep-staging system.
> - **Rule-based temporal monitoring remains the primary monitoring approach.**
> - **UTA-RLDD Fold1 is only a partial dataset subset** used in exploratory experiments; existing ML results are **exploratory only** and do not establish cross-subject or real-world meeting generalization.
> - **Calibration thresholds have not been approved for optimization**, and production calibration constants remain frozen pending authentic multi-subject pilot evidence.
> - The **Phase 4.1.9 calibration pilot infrastructure is strictly separate from production monitoring** and does not automatically load pilot recordings into live monitoring.

---

## 1. Project Overview

**SLEEPWATCH AI** estimates visible facial and behavioral alertness cues (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`, `POSSIBLE_SLEEP`, `UNKNOWN`) locally on a desktop or laptop webcam without uploading video or telemetry to cloud services. Its runtime emphasizes temporal integrity (millisecond interval clipping, explicit missing-face propagation without zero-imputation), interpretable rule-based hysteresis classification, and transparent audit tooling for studying calibration and cross-subject generalization limits.

## 2. Project Objectives

1. **Real-Time Interpretable Monitoring**: Track bilateral Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), 3D-to-2D head pose (pitch, yaw, roll via `solvePnP`), PERCLOS, blink dynamics, yawning cues, and head nods over sliding 30-second temporal windows.
2. **Local Privacy-First Analytics**: Keep all video frame capture, inference, session timelines, and optional pilot calibration acquisition 100% on-device.
3. **Rigorous ML & Calibration Auditing**: Prevent temporal leakage, participant leakage, proxy-calibration contamination, and missing-data distortion through Schema `V2.1` separation of calibration-independent vs. baseline-dependent features (`NaN` when uncalibrated).
4. **Controlled Empirical Calibration Readiness**: Provide isolated acquisition and exploratory quality reporting (`scripts/calibration_pilot/`) so authentic participant neutral-baseline captures can be studied before making any production threshold changes.

## 3. Main Features

- **Geometric Facial Extraction (`src/sleepwatch/features/`)**: 6-point left/right/average EAR, inner-lip MAR, and canonical 6-point `solvePnP` head pose estimation returning explicit `None` when landmarks or tracking fail.
- **Interval-Bounded Temporal Pipeline (`src/sleepwatch/temporal/`)**: Rolling time-window history (`TemporalTracker`), hysteresis-gated `BlinkDetector`, `YawnDetector`, `HeadNodDetector`, time-weighted `PERCLOSCalculator`, and `WindowAnalyzer`.
- **Authoritative Rule Classifier (`src/sleepwatch/classification/`)**: Deterministic 5-state classification (`RuleClassifier`) with escalation/recovery persistence timers and explicit `UNKNOWN` gating on excessive face dropout or short valid observation time.
- **Local Web Dashboard & Session History (`src/sleepwatch/dashboard/`)**: Standard-library `ThreadingHTTPServer` + MJPEG preview stream + Vanilla HTML/CSS/JS analytics UI with 4 live/post-session Canvas2D charts and atomic CSV/JSON exports.
- **ML Benchmarking & Generalization Audits (`src/sleepwatch/ml/`)**: Participant-disjoint `StratifiedGroupKFold` training/evaluation scripts, Schema `V1` / `V2.0` / `V2.1` extraction, and experimental baselines kept off by default in production.
- **Personal Calibration & Integrity Tooling (`src/sleepwatch/calibration.py`)**: Multi-stage MAD outlier-filtered neutral calibration with separated accepted-reference vs. continuous-pose-oscillation checks, time-and-sample progress tracking (`CalibrationProgress`), and detailed stability diagnostics.
- **Isolated Pilot Acquisition Tool (`scripts/calibration_pilot/`)**: Standalone UI (`run_pilot_ui.py`), CLI capture (`acquire.py`), and quality analyzer (`analyze.py`) supporting anonymous IDs, Stage A/Stage B separation, repeat sessions, monotonic timestamp audit logs, and opt-in-only local consent controls.

## 4. System Architecture

### Production Live Monitoring Flow (`src/sleepwatch/`)

```text
launch_sleepwatch.bat / scripts/run_dashboard.py (Pre-flight readiness & directory setup)
  └─> SleepWatchDashboardServer (http://127.0.0.1:8050, ThreadingHTTPServer + MJPEG)
        └─> MonitoringService (single worker thread + exclusive webcam ownership)
              ├─> VideoInput (OpenCV VideoCapture, monotonic ms clock, BGR -> RGB)
              ├─> FaceLandmarkerWrapper (models/face_landmarker.task, VIDEO mode)
              ├─> FeatureExtractor (left/right/avg EAR, MAR, solvePnP pitch/yaw/roll)
              ├─> CalibrationBaseline (read-only optional outputs/calibration/neutral_baseline.json)
              ├─> TemporalAnalysisPipeline (30s sliding window, Blink/Yawn/HeadNod/PERCLOS)
              ├─> RuleClassifier [Primary Classifier: ALERT..POSSIBLE_SLEEP..UNKNOWN]
              ├─> [Optional Experimental Off by Default] MLPredictor (models/ml/*)
              └─> SessionRecorder -> SessionStore (atomic local CSV/JSON to outputs/sessions/)
```

### Isolated Calibration Pilot Flow (`scripts/calibration_pilot/`)

```text
scripts/calibration_pilot/run_pilot_ui.py (http://127.0.0.1:8055) / acquire.py
  └─> PilotAcquisitionService (separate lifecycle, never auto-loaded by MonitoringService)
        ├─> Reuses VideoInput, FaceLandmarkerWrapper, FeatureExtractor
        ├─> Shadow Read-Only Observer: NeutralCalibrator (diagnostic comparison only)
        ├─> TimestampAuditTracker (logs duplicate/non-monotonic/invalid timestamps without silent discard)
        └─> PilotStorage + Analyzer -> outputs/calibration_pilot/participants/Pxxx/sessions/Sxxx/recordings/Rxxx/
```

## 5. Technologies Used

- **Language Runtime**: Python `3.11` (`>=3.11,<3.12`)
- **Vision & Landmarks**: MediaPipe Tasks Face Landmarker (`mediapipe>=0.10.14`, OpenCV via `opencv-contrib-python` bundled with MediaPipe)
- **Numerical & ML Tooling**: NumPy (`>=1.26.0`), Pandas (`>=2.1.0`), Scikit-learn (`>=1.4.0`), Matplotlib (`>=3.8.0`)
- **Web Interface**: Python standard-library `http.server.ThreadingHTTPServer`, MJPEG streaming, Vanilla HTML5/CSS3/ES6 + Canvas2D (zero external frontend frameworks or CDNs)
- **Testing**: `pytest>=8.0.0` (headless synthetic streams and in-process HTTP dispatch tests)

## 6. Project Directory Structure

```text
SLEEPWATCHAI/
├── launch_sleepwatch.bat          # Windows double-click launcher targeting .venv
├── pyproject.toml                 # Package & pytest configuration (Python 3.11)
├── requirements.txt               # Core dependencies (keeps cv2 namespace clean on Windows)
├── README.md                      # Project overview, setup, limitations & disclaimers
├── .gitignore                     # Excludes raw data, model binaries, sessions, logs, local paths
├── src/sleepwatch/
│   ├── __init__.py                # Package version (0.1.0)
│   ├── config.py                  # Config dataclasses & frozen calibration/temporal settings
│   ├── video_io.py                # OpenCV camera/video wrapper with monotonic timestamps
│   ├── face_landmarker.py         # MediaPipe FaceLandmarker Tasks API wrapper
│   ├── calibration.py             # NeutralCalibrator, MAD filtering, CalibrationProgress
│   ├── features/                  # eye_features.py, mouth_features.py, head_pose.py, feature_extractor.py
│   ├── temporal/                  # pipeline.py, blink/yawn/head_nod detectors, perclos.py, window_analyzer.py
│   ├── classification/            # RuleClassifier (primary rule-based alertness classifier)
│   ├── ml/                        # Schema V1/V2/V2.1 feature_builder, splitter, train, evaluate, predictor
│   └── dashboard/                 # monitor_service.py, server.py, session_store.py, web/*
├── scripts/
│   ├── download_model.py          # Downloads official MediaPipe face_landmarker.task bundle
│   ├── check_env.py               # Verifies Python, packages, and Face Landmarker load
│   ├── run_dashboard.py           # Launches production local web dashboard (127.0.0.1:8050)
│   ├── benchmark_pipeline.py      # Measures CPU, memory & frame latency metrics
│   ├── build_dataset_manifest.py  # Inspects & builds UTA-RLDD local video manifest
│   ├── extract_ml_features.py     # Extracts Schema V1/V2/V2.1 window CSVs & metadata
│   ├── train_ml_baselines.py      # Trains local baseline Logistic Regression & Random Forest models
│   ├── run_phase4_5_v2_1.py       # Runs Schema V2.1 5-fold grouped CV baseline experiment
│   ├── run_phase4_6_generalization_audit.py  # Variance decomposition & bias audit script
│   └── calibration_pilot/         # Isolated Phase 4.1.9 calibration pilot UI, CLI & analyzer
│       ├── run_pilot_ui.py        # Launches local Pilot Acquisition UI (127.0.0.1:8055)
│       ├── acquire.py             # CLI calibration capture utility
│       ├── analyze.py             # Standalone exploratory quality report generator
│       ├── analyzer.py, capture.py, models.py, server.py, storage.py, web/*
├── tests/                         # 120 automated tests (Phases 1–6 + 4.8 + 4.9, no webcam needed)
├── docs/                          # Phase 4 methodology/dataset audits, Phase 5 UI, Phase 6 validation
├── data/                          # Raw datasets, manifests & extracted feature tables (gitignored)
│   ├── raw/                       # Place local UTA-RLDD videos manually (never committed)
│   ├── manifests/                 # Local generated video manifests (ignored)
│   └── processed/                 # Local derived feature CSVs & metadata JSONs (ignored)
├── models/                        # Downloaded .task model & trained .joblib binaries (ignored)
└── outputs/
    ├── ml/                        # Clean research reports, audit CSVs & evaluation plots
    ├── sessions/                  # Local live monitoring sessions (gitignored)
    ├── calibration/               # Personal neutral_baseline.json (gitignored)
    └── calibration_pilot/         # Isolated pilot participant captures & summaries (gitignored)
```

## 7. Installation Instructions

### Prerequisites
- **Python `3.11`** (strictly `>=3.11,<3.12`; official `mediapipe` Windows wheels do not support Python `3.13`).
- Local desktop webcam (only required for live webcam capture; all `120` automated tests run headless without camera hardware).

### Environment & Model Setup (Windows PowerShell)

```powershell
# 1. Create and activate the Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Verify Python interpreter inside .venv
python -c "import sys; print(sys.executable); print(sys.version)"

# 3. Install dependencies without upgrading/adding conflicting opencv-python packages
#    (mediapipe bundles opencv-contrib-python; installing opencv-python separately can corrupt cv2 on Windows)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check

# 4. Download the official MediaPipe Face Landmarker model bundle (~3.6 MB) into models/
python scripts/download_model.py

# 5. Run environment & model verification
python scripts/check_env.py
```

If using editable package installation with `pyproject.toml`:
```powershell
python -m pip install --no-deps -e .
```

### Optional Local ML Artifact Regeneration
Large datasets (`data/raw/`) and trained `.joblib` binaries (`models/ml/`) are excluded from Git. To reproduce the local dataset manifest, feature CSVs, and exploratory models after downloading UTA-RLDD locally:
1. Place UTA-RLDD Fold directories manually under `data/raw/uta_rldd/` (for academic research use only under the dataset authors' license).
2. Inspect and build manifest: `python scripts/build_dataset_manifest.py --inspect-only --input-dir data/raw/uta_rldd` then `python scripts/build_dataset_manifest.py`.
3. Extract Schema `2.1` uncalibrated features: `python scripts/extract_ml_features.py --schema-version 2.1 --target-fps 15`.
4. Run exploratory grouped CV evaluation: `python scripts/run_phase4_5_v2_1.py` (or V1 baselines via `scripts/train_ml_baselines.py`).

## 8. How to Launch the Application

### Production Rule-Based Dashboard (`http://127.0.0.1:8050`)

- **Windows Launcher**: Double-click [launch_sleepwatch.bat](launch_sleepwatch.bat).
- **PowerShell CLI**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  python scripts/run_dashboard.py --check-only   # Pre-flight readiness check
  python scripts/run_dashboard.py                # Starts local UI & opens browser
  ```
  Useful flags: `--no-browser`, `--port 8050`, `--camera-index 0`. Press `Ctrl+C` cleanly to release camera and close resources.

### Calibration Pilot Acquisition UI (`http://127.0.0.1:8055`)

Strictly isolated from the production monitoring dashboard (for research pilot collection only):
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/calibration_pilot/run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot
python scripts/calibration_pilot/run_pilot_ui.py
```

## 9. How to Run Tests & Benchmarks

No physical webcam is required for verification:

```powershell
# Run complete automated suite (120 tests across Phases 1–6, 4.8, and 4.9)
.\.venv\Scripts\python.exe -m pytest -v

# Run reproducible performance, CPU, memory, and dashboard HTTP latency benchmark
.\.venv\Scripts\python.exe scripts\benchmark_pipeline.py
```

See [docs/PHASE5_DASHBOARD.md](docs/PHASE5_DASHBOARD.md) and [docs/PHASE6_SYSTEM_VALIDATION.md](docs/PHASE6_SYSTEM_VALIDATION.md) for API specifications and latency profiles.

## 10. Dataset Information, Availability & Limitations

### Dataset and Model Availability (What Is Excluded & How to Obtain/Reproduce)

To respect dataset licensing restrictions, user privacy, and repository size limits, the following assets are **intentionally excluded from this public repository**:

| Asset Category | Local Path (Gitignored) | Redistribution & License Status | How Authorized Users Obtain or Reproduce Locally |
|---|---|---|---|
| **MediaPipe Face Landmarker (`face_landmarker.task`, ~3.6 MB)** | `models/face_landmarker.task` | Upstream Google MediaPipe pretrained asset (not redistributed inside Git; governed by Google / MediaPipe Apache-2.0 & API terms). | Run `python scripts/download_model.py` (downloads from `storage.googleapis.com/mediapipe-models/` and verifies SHA-256). |
| **UTA-RLDD Raw Videos & Archives** | `data/raw/uta_rldd/` | Owned and licensed by the UTA-RLDD authors (Ghoddoosian et al., CVPRW 2019) for academic research use only; not redistributed here. | Authorized researchers must request/download UTA-RLDD directly from official sources, review its license, and extract into `data/raw/uta_rldd/`. |
| **Manifests, Extracted Feature CSVs & Per-Sample Derivatives** | `data/manifests/*`, `data/processed/*`, per-window/per-video prediction & audit CSVs under `outputs/ml/` | Locally generated derivatives from UTA-RLDD videos; not redistributed here. | After placing local UTA-RLDD videos, run `python scripts/build_dataset_manifest.py` and `python scripts/extract_ml_features.py --schema-version 2.1 --target-fps 15`. |
| **Trained Exploratory ML Models (`.joblib`)** | `models/ml/` | Binary scikit-learn artifacts trained on UTA-RLDD Fold1; excluded due to binary size, dataset origin constraints, and exploratory-only performance. | Reproduce locally via `python scripts/run_phase4_5_v2_1.py` (Schema V2.1) or `python scripts/train_ml_baselines.py` (Schema V1) once UTA-RLDD is present locally. |
| **Live Sessions, Baselines & Pilot Telemetry** | `outputs/sessions/`, `outputs/calibration/`, `outputs/calibration_pilot/` | Private local webcam monitoring timelines, personal calibration JSONs, and future participant pilot captures. | Generated locally at runtime during dashboard sessions or pilot acquisition; never published. |

- **UTA-RLDD Fold1 Scope**: Prior exploratory extraction and experiments used **UTA-RLDD Fold1 only** (`12` participants, `36` videos, `702` Schema V2.1 30s windows at `15 FPS` target cadence) — **only a partial subset** of the full UTA-RLDD benchmark, depicting in-car drivers rather than seated laptop/desk meeting participants.
- **Weak Video-Level Labels**: Window rows inherit a whole-video class label (`0` Alert, `5` Low Vigilant, `10` Drowsy) rather than frame-accurate clinical annotations.
- **Uncalibrated Generalization Gap**: Phase 4.1.6 variance decomposition showed raw EAR features carry heavy participant/session camera-angle identity bias (`participant eta^2 = 0.7791`, `session eta^2 = 0.9832` in Fold1), and uncalibrated Phase 4.1.5 grouped CV experiments achieved only `0.4167` video accuracy (`0.4182` Macro F1) on Random Forest. **Existing ML results are exploratory and do not establish generalization.**
- **Proxy Calibration Rejected**: Phase 4.1.2 / 4.1.4 confirmed opening-segment proxy calibration is unreliable on UTA-RLDD (`22/36` segments rejected, mainly because fixed `min_ear = 0.18` penalizes naturally narrow eyes or upward laptop camera angles). Schema V2.1 keeps all 13 baseline-dependent features `NaN` when uncalibrated and disables fixed-threshold fallbacks during ML extraction.

## 11. Calibration Pilot Workflow

Built in Phase 4.1.9 under `scripts/calibration_pilot/` to collect authentic neutral-face baseline telemetry before evaluating candidate scale-invariant quality criteria:

- **Isolated Tooling**: Runs separately from `MonitoringService`; logs derived frame measurements (`raw_timestamp_ms`, `analysis_timestamp_ms`, `timestamp_status`, `EAR`, `L/R EAR`, `MAR`, `pitch`/`yaw`/`roll`, validity, gaps, and read-only shadow `NeutralCalibrator` comparisons) under `outputs/calibration_pilot/`.
- **Participant Protocol**: Experimental `30s` default capture (configurable) instructing participants to sit naturally, blink normally (never forcing eyes wide open or avoiding blinks), maintain quiet neutral head posture, and stop safely at any time.
- **Staged Governance**:
  - **Stage A — Technical Pilot (`3–5` independent participants)**: Verify camera reliability, timestamp continuity, serialization, instructions, repeat sessions, and failed-capture recovery.
  - **Stage B — Main Pilot (`25–30+` independent participants target)**: **Pending Stage A review** (`PENDING_STAGE_A_REVIEW`); must not start automatically before Stage A review.
- **Exploratory Analysis (`scripts/calibration_pilot/analyze.py`)**: Computes coverage, timestamp anomalies, frame gaps, distributions (`median`, `IQR`, `MAD`, percentiles, `IQR/median`), and 5-second temporal segments while grouping repeat sessions per participant. **Calibration thresholds have not been approved for optimization.**

## 12. Privacy and Data Handling

- **Production Dashboard**: Webcam frames are processed strictly in volatile RAM and never saved to disk or transmitted externally; session exports (`outputs/sessions/`) store numeric timelines and event summaries only.
- **Calibration Pilot**:
  - **Raw video recording is OFF by default** (`record_raw_video = False`).
  - Only anonymous participant/session/recording identifiers (`P001` / `S001` / `R001`) are allowed; direct PII (names, emails, whitespace, student IDs) is blocked by input validators and absent from filenames.
  - Optional local raw video debugging requires explicit opt-in and informed consent acknowledgment (`consent_confirmed = True`), stays strictly local (`cloud_upload = False`), and provides one-click deletion (`Delete Raw Video`) that preserves derived metrics.

## 13. Research Limitations and Non-Medical Disclaimer

- SLEEPWATCH AI does **not** detect microsleeps or fatigue reliably across unseen users, camera angles, low light, occlusions, or speech without validated personal calibration and multi-domain data.
- `POSSIBLE_SLEEP` in rule-based monitoring denotes sustained detected eye closure + posture criteria, **not** clinical sleep staging or medical diagnosis.
- **No threshold tuning, ML retraining, or clinical deployment is approved from current UTA-RLDD Fold1 results.**

## 14. Current Development Status

| Milestone | Status | Key Outcome |
|---|---|---|
| Phases 1–3 (Core Vision & Rule Temporal Pipeline) | Complete | `VideoInput`, `FaceLandmarkerWrapper`, `FeatureExtractor`, `TemporalAnalysisPipeline`, authoritative `RuleClassifier` |
| Phase 4.1–4.6 (ML Audits, Schema V2.1 & Generalization Audit) | Complete (Exploratory) | Eliminated proxy calibration & fixed fallbacks in ML (`V2.1`); quantified uncalibrated cross-subject/session variance bias |
| Phase 4.1.7–4.1.8 (Protocol Design & Calibration Integrity) | Complete (Held Thresholds) | Fixed rejected-frame anchor shift, timestamp progress semantics, and `max_pose_iqr` diagnostics; thresholds kept frozen |
| Phase 4.1.9 (Calibration Pilot Acquisition Infrastructure) | Complete — Ready for **Stage A** | Isolated UI/CLI/analyzer + `120` automated tests (`0` failures); **Stage B awaits Stage A review** |
| Phases 5–6 (Local Web Dashboard & Validation) | Complete | Primary rule-based monitoring UI/history/exports and reliability/benchmark verification |

## 15. License & Third-Party Notices

- **Original Code & Documentation**: Released under the [MIT License](LICENSE).
- **Third-Party Packages**: Installed externally via `requirements.txt` (`mediapipe`, `opencv-contrib-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pytest`) under their respective open-source licenses; no third-party binaries or wheels are redistributed inside this repository.
- **Pretrained Assets & Datasets**: Google MediaPipe `face_landmarker.task` and academic datasets (**UTA-RLDD**, **YawDD**, **NTHU-DDD**) are **not** covered by the MIT License and are **not** included in this repository. Users must obtain those resources independently from upstream providers and comply with all original license terms and citation obligations.
