# SLEEPWATCH AI — Academic Defense Package

**Purpose:** Consolidated scholarly reference for thesis/capstone presentation and oral defense, grounded strictly in verified workspace code, outputs, benchmarks, and Stage A / ML audit artifacts.

---

## 1. Problem Statement & Design Philosophy

Meeting fatigue and drowsiness monitoring from standard consumer webcams faces three core challenges:
1. **Inter-Individual Anatomical & Camera Variance:** Raw Eye Aspect Ratio (EAR) varies dramatically between individuals, eye shapes, glasses, and camera elevation angle (`laptop_low` vs `eye_level`).
2. **Temporal Instability & Occlusion Dropouts:** Single-frame thresholding flickers constantly on normal blinks (`100–400 ms`) or transient tracking loss.
3. **Validation Rigor vs Overclaiming:** Supervised ML models trained on frame/window splits from small public datasets (e.g., UTA-RLDD Fold 1, `12` participants) suffer severe overfitting if participant boundaries are violated or if `Accuracy` alone masks dangerous `HIGHLY_DROWSY -> ALERT` errors.

SLEEPWATCH AI addresses these with a **safety-first, rule-based primary architecture**:
- **Deterministic temporal window analysis** + **hysteresis** + **strict fail-closed `UNKNOWN` gating** (`min_valid_observation_ms = 10,000 ms`, `max_face_absent_ms = 3,000 ms`).
- **Evidence-driven restraint:** Honest reporting of frozen ML limits (`~41.7%–47.2%` cross-participant accuracy) and limited Stage A technical pilot scope (`3–4` participants).

---

## 2. System Pipeline Architecture

```mermaid
flowchart TD
    In["Webcam / Video Stream"] --> Det["MediaPipe FaceLandmarker (478 Points + Transform Matrix)"]
    Det --> Ext["FeatureExtractor: EAR, MAR, Pitch, Yaw, Roll"]
    Ext --> Gate{"Data Sufficiency & Calibration"}
    Gate -- "Warmup <10s or Face Absent >3s" --> Unk["State = UNKNOWN"]
    Gate -- "Valid Window (30s Rolling)" --> Evt["BlinkDetector, YawnDetector, HeadNodDetector, PERCLOS"]
    Evt --> Cls["Hysteresis RuleClassifier: ALERT / SLIGHTLY / HIGHLY_DROWSY / POSSIBLE_SLEEP"]
    Evt --> Adv["Disabled-by-Default Advisory ML (1000 ms Throttle)"]
```

---

## 3. Experimental Methodology & Timeline (`V1 -> V2.1 -> V2.2 -> Stage A -> Phase 4.2d`)

### 3.1 Chronological Validation Track

1. **Phases 1–3 (Core Vision, Geometry, Temporal Rules):**
   - Established MediaPipe Tasks tracking, Eye/Mouth Aspect Ratios, head pose angles, rolling `30s` window metrics (`PERCLOS`, blink rate/duration, yawn/nod events), and `RuleClassifier`.
   - Phase 3 window diagnostic on V2.1 features without personal webcam baseline yielded window accuracy `0.3604` / macro F1 `0.3628` / balanced accuracy `0.2865` (with `438` `POSSIBLE_SLEEP` windows mapped to `HIGHLY_DROWSY` for 3-class mapping), highlighting the limits of uncalibrated threshold transfer across external videos.
2. **Phase 4 (`V1` — Contaminated Historical Baseline):**
   - `outputs/ml/fold1_cv_evaluation.json`: `704` windows, `36` videos, `12` Fold 1 UTA-RLDD participants, `17` features.
   - **Critical Audit Discovery (`Phase 4.3–4.6`):** `V1` suffered window-level participant leakage during preprocessing/model selection and collinear window-duration features. **Retained strictly as an archived historical baseline; never cited as clean performance.**
3. **Phases 4.5–4.6 (`V2.1` — Clean Participant-Grouped Reference):**
   - `outputs/ml/phase4_5_v2_1/evaluation.json`: `702` windows, `36` videos, `12` participants, **`13` non-leaky independent features**, strict `StratifiedGroupKFold` (`n_splits=3`, `group=participant_id`).
   - Clean V2.1 Random Forest achieved **`0.4167` video accuracy**, **`0.4182` macro F1**, and **`2 / 12` `HIGHLY_DROWSY -> ALERT`** errors (`CM = [[6,4,2],[5,4,3],[2,5,5]]`).
4. **Phases 4.9–4.1.10 (`Stage A` Technical Pilot):**
   - `outputs/ml/phase4_10_stage_a/stage_a_closure_signoff.md`: Built isolated acquisition UI (`scripts/calibration_pilot/`), collected `6` zero-video numeric recordings (`2,478` frames, `85.55%` valid measurements, `0` raw `.avi`/`.mp4` files), documented `P001` multi-session repeatability (`S001` vs `S002`) and `P003` camera elevation sensitivity (`laptop_low` vs `eye_level` preserved nearly identical open-eye median EAR `0.3194` vs `0.3173` while lifting valid measurement coverage `69.54%` -> `98.28%` and reducing pose-invalid frames from `127` [`30.46%`] to `2` [`0.49%`]).
   - Closed formally as **`STAGE A CLOSED — LIMITED TECHNICAL PILOT`** (`3–4` biological participants due to unresolved `P004`; **`Stage B` on HOLD / NOT AUTHORIZED**).
5. **Phase 4.2b (`Runtime & Tooling Hardening`):**
   - Fixed `ZeroBlinkDurationImputer.__setstate__` backward compatibility for archived V1 pickled pipelines (`src/sleepwatch/ml/preprocessing.py`).
   - Refactored `MLPredictor.predict_from_feature_dict` to single-pass `predict_proba` (`src/sleepwatch/ml/predictor.py`), added configurable `1,000 ms` ML throttling (`monitor_service.py`), and unified `evaluate_ml.py` / `compare_classifiers.py` `--fold` support (`data_splitter.py`).
6. **Phase 4.2c (`Isolated V2.2 Feature Experiment`) & Phase 4.2d (`Research Freeze`):**
   - Tested compact/normalized/non-redundant feature subsets (`Config A` 5 feats, `Config B` 7 feats, `Config C` 9 feats) across `sgkf_v21_primary`, `sgkf_fold1_canonical`, and `lopo_supplementary` (`12` folds).
   - **Result:** Compact schemas failed to consistently outperform constrained V2.1 RF (`sgkf_fold1_canonical`: V2.1 RF `0.5000 / 0.4943` vs V2.2 Config C RF `0.4722 / 0.4372`) and increased dangerous `HD -> ALERT` errors (`2/12` in V2.1 RF vs `4–5/12` in top V2.2 runs).
   - **Formal Decision:** **`NO_ML_MODEL_APPROVED_FOR_PRODUCTION_DECISIONS`**; ML frozen for thesis submission.

---

## 4. Quantitative Evidence Tables (Verified Artifacts)

### 4.1 ML Evaluation Comparison (UTA-RLDD Fold 1, `12` Participants / `36` Videos)

| Experiment / Split | Model | Video Acc | Bal Acc | Macro F1 | `HD -> ALERT` | Source Artifact |
|---|---|---|---|---|---|---|
| V1 (Leaked) | Logistic Regression | `0.4722` | `0.4722` | `0.4735` | `3 / 12` | `outputs/ml/fold1_cv_evaluation.json` |
| V1 (Leaked) | Random Forest | `0.4167` | `0.4167` | `0.3956` | `3 / 12` | `outputs/ml/fold1_cv_evaluation.json` |
| **V2.1 Primary (`SGKF`)** | **Random Forest (Frozen Ref)** | **`0.4167`** | **`0.4167`** | **`0.4182`** | **`2 / 12`** | `outputs/ml/phase4_5_v2_1/evaluation.json` |
| V2.1 Matched Split | Random Forest | `0.4167` | `0.4167` | `0.4181` | `2 / 12` | `outputs/ml/phase4_5_v2_1/evaluation.json` |
| V2.1 Primary (`SGKF`) | Logistic Regression | `0.2778` | `0.2778` | `0.2703` | — | `outputs/ml/phase4_5_v2_1/evaluation.json` |
| Phase 4.2c `sgkf_v21_primary` | `Dummy most_frequent` | `0.3333` | `0.3333` | `0.2491` | — | `outputs/ml/phase4_2_v2_2/evaluation_results.json` |
| Phase 4.2c `sgkf_v21_primary` | Constrained V2.1 ET / RF | `0.4444` / `0.4167` | `0.4444` / `0.4167` | `0.4459` / `0.4199` | `2 / 12` | `outputs/ml/phase4_2_v2_2/evaluation_results.json` |
| Phase 4.2c `sgkf_v21_primary` | V2.2 Config B RF / Config C ET | `0.4722` / `0.4722` | `0.4722` / `0.4722` | `0.4375` / `0.4055` | `5 / 12` | `outputs/ml/phase4_2_v2_2/evaluation_results.json` |
| Phase 4.2c `sgkf_fold1_canonical` | Constrained V2.1 RF | `0.5000` | `0.5000` | `0.4943` | `3 / 12` | `outputs/ml/phase4_2_v2_2/evaluation_results.json` |
| Phase 4.2c `lopo_supplementary` (`12` folds) | Constrained V2.1 ET / RF | `0.4444` / `0.4444` | `0.4444` / `0.4444` | `0.4448` / `0.4410` | `3 / 12` | `outputs/ml/phase4_2_v2_2/evaluation_results.json` |

### 4.2 Pipeline Runtime & Latency Benchmark (`scripts/benchmark_pipeline.py`)

| Stage | Metric | Observed Value |
|---|---|---|
| MediaPipe Stage (`120` synthetic frames) | Mean detection latency / max capacity | `2.217 ms` (`p95 = 2.793 ms`), `223.99 FPS` synthetic max |
| Extended Temporal + Store (`9,000` frames = `297s`) | Feature + Temporal + Recorder latency | `0.2791 ms` + `0.8645 ms` + `0.0039 ms`; RSS `212.99 -> 216.80 MB`; storage `6.49 KB/min` |
| Concurrent HTTP Dashboard (`90` paced frames) | Live FPS / single-core CPU / `/api/state` | `27.81 FPS` synthetic paced, `7.2%` CPU, `avg = 0.704 ms` (`p95 = 0.9948 ms`) |
| Physical Webcam End-to-End Smoke (USB/Laptop Cam `0`) | Live MediaPipe + MJPEG + Rule Pipeline | `13.31 FPS` (`21` frames in `1,578 ms`), fail-closed `UNKNOWN` with no face present |

---

## 5. Key Research Limitations

1. **Small Cross-Subject Sample Size:** UTA-RLDD Fold 1 contains only `12` unique participants (`36` videos), giving coarse `2.78%` accuracy increments per video (`1/36`) and wide fold-to-fold variance.
2. **Baseline Calibration & Domain Shift:** Neutral baseline calibration plays a crucial role in live monitoring, yet external UTA-RLDD videos lack explicit clean neutral calibration segments — contributing to high `HIGHLY_DROWSY` / `ALERT` boundary noise across subjects.
3. **Stage A Identity & Camera Ambiguity:** Stage A achieved technical instrumentation verification across `6` recordings (`4` recorded IDs, `3–4` biological participants due to unresolved `P004`), never sufficient for generalization claims. Camera position (`laptop_low` vs `eye_level`) substantially affects pitch/dropout and must remain stratified.
4. **Synthetic vs Physical FPS Gap:** Real hardware webcam capture (`~13.3–13.8 FPS` observed under live CPU MediaPipe inference and camera delivery) is lower than synthetic buffer throughput (`>200 FPS`), though comfortably fast for `30s` rolling PERCLOS and multi-second blink/nod heuristics.
5. **Non-Clinical Boundary:** Visual cues (EAR, MAR, head pose) correlate probabilistically with visible sleepiness behaviors; they cannot diagnose sleep disorders or measure EEG microsleeps.

---

## 6. Anticipated Examiner Questions & Evidence-Grounded Answers

### Q1: Why is your best clean cross-participant ML accuracy around `41.7%–50.0%` instead of `80–90%+` reported in some papers?
**Answer:** Earlier leaked baselines (`V1`, and many non-grouped published literature splits) mix windows from the same participant across train and test folds, allowing tree/linear models to memorize participant-specific eye geometry rather than generalizable drowsiness cues. When we enforced strict participant-disjoint `StratifiedGroupKFold` and removed duration/collinear shortcuts in `V2.1`, accuracy on the `12` UTA-RLDD Fold 1 subjects stabilized honestly at **`0.4167` (`41.67%`, Macro F1 `0.4182`)**, beating `Dummy` (`0.3333 / 0.2491`) modestly but demonstrating clearly why small-N cross-subject ML is unsafe as a sole decision maker.

### Q2: Why did you choose **`NO_ML_MODEL_APPROVED_FOR_PRODUCTION_DECISIONS`** instead of switching production to `V2.2`?
**Answer:** Although `V2.2 Config B RF` reached `0.4722` on `sgkf_v21_primary`, that result did **not** hold consistently on `sgkf_fold1_canonical` (`0.4722` vs V2.1 RF `0.5000`) or `lopo_supplementary` (`0.4444`), and critically `V2.2` increased unsafe **`HIGHLY_DROWSY -> ALERT` false-alert errors from `2/12` (V2.1 RF) to `4–5/12`**. In a fatigue monitoring system, misclassifying severely drowsy states as `ALERT` is worse than conservative misses. Retaining `RuleClassifier` with explicit `UNKNOWN` fail-closed handling is the safer, scientifically honest engineering choice.

### Q3: How does the system protect privacy during live monitoring and pilot testing?
**Answer:** Both the production dashboard and the isolated calibration pilot bind strictly to loopback **`127.0.0.1`**, never record raw `.avi` or `.mp4` video files (`0` video files confirmed in Stage A audit), and persist only aggregated numeric/CSV/JSON measurements and timestamps locally under `outputs/sessions/`.

### Q4: What happens if webcam tracking drops out, lighting degrades, or a camera disconnects mid-session?
**Answer:** `FeatureExtractor` emits null measurements with explicit flags (`face_detected=False` or pose invalid); `TemporalAnalysisPipeline` tracks continuous absence (`time_since_last_face_ms`) and `missing_face_percentage`. Exceeding `3.0s` continuous absence or failing `< 10.0s` minimum valid observation forces `RuleClassifier` to emit **`UNKNOWN`** (`confidence = 0.0`). Physical/stream disconnect triggers `MonitoringService` status **`ERROR`**, releases `cv2.VideoCapture` cleanly, and preserves partial session logs.

### Q5: Why were `P001`, `P003`, and `P004` treated cautiously in Stage A instead of moving immediately to Stage B?
**Answer:** Stage A was strictly a technical instrumentation check (`6` recordings total). While `P001` demonstrated session-to-session repeatability findings and `P003` highlighted strong sensitivity of valid measurement coverage (`69.54% -> 98.28%`) and pose-invalid frames (`127 -> 2`) to laptop camera elevation while open-eye median EAR remained stable (`0.3194` vs `0.3173`), `P004`'s true biological identity could not be confirmed (`3–4` actual people). Because Stage A already satisfied technical feasibility checks, academic integrity required documenting limitations honestly and keeping Stage B on **HOLD** rather than inflating sample claims or contaminating ML training.
