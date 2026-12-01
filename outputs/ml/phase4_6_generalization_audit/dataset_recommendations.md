# Phase 4.1.6 — Dataset Limitations & Additional Data Acquisition Recommendations

**Scope**: Analytical evaluation of the statistical, geometric, annotation, and domain constraints of UTA-RLDD Fold1 (`702` windows, `36` videos, `12` participants) and specifications for future dataset acquisition. **No datasets were downloaded, modified, or extracted in Phase 4.1.6.**

---

## 1. Quantified Limitations of Using Only 12 Participants (`UTA-RLDD Fold1`)

1. **Severe Effective Sample Size Bottleneck ($N = 12$ Subjects)**:
   - Even with `702` windows (`30s`) or hypothetically `4,212` windows (`5s`), all windows from the same video share identity, camera geometry, lighting, and a single global video label.
   - In 5-fold `StratifiedGroupKFold`, each validation fold contains only **`2–3` participants (`6–9` videos)**. A single video misclassification changes fold video accuracy by **`11.1%` to `16.7%`** — explaining the massive LR swing between V2.1 Primary Split (`0.2778`) and V2.1 Matched-V1 Split (`0.3889`) simply from swapping which 2–3 participants landed in each fold!
   - On `n=12` subjects (`9–10` training subjects per fold), models memorize training individuals' EAR/MAR intervals rather than learning smooth cross-subject boundaries. Look at Phase 4.1.5 OOF errors: `P09` (`LR=0.0968`), `P06` (`LR=0/3, RF=1/3`), `P11` (`LR=0/3`), `P12` (`RF=0/3`) fail catastrophically simply because their held-out raw facial geometry falls outside or inverted relative to the remaining 9–10 subjects.
2. **Extreme Session/Camera Confounds (`session_eta2 = 0.9832`)**:
   - Observed directly in `participant_feature_analysis.csv`: individual participants recorded their 3 UTA-RLDD clips (`0=Alert`, `5=Low Vigilant`, `10=Drowsy`) across **different camera setups/angles**, producing `2–3.2x` intra-participant raw EAR shifts (`P07`: `0.146 -> 0.472 -> 0.143`; `P03`: `0.168 -> 0.339 -> 0.313`; `P04`: `0.489 -> 0.461 -> 0.171`) and inverting bilateral eye asymmetry signs between videos of the same person.
3. **Lack of Authentic Personal Neutral Baselines**:
   - No UTA-RLDD clip includes a dedicated pre-session verified neutral calibration recording, and opening 30s windows (`w0`) are already non-neutral across classes (`HIGHLY_DROWSY` `w0 avg_ear=0.2520` vs `SLIGHTLY_DROWSY=0.3222`). All 13 calibration-dependent Schema V2.1 features (`perclos`, `relative_*`, blinks, yawns, head nods) remain `NaN`.
4. **Weak Video-Level Labels (`video_level_weak_label`)**:
   - One label (`Alert`, `Low Vigilant`, or `Drowsy`) is broadcast identically to all ~20 30s windows of an ~10-minute video, even when alertness fluctuates (`HIGHLY_DROWSY` averages `1.58` Phase 3 rule state transitions per video) and even when no sustained microsleep occurs in every window.
5. **Driving-to-Meeting Domain Gap**:
   - UTA-RLDD captures smartphone dashboard driving recordings (often looking slightly upward/sideways toward a car-mounted phone, variable cabin vibration, steering posture, no screen-reading/typing/speaking speech dynamics). Remote work / online meetings involve seated eye-level or downward laptop webcams, speaking/smiling mouth motion (`MAR`), reading/looking down at notes (`pitch` shifts unrelated to drowsiness), and glasses screen glare.

---

## 2. Recommended Data Acquisition & Dataset Expansion Strategy

### Step A — Complete Official Offline Benchmark Coverage (Existing Dataset Family)
- **UTA-RLDD Folds 2–5 (`48` more participants -> `60` total participants, `180` videos)**:
  - **Value**: Increases subject count `5x` (`12 -> 60`), allows true official 5-fold benchmark (`48 train / 12 test` per fold instead of `9–10 train / 2–3 test`), dramatically reducing CV fold variance (`±11–17%` single-video swings shrink to `~±2.8%`).
  - **Constraint**: Even with all 60 UTA-RLDD subjects, UTA-RLDD **still lacks** authentic pre-session personal neutral baselines, frame-level event labels, and seated meeting webcam posture. Thus full UTA-RLDD is necessary for calibration-independent / temporal invariance R&D, **NOT sufficient** alone for calibrated seated-meeting deployment!

### Step B — Domain-Matched, Calibration-Verified Corpus Collection (Highest Engineering Priority)
Design a dedicated, consent-approved internal/collaborative acquisition protocol compatible natively with `DatasetManifest` (`ManifestSample`) and Schema V2.1:

| Requirement | Concrete Target Specification | Rationale From Phase 4.1.6 Audit |
|---|---|---|
| **Participant Count ($N$)** | **`N >= 50–100` participants** across diverse eye shapes, ages, skin tones, ethnicities, and eyewear (glasses/no-glasses/anti-reflective). | Reduces between-subject CV noise from `±12%` (`n=12`) to statistically stable generalizable ranges; prevents memorizing individual resting EARs (`0.13–0.55`). |
| **Mandatory Pre-Session Neutral Baseline** | **`20–30 seconds`** dedicated, instructed neutral alert baseline **before every recording setup/camera change**, stored explicitly per `(participant_id, session_id)` and run through `NeutralCalibrator`. | Unlocks all **13 calibration-dependent Schema V2.1 features** (`perclos`, `relative_ear_to_baseline`, `blink_rate_per_min`, `avg_blink_duration_ms`, `prolonged_closure_count`, `head_nod_rate_per_min`) with strict **train–inference parity** and solves P03/P04/P07 session-offset shifts (`98.3%` variance). |
| **Camera Geometry & Angles** | Record paired/varied setups: eye-level monitor webcam, low laptop webcam (upward tilt), slightly off-axis side monitor (`10–20°` yaw), and multiple distances (`40–80 cm`). Record metadata `camera_position_tag`. | Directly counters bilateral EAR asymmetry (`±0.036`) and large vertical tilt shifts observed in UTA-RLDD (`avg_ear` `0.14` vs `0.54`). |
| **Lighting & Environmental Diversity** | Natural daylight, warm/cool indoor office lamps, backlit/side-lit windows, low-light evening screen glow, occasional wearing/adjusting glasses. | Prevents models overfitting camera exposure artifacts and tests `measurement_coverage_ratio` stability. |
| **Seated Remote-Meeting Distractors & Tasks** | Include realistic non-drowsy confounds: speaking/presenting (`MAR` spikes!), note-taking / looking down at keyboard (`pitch` shifts!), smiling, nodding during conversation (`head_nod` false positives!). | UTA-RLDD has minimal speech/screen confounds; training on seated tasks prevents false drowsiness alarms whenever a meeting participant talks or takes notes. |
| **Annotation Granularity (Multi-Level)** | Pair **session/block self-report & observer ratings** (KSS / alertness scale) WITH **frame/interval event annotations** (start/end timestamps for prolonged eye closures `>= 500–800ms`, microsleeps `>= 2.5s`, yawns, head nods, speaking intervals, missing/occluded spans). | Replaces noisy propagated weak labels (`video_level_weak_label`), validates true `10s–15s` window modeling, and enables direct calibration-gate accuracy testing (`ear_close_ratio` empirical optimization on authentic human closures!). |
| **External Public Benchmarks (Complementary)** | Consider complementary public driver/fatigue datasets *that provide frame-level/event annotations or verified baseline clips* (e.g., NTHU-DDD / Sustains / YawDD / DROZY — subject to licensing review before download), ensuring format ingestion strictly conforms to `DatasetManifest`. | Provides frame-level event benchmarks (`DROZY` includes KSS + PVT/eye-state ground truth; `NTHU-DDD` provides frame-level drowsiness/yawn/eye-state labels), while keeping seated remote-meeting domain collection essential for target domain transfer. |

---

## 3. Pipeline Compatibility Notes (`DatasetManifest` & Schema V2.1)

Existing codebase modules already support adding new datasets cleanly without modifying production runtime inference:
- `src/sleepwatch/ml/dataset_manifest.py`: Supports custom `dataset_name`, `participant_id`, `session_id`, `fold_id`, `source_label`, and `video_path`.
- Extending manifest / metadata ingestion cleanly (in a future dataset phase, NOT now) to associate an optional `calibration_video_path` or verified `CalibrationBaseline` JSON per `(participant_id, session_id)` allows `extract_features_from_manifest` to run the exact same `NeutralCalibrator` before extracting Schema V2.1 26-feature vectors — ensuring 100% offline/live feature parity.
