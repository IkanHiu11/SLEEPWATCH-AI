# SLEEPWATCH AI — Final Offline ML Model Card (Experimental Reference)

**Model / Artifact Reference:** `V2.1` Calibration-Independent Random Forest (`models/ml/experiments/phase4_5_v2_1/random_forest/`, with Phase 4.2c constrained companion benchmarks under `outputs/ml/phase4_2_v2_2/`)  
**Version / Freeze Date:** Phase 4.2d Research Freeze — `2026-12-06`  
**Approval Status:** **OFFLINE EXPERIMENTAL REFERENCE ONLY — NOT APPROVED FOR PRODUCTION ALERTNESS DECISIONS**

---

## 1. Model Details & Provenance

- **Developer / System:** SLEEPWATCH AI (Phase 4 supervised ML track)
- **Model Family:** `sklearn.ensemble.RandomForestClassifier` inside an isolated fold-local `Pipeline`:
  `ZeroBlinkDurationImputer -> SimpleImputer(strategy="median", keep_empty_features=True) -> RandomForestClassifier`
- **Archived Reference Bundle:** `models/ml/experiments/phase4_5_v2_1/random_forest/` (`n_estimators=200`, `class_weight="balanced_subsample"`, `random_state=42`, trained on `13` Schema `V2.1` independent features).
- **Constrained Companion Configuration (Phase 4.2c Verified):** `RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=10, class_weight="balanced_subsample", random_state=42)` (alongside `ExtraTreesClassifier` & `V2.2` exploratory comparisons in `outputs/ml/phase4_2_v2_2/`).
- **Target Classes (`3`-class alertness mapping, `POSSIBLE_SLEEP` excluded):**
  - `ALERT` (`0`, UTA-RLDD source `"Alert"`)
  - `SLIGHTLY_DROWSY` (`1`, UTA-RLDD source `"Low Vigilant"`)
  - `HIGHLY_DROWSY` (`2`, UTA-RLDD source `"Drowsy"`)

---

## 2. Intended Research Use & Out-of-Scope Uses

### Intended Use
- Serves strictly as the **scientific, leak-free offline reference baseline** for participant-disjoint drowsiness feature research (`V2.1` vs `V2.2` ablation benchmarking) within SLEEPWATCH AI documentation and reproducible evaluation pipelines.

### Explicitly Out-of-Scope / Prohibited Uses
- **NO production drowsiness classification:** Must **not** override or replace Phase 3 `RuleClassifier` (`ml_enabled = False` default in live monitoring).
- **NO safety-critical automotive, workplace, or clinical deployment:** Not a medical device, clinical diagnostic tool, or validated driver-monitoring safety product.
- **NO generalization claims:** Must not be represented as validated across diverse populations, lighting environments, camera geometries, or seated office/study sessions.

---

## 3. Dataset, Feature Schema & Data Segregation

- **Source Dataset:** **UTA-RLDD Fold1 only** (`data/processed/uta_rldd_features_v2_1.csv`, `SHA-256: 6c3b847f8ccb07864d7b4fcb64d331a94a5eb7bb7b645ccbcd0eb53ad7ad1d69`), extracted uniformly at `15.0 FPS` across non-overlapping `30,000 ms` windows.
- **Sample Counts:**
  - **`12` participants** (`01`–`12`; partial `12/60` subset of full UTA-RLDD)
  - **`36` videos** (`3` recordings per participant — one per class)
  - **`702` windows** (`238` `ALERT`, `234` `SLIGHTLY_DROWSY`, `230` `HIGHLY_DROWSY`; correlated window observations inheriting video-level weak labels)
- **Feature Schema (`V2.1` — `13` Calibration-Independent Core Features):**
  - Eye geometry & dispersion (`8`): `avg_ear`, `left_ear`, `right_ear`, `ear_std`, `ear_iqr`, `ear_p10`, `ear_p90`, `ear_p10_to_p90_ratio`
  - Mouth geometry & dispersion (`2`): `avg_mar`, `mar_std`
  - Head pose dispersion (`1`): `pitch_std`
  - Observation quality (`2`): `measurement_coverage_ratio`, `missing_face_percentage`
- **Excluded / Protected Features:** All `13` baseline-dependent `V2.1` features (`relative_ear_to_baseline`, `perclos`, blink/yawn/nod counts/rates, relative pose deltas) are verified `NaN` (`0` fixed-threshold fallbacks); identifiers (`participant_id`, `session_id`, `sample_id`), timestamps, target labels, and `valid_measurement_count` (FPS proxy) are strictly excluded.
- **Stage A Segregation:** `0` Stage A calibration pilot recordings (`P001`–`P004` under `outputs/calibration_pilot/`) were used in training or evaluation.

---

## 4. Evaluation Methodology

- **Strict Participant-Disjoint Evaluation (Zero Participant Leakage Verified):**
  1. `sgkf_v21_primary` (`5`-fold `StratifiedGroupKFold(shuffle=True, random_state=42)` on `702` `V2.1` rows).
  2. `matched_v1_split` / `sgkf_fold1_canonical` (`5`-fold SGKF matching `outputs/ml/fold1_cv_split_assignments.json`).
  3. `lopo_supplementary` (`12`-fold Leave-One-Participant-Out: train on `11` subjects / `33` videos, test on `1` subject / `3` videos).
- **Preprocessing Isolation:** All missing-value imputation (`SimpleImputer(strategy="median")`) fits strictly inside each training fold before transforming held-out validation participants.
- **Primary Evaluation Granularity:** Out-of-fold **video-level (`session_id`, `n=36`) mean predicted probability aggregation** aligned with dataset label granularity; correlated window-level (`n=702`) metrics are supplementary only.

---

## 5. Quantitative Performance Summary

| Evaluation Variant | Protocol (`12` Part / `36` Vid) | Video Acc | Video Bal Acc | Video Macro F1 | Per-Class Recall `[A, SD, HD]` | `HD→ALERT` Misses | Window Acc / Macro F1 *(Supp.)* |
|---|---|---:|---:|---:|---|---:|---|
| **`V2.1` Ref RF (`200t`, `evaluation.json`)** | `sgkf_v21_primary` | `0.4167` | `0.4167` | `0.4182` | `[0.500, 0.333, 0.417]` | `2/12` | `0.3205 / 0.3210` |
| **`V2.1` Ref RF (`200t`, matched split)** | `matched_v1_split` | `0.4167` | `0.4167` | `0.4181` | `[—, —, 0.333]` | — | `0.3604 / 0.3604` |
| **`V2.1` Constrained RF (`depth=4, leaf=10`)** | `sgkf_v21_primary` | `0.4167` | `0.4167` | `0.4199` | `[0.417, 0.417, 0.417]` | `2/12` | `0.3561 / 0.3550` |
| **`V2.1` Constrained RF (`depth=4, leaf=10`)** | `sgkf_fold1_canonical` | `0.5000` | `0.5000` | `0.4943` | `[0.583, 0.583, 0.333]` | `3/12` | `0.4088 / 0.4048` |
| **`V2.1` Constrained RF (`depth=4, leaf=10`)** | `lopo_supplementary` | `0.4444` | `0.4444` | `0.4410` | `[0.583, 0.417, 0.333]` | `3/12` | `0.4017 / 0.3935` |
| *Baseline Comparison: `Dummy Most Frequent`* | `sgkf_v21_primary` | `0.3333` | `0.3333` | `0.2491` | `[0.750, 0.250, 0.000]` | `9/12` | `0.3319 / 0.2449` |
| *Exploratory Companion: `V2.2 Config C` RF* | `sgkf_v21_primary` | `0.4444` | `0.4444` | `0.4185` | `[0.667, 0.167, 0.500]` | `4/12` | `0.3533 / 0.3419` |

- **Video Mean-Probability Confusion Matrix (`V2.1` Reference RF on `sgkf_v21_primary`, `[A, SD, HD]`):** `[[6, 4, 2], [5, 4, 3], [2, 5, 5]]`.
- **Fold & Participant Variability:** Across 5 SGKF folds, Video Acc ranges from `0.333` to `0.667` (`canonical std = 0.124`); across `12` LOPO subjects (`3` videos each), Video Acc ranges from `0.333` (`1/3`) to `0.667` (`2/3`), `std = 0.164`.

---

## 6. Known Failure Modes & Limitations

1. **Near-Chance Cross-Subject Ceiling Without Personal Calibration:** Baseline EAR differences between participants (`eta2 = 0.779–0.799`) and between sessions (`eta2 = 0.943–0.984`) dwarf uncalibrated pooled class differences (`eta2 = 0.035`), causing errors whenever a participant has naturally narrow eyes (`EAR ~0.14–0.18` when `ALERT`) or shifts camera angle across recordings (`P03` `0.168 → 0.313`, `P07` `0.146 → 0.472 → 0.143`).
2. **Continuous Half-Closed Eyes / Low-Blink Failure:** Subjects remaining calmly half-closed without large blink excursions (`P09` `HIGHLY_DROWSY`) show low `ear_std` (`~0.025`), overlapping stably open `ALERT` patterns.
3. **High `SLIGHTLY_DROWSY` Ambiguity:** `SLIGHTLY_DROWSY` recall remains `0.333–0.583` (`V2.1`) and drops to `0.000–0.167` when scale-normalized (`V2.2`).
4. **High-Cost `HIGHLY_DROWSY → ALERT` False Negatives:** `2/12` to `3/12` (`16.7%–25.0%`) of heavily fatigued recordings are misclassified as `ALERT` across cross-validation splits.
5. **Small Participant Cohort & Weak Supervision:** `N = 12` subjects (`36` videos) yields wide confidence intervals and unstable split rankings; `30s` window ground truths carry video-level label noise.
6. **Non-Clinical / Domain Gap Notice:** Trained exclusively on public **driving** clips (`UTA-RLDD Fold1`). Not calibrated or validated for clinical fatigue detection, safety intervention, or stationary office/study webcam monitoring.
