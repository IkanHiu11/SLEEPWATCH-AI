# SLEEPWATCH AI — Final ML Limitations & Validity Boundaries

**Date:** 2026-12-06  
**Scope:** Frozen research boundaries covering `V1`, `V2.1` (offline reference), and `V2.2` (exploratory)

---

## 1. Dataset & Cohort Limitations

1. **Partial Dataset Coverage (`12` of `60` UTA-RLDD Subjects):**
   - Only `UTA-RLDD Fold1` (`12` participants, `36` videos) is present in `data/raw/uta_rldd/`. Official `5`-fold cross-dataset protocols across all `60` subjects (`180` videos) could not be executed.
   - Partitioning `12` subjects into `5`-fold `StratifiedGroupKFold` leaves only `2–3` held-out participants (`6–9` videos) per validation fold; changing just 2 participants between `sgkf_v21_primary` and `sgkf_fold1_canonical` shifted `V2.1` constrained Random Forest Video Macro F1 from `0.4199` to `0.4943` and `V2.1 LR` Video Acc from `0.2778` to `0.3889`.
2. **Correlated Windows vs Independent Subjects:**
   - The `702` `V2.1` (`704` `V1`) `30s` windows are correlated segments extracted sequentially from `36` recordings. Window-level counts (`702`) must never be interpreted as `702` independent subjects or independent statistical degrees of freedom.
3. **Weak Video-Level Supervision:**
   - Ground-truth labels (`Alert`, `Low Vigilant`, `Drowsy`) apply at the full recording level (`~7–11 minutes` per video) and propagate identically onto every `30s` window despite temporal alertness fluctuations inside each clip.

---

## 2. Physical & Algorithmic Measurement Limitations

1. **Subject Baseline & Camera-Geometry Confounding Without Personal Calibration:**
   - Across `UTA-RLDD Fold1`, raw absolute EAR reflects participant facial anatomy and camera pitch far more strongly than alertness class (`eta2_participant = 0.7791`, `eta2_session = 0.9425–0.9843` vs `eta2_class = 0.0346`). Same-participant camera changes shifted mean EAR up to `3.2x` (`P07`: `0.1463 → 0.4718 → 0.1433`).
   - Six of `12` healthy `ALERT` UTA-RLDD recordings exhibit mean EAR `< 0.21` (`0.1435–0.1886`), invalidating any fixed universal EAR close threshold or `CalibrationQualityConfig.min_ear = 0.18` gate for narrow-aperture users.
2. **Scale-Normalized Dispersion Ambiguity (`V2.2` Finding):**
   - Removing raw EAR scale via `ear_cv = ear_std / |avg_ear|` and `ear_iqr_ratio` eliminated collinearity collapse for `LogisticRegression` (`0.2703 → 0.3761` Video Macro F1 on `sgkf_v21_primary`), **but introduced a reverse ambiguity**: sustained calm half-closed drowsiness (low excursion, small `ear_cv`) resembles steady open eyes (`ear_cv` cannot detect absolute eyelid droop without a calibrated baseline).
   - Consequently, `V2.2` collapsed `SLIGHTLY_DROWSY` recall (`0.000–0.167` across protocols) and increased `HIGHLY_DROWSY → ALERT` errors on primary SGKF (`4–6/12` vs `2/12` in `V2.1` RF/ET).
3. **Uncalibrated Behavioral Feature Absence (`13` Excluded Features):**
   - Because UTA-RLDD recordings lack dedicated verified neutral baseline sessions (`opening_segment_proxy` fails on `22/36` clips and starts already drowsy on many `HIGHLY_DROWSY` clips), baseline-relative metrics (`relative_ear_to_baseline`, `perclos`, blink rates/durations, yawns, head nods) remain unmeasured (`NaN`) in both `V2.1` and `V2.2`.
4. **Historical `V1` Non-Validity for Generalization:**
   - Legacy `V1` bundles (`models/ml/`) used native variable FPS (`15.03–30.17 FPS`), unclipped `>30s` duration carryover counters (`425/704` rows), fixed `0.21` EAR saturation, and `valid_measurement_count` FPS leakage (`eta2_participant = 0.5976`), causing severe FPS-mismatch fragility (`2 FPS` open-eye stress test predicts `97.9%` `HIGHLY_DROWSY`). Legacy `V1` bundles are kept solely for runtime schema `1.0` compatibility testing and never for scientific claims.

---

## 3. Performance, Generalization & Safety Boundaries

1. **Modest Absolute Skill & High Error Variance:**
   - Cross-validated `V2.1` Video Macro F1 sits at `0.4182` (`evaluation.json` primary SGKF RF) and `0.4199–0.4943` (`Phase 4.2c` constrained RF/ET across protocols) with wide fold (`std = ±0.075–0.189`) and LOPO participant (`0.333–1.000`, `std = ±0.164–0.217`) spread.
   - `HIGHLY_DROWSY → ALERT` misses occur in `16.7%–25.0%` (`2–3/12`) of heavily drowsy videos in `V2.1` and `16.7%–58.3%` (`2–7/12`) in `V2.2` / `V1`.
2. **Domain Transfer Gap (Automotive Driving → Stationary Laptop Usage):**
   - `UTA-RLDD` captures driving subjects rather than seated laptop study/work contexts where speech mouth movement, reading downward pitch, and laptop low-angle camera placement alter landmark geometry (also documented descriptively in Stage A camera-position diagnostics without mixing pilot data into ML).
3. **Strict Non-Clinical, Non-Medical, and Non-Production Boundary:**
   - SLEEPWATCH AI supervised ML models hold **no clinical validation, no FDA/regulatory standing, no automotive safety certification, and no production decision authority**. All live operational alerting remains under deterministic Phase 3 `RuleClassifier` heuristics (`ml_enabled = False` by default).
