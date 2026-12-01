# SLEEPWATCH AI — Phase 4.1.7: Experimental Calibration Validation Plan

**Governance Constraint**: This plan defines the pre-registered statistical and ML validation methodology to execute *after* authentic calibration data is collected (`future_data_collection_protocol.md`). **Zero hyperparameter tuning, model selection, or live threshold tuning may be run on UTA-RLDD Fold1 (`12` subjects).**

---

## 1. Phase A — Calibration Gate & Repeatability Validation (Pre-ML)

Evaluate the proposed calibration protocol (`calibration_protocol_design.md` & `calibration_quality_metrics.md`) across all collected calibration captures BEFORE training any ML model:

| Metric | Definition & Stratification | Quantitative Acceptance / Investigation Criterion |
|---|---|---|
| **1. Calibration Acceptance Rate** | `% ACCEPTED` across dedicated neutral captures (`30s`, plus truncated `15s` / `20s` prefixes). **Stratify by**: participant eye-aperture tertile (`low/mid/high` EAR), `camera_position_tag`, `lighting_tag`, and `glasses_worn`. | **Fairness Check**: Acceptance rate must NOT drop systematically on naturally narrow-aperture subjects (`|r(accept, alert_ear)| ≈ 0`), unlike existing `min_ear = 0.18` which excluded `50%` of Fold1 alert sessions! Target high acceptance (`e.g. >= 90%`) on compliant alert calm setups while cleanly flagging non-compliant clips. |
| **2. Rejection Rate & Specificity** | `% REJECTED` / `INSUFFICIENT_DATA` on **(a)** healthy calm trials (`false rejection`) vs **(b)** intentional stress clips (`closed eyes / excessive talking / moving / occluded`, `true rejection`). Break down exact failure reasons. | Confirm scale-normalized stability gates reject sleepy/closed/unstable captures with high sensitivity while keeping false rejections low on genuine wide-eyed (`P06/P12`-like) and narrow-eyed (`P01/P02/P10`-like) users. |
| **3. Baseline Reproducibility & Same-Setup Stability** | Back-to-back repeated calibrations under unchanged setup (`session_1a` vs `session_1b` same day, and `day_1` vs `day_2` same setup): compute **Intraclass Correlation ICC(2,1)**, within-subject **Coefficient of Variation (`CV%`)**, and `|delta EAR| / EAR` + `|delta pitch|`. | Verify that switching from `6s` -> `15–20s` -> `30s` measurably shrinks baseline measurement noise (`CV%` plateau check to pick minimum viable live duration empirically!). |
| **4. Cross-Session & Camera-Move Sensitivity** | Compare same-participant `baseline.ear` & `baseline.pitch` when camera height/angle moves (`Eye-Level` vs `Laptop Low` vs `Off-Axis`). | Quantifies exact error incurred if old `neutral_baseline.json` files were reused across moved cameras — validating automatic setup-mismatch invalidation rules (`camera_setup_id` / persistent gaze drift threshold). |
| **5. Calibration Duration Prefix Ablation** | Measure `|EAR(t_end) - EAR(30s)| / EAR(30s)` and stability metrics at `t = 6s, 10s, 15s, 20s, 25s, 30s` across compliant `30s` captures. | Provides rigorous empirical basis for selecting exact production duration (`e.g., 15s vs 20s vs 30s`) based on convergence error vs user burden. |

---

## 2. Phase B — Variance Decomposition & Feature Sanity Validation

On paired **Evaluation Segments** processed strictly causally using each session's preceding `ACCEPTED` `CalibrationBaseline`:

1. **Re-run Phase 4.1.6 Variance Audit on Calibrated Schema V2.1 (`26` features)**:
   - Compare **Participant $\eta^2$**, **Session $\eta^2$**, and **Class $\eta^2$** for `relative_ear_to_baseline`, `perclos`, `blink_rate_per_min`, `prolonged_closure_count`, `relative_pitch_deg`, `head_nod_rate_per_min` against raw uncalibrated `avg_ear` (`participant eta2 = 0.7791`, `session eta2 = 0.9832` in Fold1).
   - **Success Evidence**: Genuine calibration should sharply **reduce** `participant_eta2` and `session_eta2` on relative features (`relative_ear_to_baseline`, `relative_pitch_deg`) while **increasing** `class_eta2` toward Phase 4.1.6's participant-centered upper bound (`~0.12–0.18+`).
2. **Sub-Event Precision Check (Annotation-Grounded)**:
   - Evaluate `BlinkDetector` (`ear_close_ratio = 0.62`), `YawnDetector`, and `HeadNodDetector` directly against timestamped ground-truth closures, yawns, speech controls, and keyboard-reading controls (confirming proportional `0.62 * baseline.ear` works validly at `baseline.ear = 0.14` as well as `0.50`, or identifying whether zero-aperture offset adjustments are needed).

---

## 3. Phase C — Subject-Independent ML Evaluation & Calibration-Quality Sensitivity

1. **Strict Grouped Splitting (`participant_id` Disjoint)**:
   - Use multi-fold **subject-disjoint cross-validation** (`StratifiedGroupKFold` grouped strictly on `participant_id` across `N >= 30–50+` participants) PLUS a dedicated **locked multi-participant held-out test fold** untouched during protocol refinement.
   - Verify **zero cross-participant and zero cross-session leakage** (all segments & calibration belonging to one participant stay strictly inside one fold).
2. **Primary & Secondary Evaluations**:
   - **Block/Session-level OOF** (primary aggregated probability metrics matching block label granularity: Accuracy, Balanced Accuracy, Macro F1, `HIGHLY_DROWSY` recall & `HIGHLY_DROWSY -> ALERT` false negative rate).
   - **Window-level OOF** (`30s` / `10–15s` event-aligned diagnostic).
   - **Confound False-Positive Rate**: evaluate false drowsiness alarm rate strictly on **Alert Speaking** and **Alert Keyboard-Reading** control segments!
3. **Calibration Quality vs Downstream Performance**:
   - Stratify OOF error & `HIGHLY_DROWSY` recall by calibration `confidence` tercile, `acceptance_ratio`, and `pose_iqr` to verify whether degraded calibration quality predicts elevated ML/rule errors (justifying minimum `confidence` / `clean_ratio` cutoffs).
4. **Uncertainty Quantification (Cluster Bootstrap 95% CIs)**:
   - Compute non-parametric **participant-cluster bootstrap 95% confidence intervals** (`1,000–2,000` resamples over independent `participant_id` clusters — *never* naive window-level i.i.d. CIs which severely underestimate variance due to within-participant correlation!).
5. **No Tuning Rule**:
   - Fix baseline candidate models (`Logistic Regression` & `Random Forest` baseline configs) cleanly during initial parity validation; prohibit iterative feature/hyperparameter optimization against validation folds until sample size ($N \ge 50$) permits nested CV or clean dev/test split separation.
