# Phase 4.1.6 — Prioritized Experiment Roadmap & Decision Framework

**Core Governance Principle**: No strategy may be promoted solely because it raises CV numbers on the existing 12 UTA-RLDD Fold1 participants (`36` videos). Every experiment below is explicitly classified by scientific readiness, data prerequisites, and anti-leakage rules.

---

## Priority Matrix Overview

| Priority | Experiment Track | Category Tag | Calibration Needed? | New Data Needed? | Rationale & Expected Impact |
|---:|---|---|---|---|---|
| **P1** | Authentic Pre-Session Calibration Protocol Revision + Calibrated Acquisition Design | **`[Requires Verified Calibration Protocol]`** & **`[Requires New Data]`** | **Yes** (`ACCEPTED` baseline) | **Yes** (paired baseline + sessions) | Directly resolves the `77.9%` participant / `98.3%` session EAR variance ceiling and unlocks all 13 behavioral features (`PERCLOS`, blinks, prolonged closures, nods) that boosted `centered_class_eta2` to `0.175`! Fix `CalibrationQualityConfig.min_ear=0.18` blocking 6/12 Fold1 alert users. |
| **P2** | Expand Offline Dataset Beyond Fold1 (`UTA-RLDD Folds 2–5` + Frame/Event Annotated Benchmark) | **`[Requires New Data]`** | Optional (calibration-indep.) / Required for full V2.1 | **Yes** (`>=48–100` subjects) | Eliminates `±11–17%` 2-subject test-fold noise and tests whether calibration-independent scale-invariant features generalize when $N \ge 50\text{–}60$. |
| **P3** | Scale- & Coverage-Invariant Uncalibrated Geometry Diagnostic (Offline Feasibility Check) | **`[Scientifically Defensible]`** *(Diagnostic Hypothesis Check)* | **No** | Optional (test on Fold1 strictly as hypothesis check, validate on Folds 2–5) | Addresses two physical bugs exposed in Phase 4.1.6: (a) removing algebraically redundant EAR copies (`avg/left/right/p90`), (b) scale-normalizing within-window EAR spread (e.g., `std / p90` or `1 - p10/p90` instead of raw scale-confounded `ear_std`), and replacing `missing_face_percentage` with clean quality gating. |
| **P4** | Causal Short-Scale Frame/Blink Transition & Sequence Modeling | **`[Exploratory]`** (Causal Live-Compatible Only) | Paired with P1/P2 for best signal | **Yes** (event labels or Folds 2–5) | Captures sub-window eyelid velocity, closure bout durations, and causal sequence dynamics (`10s–15s` windows) without falling into UTA-RLDD's `w0` non-neutral trap or non-causal future leakage. |
| **P5** | Domain-Matched Seated Meeting Validation Corpus (Webcam Angles + Speech/Note-Taking Confounds) | **`[Requires New Data]`** & **`[Requires Verified Calibration Protocol]`** | **Yes** | **Yes** (target domain) | Mandatory before claiming or enabling real-world meeting attentiveness ML accuracy. |
| **P6** | Alternative Model Families (Regularized/Ordinal/Monotonic GBDT/Mixed-Effects) | **`[Exploratory]`** | Optional | Yes (validate beyond Fold1) | Replace unconstrained RF/LR on collinear features only *after* clean feature representation & sufficient participants ($N \ge 40\text{–}60$) to avoid overfitting 12 subjects. |

---

## Detailed Categorized Roadmap

### 1. `[Scientifically Defensible]` — Hypothesis-Driven Diagnostics (Safe Next Offline Step, Strictly Anti-Tuning)
1. **Collinearity & Scale-Invariance Ablation Hypothesis Check**:
   - Audit showed `avg_ear`, `left_ear`, `right_ear`, `ear_p90` have `r >= 0.988`, `ear_std` correlates `r = +0.777` with `ear_p90`, and `avg_mar` hurt RF OOF (`-0.0372`).
   - *Scientifically defensible test (in future phase)*: Test a pre-registered, fixed-hyperparameter minimal hypothesis (e.g., comparing scale-invariant `ear_p10_to_p90_ratio`, coefficient of variation `ear_std / avg_ear`, bilateral normalized asymmetry `|L - R| / (L + R)`, `ear_iqr / ear_p90`, `pitch_std`, `avg_mar` — **never** iterating feature subsets against Fold1 OOF accuracy!).
   - *Critical restraint*: Even if a normalized dispersion subset improves Fold1 slightly, **do not promote** it to live monitoring based on `n=12` subjects alone; treat any gain strictly as a pre-registered hypothesis for Folds 2–5.
2. **Retrospective vs Causal Baseline Bounds (Benchmark Ceiling Only)**:
   - Keep `participant_centered_class_eta2` (`ear_p10 = 0.1751`) strictly as an analytical upper-bound diagnostic showing *how much predictive signal exists inside subjects once baseline offset is removed*, never as a deployed feature (since full-session centering is non-causal!).

### 2. `[Requires Verified Calibration Protocol]` — Critical Prerequisite Before Full 26-Feature ML
1. **Revise Calibration Quality Gates (Evidence-Backed)**:
   - Phase 4.1.6 proved `CalibrationQualityConfig.min_ear = 0.18` rejects `6/12` (`50%`) alert Fold1 subjects (`P01, P02, P03, P07, P09, P10`) and `max_ear_std = 0.06` rejects wide-eye `P06, P12` alert windows.
   - Next calibration-engineering milestone: validate relaxed aperture floor (e.g., `~0.10` with bilateral sanity + relative dispersion gate `IQR/median <= 0.18`), extend recommended neutral baseline duration to `15–20s`, and log explicit baseline confidence + camera-shift detection rules.
2. **Enforce Train–Inference Calibration Parity**:
   - Only train 26-feature Schema V2.1 models (`perclos`, `relative_ear_to_baseline`, `blink_rate_per_min`, `avg_blink_duration_ms`, `prolonged_closure_count`, `head_nod_rate_per_min`) when **every training clip has a dedicated pre-session verified neutral calibration** collected with the exact same quality gates used in live monitoring.

### 3. `[Requires New Data]` — Breaking the 12-Subject Ceiling
1. **UTA-RLDD Full Multi-Fold Ingestion (`Folds 2–5` -> `60` participants)**:
   - Evaluate official cross-fold protocol (`test = Fold 1` vs `train = Folds 2–5`, etc.) to measure true out-of-dataset stability beyond Fold1.
2. **Seated Webcam / Remote-Meeting Dataset (`N >= 50–100`) with Verified Baselines & Event Labels**:
   - Collect dedicated pre-session `20s` neutral baselines, multi-angle webcams, speech/note-taking negative controls, and timestamped eye-closure/yawn/head-nod ground truth (`10s–15s` window evaluation!).

### 4. `[Exploratory]` — Deferred Until Data/Calibration Readiness
1. **10s / 15s Window Duration Comparison**: Compare `10s`, `15s`, and `30s` causal windows *only* once frame/event-annotated or verified-baseline multi-subject data exists (`10s` on weak video labels amplifies noise).
2. **Causal Within-Session Sequence / Transition Modeling**: Hidden Markov / sliding state-persistence / gradient-boosted ordinal classifiers over `[t-k .. t]` calibrated relative features (`relative_ear`, `perclos`, `prolonged_closure_count`, `relative_pitch_deg`) — **never** across participant boundaries and **never** peering at `t+1`.
3. **Hyperparameter / Architecture Search (LightGBM, Regularized ElasticNet, Ordinal Classifiers)**: Deferred strictly until $N \ge 48\text{–}60$ subjects (nested CV or official held-out Fold test) so tuning degrees of freedom never leak into small validation folds.

---

## Explicit Anti-Overfitting Stop Criteria

- **Do NOT** tune RF depth, LR `C`, decision thresholds, or class weights against the 12 Fold1 participants.
- **Do NOT** deploy any V2.1 ML model into `MonitoringService` (`live_deployment_approved: false`) until:
  1. Verified calibration parity or `N >= 50+` calibrated/multi-domain cross-subject evaluation completes cleanly, AND
  2. Macro F1 and `HIGHLY_DROWSY` recall substantially exceed Phase 3 rules & chance across unseen participants in a domain-appropriate test cohort without high `HIGHLY_DROWSY -> ALERT` miss rates.
