# Phase 4.1.6 — Personal Calibration Strategy Audit

**Scope**: Analytical evaluation of personal neutral calibration protocol requirements grounded in `src/sleepwatch/config.py` (`CalibrationQualityConfig`, `CALIBRATION_SCHEMA_VERSION = "1.0"`), `src/sleepwatch/calibration.py`, `src/sleepwatch/ml/feature_builder.py` (Schema V2.1 provenance gates), and empirical Fold1 observations (`outputs/ml/phase4_6_generalization_audit/participant_feature_analysis.csv`). **No calibration code, thresholds, or JSON profiles were altered.**

---

## 1. Critical Empirical Code-vs-Data Finding

Comparing existing live calibration quality gates (`CalibrationQualityConfig` in `src/sleepwatch/config.py`) against observed Fold1 **`ALERT`** videos (`n=12` participants):

| Existing Gate Parameter | Value in `CalibrationQualityConfig` | Empirical Fold1 `ALERT` Check (`participant_feature_analysis.csv`) | Implication |
|---|---:|---|---|
| `min_ear` | `0.18` | **`6 / 12` (`50%`) Fold1 `ALERT` videos have mean `avg_ear < 0.18`**: `P01` (`0.1610`), `P02` (`0.1587`), `P03` (`0.1679`), `P07` (`0.1463`), `P09` (`0.1670`), `P10` (`0.1436`). Two more sit barely above (`P05: 0.1811`, `P08: 0.1888`). | **A fixed `min_ear = 0.18` gate systematically rejects narrow-aperture / downward-camera users even when 100% alert.** In future calibration revisions, baseline EAR acceptance should require *stability + eyes-not-mid-blink*, NOT a universal raw `0.18` floor (`min_ear` likely needs lowering to e.g. `~0.10–0.12` paired with relative/landmark aperture checks, verified only on real diverse cameras!). |
| `min_single_eye_ear` | `0.12` | `0 / 12` `ALERT` means below `0.12` (lowest: `P10 right_ear = 0.1382`, `P07 right_ear = 0.1439`). | Margin is tight (`0.138` vs `0.12`); occluded single-eye protection works only above `~0.10–0.12` if camera pitch stays controlled. |
| `max_ear` | `0.65` | `0 / 12` `ALERT` means above `0.65` (`max ALERT mean = 0.5448` on `P12`, `0.5430` on `P11`, `max ALERT window = 0.5858`). | `0.65` safely accommodates wide-aperture/high-angle subjects without triggering false rejections. |
| `max_ear_std` | `0.06` | `2 / 12` `ALERT` 30s-window means exceed `0.06` (`P06: 0.0673`, `P12: 0.0854` — though a dedicated short stillness calibration with outlier MAD filtering already rejects blinks inside short spans!). | Blink outlier rejection (`outlier_mad_multiplier = 3.5`) is mandatory because natural wide-eye users have larger absolute EAR blink excursion (`r=+0.7765` with `ear_p90`!). Note `max_ear_std` itself should eventually scale relatively (e.g., `std / median_ear`) rather than fixed `0.06`. |
| `max_mar` | `0.15` | `0 / 12` `ALERT` means exceed `0.15` (`max = 0.0204` `P06`). | Well-calibrated bound for closed/neutral mouth during silent calibration. |
| `DEFAULT_CALIBRATION_DURATION_SEC` / `MIN` | `6.0s` / `2.0s` (`min_samples=30`) | `6s` works for initial live UI usability (`TemporalAnalysisPipeline`), **but is short for ML distribution anchoring** across blinks and minor micro-adjustments. | ML-grade baseline protocols benefit from `15s–30s` calm neutral capture (while preserving fast live `6s–15s` UX where tolerated). |

---

## 2. Requirements for a Defensible Personal Calibration Protocol

### A. Calibration Duration & Sample Sufficiency
- **Target capture duration**: **`15–30 seconds`** (minimum `>= 10 seconds` / `>= 150` valid face frames @ 15 FPS, vs current live `6.0s` / `30` frames). A 15–30s quiet gaze spans 2–6 natural blinks (`MAD` outlier trimming drops the blink troughs cleanly while leaving `>= 100` crisp neutral open-eye frames) and captures stable pitch/yaw/roll medians and resting percentiles (`p50`, `p80`/`p90` resting open baseline).

### B. Quality Requirements & Outlier Handling
1. **Observation coverage**: `>= 80%` valid face detection during the capture window (and zero single gaps `> 1.0s`).
2. **Active state cleanliness**: Reject blink frames (transient downwards EAR spikes), speaking/yawning frames (`MAR > max_mar`), and rapid pose transitions (`|delta_pitch|`, `|delta_yaw|`, `|delta_roll|` between adjacent frames) using MAD-trimmed robust medians/percentiles (consistent with `CalibrationQualityConfig` architecture, replacing raw `min_ear=0.18` with geometry/landmark sanity checks + bilateral ratio guard).
3. **Stability gate (scale-normalized)**: Require relative EAR dispersion `IQR(EAR_inliers) / median(EAR_inliers)` below a proportional bound (e.g., `<= 0.15–0.20`), rather than a fixed `0.06` unit std that penalizes wide-eyed subjects (`P12`) while passing asleep low-aperture subjects (`0.02`)!
4. **Pose range**: User facing primary work monitor/camera cleanly (`|yaw| <= 15–20°`, `|roll| <= 15°`, stable `pitch` IQR `<= 5–8°`).

### C. Neutral-State Assumptions & User Compliance Verification
- A baseline is **only** valid when the user is **actively instructed and compliant** in an **alert, eyes-open, upright resting posture** looking near the screen/road horizon (NOT passively inferred from the opening `k` seconds of an arbitrary uninstructed video!).
- **Why UTA-RLDD opening segments (`w0`) cannot be treated as neutral baselines (Empirical Verification)**:
  - Even within the first 30s (`w0`), UTA-RLDD classes already diverge (`avg_ear`: `ALERT=0.2903`, `SLIGHTLY_DROWSY=0.3222`, `HIGHLY_DROWSY=0.2520`; `ear_std`: `ALERT=0.0339`, `SLIGHTLY_DROWSY=0.0616`, `HIGHLY_DROWSY=0.0485`).
  - Crucially, `HIGHLY_DROWSY` videos show **flat** `avg_ear` across early (`0.2472`), mid (`0.2477`), and late (`0.2441`) terciles (`plot_05`): participants were ALREADY visibly fatigued when recording started! Using `w0` as an alert neutral proxy would normalize drowsy baselines to `relative_ear ≈ 1.0`, masking drowsiness completely.

### D. Explicit Rejection Criteria & Graceful Fallback
Calibration must reject (`CalibrationState.REJECTED` or `INSUFFICIENT_DATA`) and refuse to produce fake baselines whenever:
- Valid non-outlier samples fall below minimum threshold (`min_samples` / `< 50%–80%` clean capture).
- Head pose shifts significantly mid-calibration (re-positioning camera mid-capture).
- Bilateral eye loss / extreme asymmetry suggests occlusion, glasses glare, or single-eye tracking failure.
- **Fallback behavior**: Do NOT substitute `0.21` or synthetic defaults for ML features (`Schema V2.1` provenance remains `uncalibrated_no_baseline` / `threshold_source=none_unavailable`). Preserve Phase 3 rule heuristics cleanly with clear uncalibrated UI notice, or prompt the user to recalibrate under stable seating/lighting.

### E. Camera-Position & Session-Boundary Requirements
- Because Fold1 showed **same-participant `session_eta2 = 0.9832` even exceeding `participant_eta2 = 0.7936`** (P03, P04, P07 jumped `2–3x` between clips due to camera position changes!), a saved calibration baseline is **strictly session/setup-bound**, NOT permanently reusable across moved cameras, laptop lid angles, external webcams, or changed seating distance!
- Trigger invalidation/recalibration warning if persistent pitch offset drifts `> 10–15°` or resting open-eye `ear_p90` shifts `> ±25%` from calibrated neutral pose during sustained alert gaze, or prompt quick calibration on camera/session start.

### F. Mandatory vs Optional Calibration & Dual-Track Architecture
- **For baseline-conditioned ML models (26-feature Schema V2.1 utilizing `perclos`, `relative_ear_to_baseline`, `blink_rate_per_min`, `prolonged_closure_count`, `head_nod_rate_per_min`, `active_head_down_ms`)**:
  - **Calibration is MANDATORY.** Phase 4.1.5 proved uncalibrated absolute EAR features carry `74%–80%` participant/camera bias and drop cross-subject LR/RF to near chance (`0.27–0.42` Video F1). Baseline-conditioned models MUST refuse inference cleanly when calibration status != `ACCEPTED` (as `MLPredictor` already enforces!).
- **Overall Application Design (`Optional UX` via `Dual-Track` Fallback)**:
  - Track 1 (*Recommended / Calibrated Mode*): Pre-session `15–20s` verified neutral calibration unlocks personal `relative_*`, PERCLOS, blinks, and head nods for both Phase 3 rules and future calibrated ML models.
  - Track 2 (*Uncalibrated Fallback*): Phase 3 `RuleClassifier` remains operational with explicit uncalibrated disclaimer; ML remains disabled unless a validated calibration-free model proves meaningful cross-subject accuracy on much larger multi-camera datasets (`N >= 50–100+` subjects).

### G. Train–Inference Calibration Protocol Parity Rule
- **Hard Rule**: Never train a baseline-conditioned ML model on offline proxy baselines (opening segments, video medians, post-hoc participant means) and deploy it against interactive live dedicated calibration (or vice versa). Training samples for any 26-feature calibrated model **must** carry true pre-session verified neutral calibrations collected under the **exact same protocol, instructions, quality filters, and outlier logic** used during live inference.
