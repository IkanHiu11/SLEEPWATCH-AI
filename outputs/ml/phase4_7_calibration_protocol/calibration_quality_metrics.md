# SLEEPWATCH AI — Phase 4.1.7: Calibration Quality Metrics & Gate Audit

**Principle**: Quality gates verify that a neutral baseline capture is **temporally sufficient, geometrically trackable, stable, and free of gross artifacts** — *never* that every human eye must conform to one universal raw EAR number (`min_ear = 0.18`).

---

## 1. Why Universal Raw EAR Acceptance Gates Fail

In the current codebase (`CalibrationQualityConfig` in `src/sleepwatch/config.py`):
- `min_ear = 0.18` rejected `6/12` (`50%`) of UTA-RLDD Fold1 `Alert` clips in Phase 4.1.2 (`5,070` frame rejections) because narrow palpebral apertures or slightly upward camera angles naturally yield `ALERT EAR = 0.144–0.168`.
- `max_ear_std = 0.06` penalizes healthy wide-eyed users (`P06=0.0673`, `P12=0.0854` alert windows) because raw EAR variance scales proportionally with resting EAR (`r = +0.7765` with `ear_p90` in Phase 4.1.6).
- **Hard Rule**: Any proposed calibration quality threshold below represents an **engineering hypothesis requiring validation on multi-subject calibrated pilot recordings** — NO numerical cutoff is frozen until tested across diverse eye apertures and camera angles.

---

## 2. Feasibility & Justification Audit of Calibration Quality Indicators

| Metric Indicator | Mathematical Definition | Purpose in Calibration Gate | Current Code Gap / Scale Sensitivity | How to Validate Before Freezing Threshold |
|---|---|---|---|---|
| **1. Measurement Coverage** | `valid_face_frames / total_captured_frames` AND `valid_duration_ms / elapsed_duration_ms` | Ensures landmark detector sees a stable full face rather than sparse noisy glimpses. | Phase 4.1.6 showed coverage drops (`< 0.99`) correlate with `3.89x` `ear_std` spikes; current `min_acceptance_ratio = 0.25` is very permissive (passes if 75% frames fail!). | Measure baseline `p50` drift (`|EAR_subset - EAR_clean|`) across simulated/real partial occlusion rates (`50%`, `70%`, `80%`, `90%`) in pilot calibration sessions; set minimum clean coverage where baseline shift stays `< 3%`. |
| **2. Tracking Continuity** | `max_consecutive_missing_face_ms` & count of timestamp jumps `> max_frame_gap_ms` | Prevents stitching two disconnected poses separated by a multi-second walk-away / camera adjust. | Currently `NeutralCalibrator` checks `max_delta_gap_ms = 500` per pair but has **no session-level continuous-gap rejector**: a 5-second total absence mid-calibration passes if 30 burst frames exist around it! | Audit gap distributions in live webcam + seated study recordings; require `max_single_gap_ms` below ~1.5–2.0s so posture remains stationary across the capture interval. |
| **3. Robust EAR Distribution & Resting Quantile** | Compare `median` (`p50`), MAD-trimmed mean, and blink-cleaned upper quantiles (`p60–p80`) | Natural blinking pulls the left tail of EAR downward during a `15–30s` calm gaze. Symmetric averages bias `baseline.ear` slightly lower if frequent blinks occur. | Currently `_filter_mad_outliers` uses symmetric bounds (`max(0.05, 3.5*scaled_MAD)`), which under-trims blinks for small-EAR eyes (`0.15` -> `0.07` has `|delta|=0.08`, close to symmetric floor `0.05`) and leaves blink-recovery tails intact. | Compare test-retest reproducibility (`ICC` & CV%) of post-blink-trimmed `p50` vs `p70/p75` across repeat `20s–30s` calibration sessions under normal vs suppressed vs elevated blink rates. |
| **4. EAR Median & Percentile Spread** | Record `p10, p25, p50, p75, p90` and `(p90 - p10) / p50` | Captures both resting open eye baseline and range of natural micro-blinks/flutter; detects flat-dead/frozen streams (`p90 - p10 ≈ 0` frozen frame). | Already stored in `CalibrationBaseline.percentiles`, but never gated for frozen camera streams (`std == 0`) or abnormal skewness (`p10/p90` collapse while claiming open alert eyes). | Check `p90 / p10` and `(p90 - p10) / p50` across true eyes-open calibrations vs intentional eyes-closed / sleepy calibration stress tests vs static-photo spoof/frozen-frame tests. |
| **5. Scale-Normalized Robust Dispersion** | `relative_ear_iqr = iqr(EAR_inliers) / median(EAR_inliers)` and `relative_ear_mad = scaled_MAD / median` | Verifies steady gaze stability **fairly across both `0.14` and `0.54` eye geometries**. | Replaces fixed raw `max_ear_std = 0.06` & `max_ear_iqr = 0.08` which structurally bias against wide eyes (`P06, P12`). | Compute `relative_ear_iqr` and `relative_ear_mad` across `N >= 50` pilot subjects' alert calm trials vs restless/blinking/squinting failures; check independence from resting `median(EAR)` ($|r| < 0.2$). |
| **6. Outlier Percentage Split** | Separate `blink_or_transient_trimmed_pct` from `hard_tracking_rejected_pct` | Distinguishes **healthy natural blinking** (`~5–15%` transient EAR dips) from **unusable posture/tracking instability** (`> 30–40%` pose/missing-face failures). | Currently `rejected_count` mixes `"No face detected"` with `"Unstable eyes"` cleanly in `rejection_counts`, while `acceptance_ratio` pools both rejections and MAD trims into one scalar. | Inspect acceptance/outlier fraction curves in pilot `15–30s` protocol: verify normal blinking users aren't rejected by transient exclusions while drowsy prolonged-closure users ARE rejected cleanly. |
| **7. Bilateral Measurement Consistency** | Normalized asymmetry `|left_ear - right_ear| / avg_ear`, plus checking both eyes finite & non-collapsed (`> 0.05–0.08` anatomical sanity floor) | Detects single-eye occlusion (hair, hand, extreme glare, side-profile failure) where binocular `avg_ear` masks one corrupt eye landmark. | Phase 4.1.6 measured natural Fold1 `|L - R|` up to `0.027–0.039` (`P04, P08, P11`). `min_single_eye_ear = 0.12` sits perilously close to `P10` right-eye `ALERT` (`0.1382`). Normalized asymmetry handles both `0.14` and `0.54` apertures cleanly! | Validate `|L - R| / avg_ear` distribution across off-axis (`15–20°` yaw) camera placements in pilot data vs simulated one-eye occlusion tests. |
| **8. Pose Stability (`Pitch, Yaw, Roll`)** | `scaled_MAD(pitch/yaw/roll)`, `IQR(pitch/yaw/roll)`, and frame-step velocity | Ensures user held a stable neutral viewing direction so `baseline.pitch/yaw/roll` reflects actual neutral screen posture. | Note `max_abs_pitch_deg = 35°` accommodates realistic `-15°` laptop angles nicely, **but** `max_pose_iqr_deg = 10°` / `max_pose_std_deg = 8°` permits fairly large slow drift within calibration. | Check repeat-session `baseline.pitch/yaw/roll` drift against in-calibration `pose_iqr`: determine what pose IQR ceiling keeps repeated-session `baseline.ear` within `±5%` and `baseline.pitch` within `±2–3°`. |
| **9. Calibration Duration** | Actual timestamp span `last_valid_ts - first_valid_ts` (seconds) + `effective_inlier_span_sec` | Prevents high-FPS bursts (`30–60 FPS` over `1s`) from masquerading as a full `15–30s` neutral window. | Existing `min_duration_sec` protects `evaluate()`, **but** `NeutralCalibrator.progress_ratio()` checks only `min_samples` (`30` frames = `1–2s`) and ignores timestamps! | Compare baseline variance & stability at `5s, 10s, 15s, 20s, 25s, 30s` in pilot sessions to select shortest duration whose test-retest variance plateaus. |
| **10. Minimum Valid Observations** | `inlier_sample_count` scaled consistently with duration & target FPS (e.g., `>= 10s` span AND `>= 100` post-trim inlier frames @ `>= 10–15 FPS`) | Guarantees adequate statistical sample size for quantiles (`p10`, `p50`, `p90`) regardless of webcam framerate (`15 vs 30 FPS`). | Current `DEFAULT_CALIBRATION_MIN_SAMPLES = 30` was sized for a `6s` minimum window (`~2s @ 15 FPS`), too small to reliably estimate lower quantiles if scaled to `15–30s`. | Verify confidence interval width of `median(EAR)` (`bootstrap SE < 0.005`) as a function of FPS (`10, 15, 30`) and duration (`10–30s`). |

---

## 3. Candidate Calibration Acceptance vs Rejection Gate Architecture (To Validate)

```text
Raw Stream [t0, t0 + TargetDuration (e.g. 20s-30s)]
  │
  ├─► Sanity & Geometry Check (NOT universal min_ear=0.18!)
  │     - face_detected == True, all 7 core measurements finite
  │     - EAR > physiological collapse floor (~0.06-0.08, landmark sanity only) and <= 0.70
  │     - Normalized bilateral sanity |L - R| / avg_ear <= validated occlusion bound
  │     - Silent closed mouth MAR <= max_mar (~0.15)
  │     - Head roughly screen-facing (|yaw| <= 20-25°, |roll| <= 20°, |pitch| <= 35°)
  │
  ├─► Blink-Aware & Drift-Safe Stability Cleanup (Do NOT poison _prev reference on rejects!)
  │     - Trim active blink troughs / rapid inter-frame spikes separately from persistent rejects
  │     - Apply MAD / IQR trimming on remaining calm open-eye frames
  │
  └─► Session-Level Acceptance Criteria (All must pass -> ACCEPTED; else REJECTED / INSUFFICIENT_DATA)
        1. Valid elapsed duration >= min_duration_sec AND max single face gap <= max_gap_sec
        2. Post-trim clean open-eye sample count >= min_clean_samples AND >= min_clean_ratio
        3. Scale-normalized EAR stability: IQR(EAR)/p50(EAR) <= calibrated_rel_iqr_max
        4. Pose stability: max(IQR_pitch, IQR_yaw, IQR_roll) <= validated_pose_iqr_max
        5. Explicit user neutral-readiness intent verified ("calibration_source == dedicated_calibration")
```

### Concrete Calibration Failure Checks & Safeguards
- **If a participant closes eyes or nods off *during* calibration**: Blink/closure fraction exceeds transient limit (`clean_open_ratio < min_clean_ratio`), pose/EAR stability fails, OR sustained eye closure duration exceeds normal blink (`> 500–800 ms`) -> **Explicit `REJECTED`**, never accepted as a low-EAR "normal" baseline! *(Notice how sustained-closure detection within calibration prevents drowsy eyes from calibrating cleanly without needing a hard `0.18` raw floor!)*
- **If face is frozen / static image**: Near-zero micro-jitter (`EAR IQR == 0` and `pose IQR == 0` across `> 5s`) -> flag potential frozen camera stream.
- **No synthetic or fallback fabrication**: Rejection always preserves `CalibrationBaseline = None`.
