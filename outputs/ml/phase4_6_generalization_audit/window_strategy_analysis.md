# Phase 4.1.6 — Window Duration Strategy Analysis (5s vs 10s vs 15s vs 30s)

**Scope**: Empirical and engineering evaluation using existing UTA-RLDD Fold1 V2.1 extraction metadata (`702` windows, `36` videos, `12` participants, `target_fps = 15.0`, `window_duration_ms = 30,000`, `window_step_ms = 30,000`). No dataset regeneration was performed.

---

## 1. Empirical Context from Existing 30-Second Extraction

From `audit_summary_stats.json` and `uta_rldd_features_v2_1.metadata.json`:
- **Current volume**: `702` non-overlapping `30s` windows (`14` to `23` windows per ~7–11 min video; `~20` typical, `450` target samples per window at `15 FPS`).
- **Contiguity & coverage**: All 36 videos advance monotonically by `30,000–30,097 ms` (frame-quantized `30s` step). `680/702` windows (`96.9%`) have `100%` (`1.0`) measurement coverage; `11/702` (`1.6%`) drop below `0.99`, and `6/702` (`0.85%`) drop below `0.95` (`min = 0.9067`).
- **Within-video dynamics (`30s` granularity)**:
  - Lag-1 autocorrelation between adjacent 30s windows is **`r = 0.9895`** (`avg_ear`), **`0.9797`** (`ear_p90`), **`0.9541`** (`ear_p10`), **`0.7640`** (`ear_std`), **`0.5012`** (`avg_mar`), and **`0.1867`** (`pitch_std`).
  - Within-video `avg_ear` mean SD across its ~20 windows is modest (`0.0105 ALERT`, `0.0218 SLIGHTLY_DROWSY`, `0.0157 HIGHLY_DROWSY`), while `rule_classifier_state` transitions average `0.0` (`ALERT`), `0.75` (`SLIGHTLY_DROWSY`), and `1.58` (`HIGHLY_DROWSY`).

---

## 2. Comparative Trade-Off Matrix (5s, 10s, 15s, 30s)

| Criterion | `5 seconds` (`75` frames @ 15 FPS) | `10 seconds` (`150` frames @ 15 FPS) | `15 seconds` (`225` frames @ 15 FPS) | `30 seconds` (`450` frames @ 15 FPS, Current) |
|---|---|---|---|---|
| **Fold1 Non-Overlapping Windows** | `~4,212` | `~2,106` | `~1,404` | `702` (observed) |
| **Independent Subjects / Videos** | **`12` subjects / `36` videos** *(6x more correlated rows, NO new subjects)* | **`12` subjects / `36` videos** *(3x more correlated rows)* | **`12` subjects / `36` videos** *(2x more correlated rows)* | **`12` subjects / `36` videos** |
| **Event & Timescale Alignment** | Matches a single **microsleep** (`>=2.5s`) or **yawn** (`~4–6s`), plus ~1–2 blinks (`0.15–0.4s`), but misses blink rates (`blinks/min` quantized to multiples of `12`) and smooths PERCLOS poorly. | Captures 1–4 blinks, full yawn bouts, and `2.5s` microsleep episodes (`25%` of window!), giving fast live alert latency (~10s). | Captures 2–6 blinks, full prolonged closures, reliable percentiles (`p10`, `p90` over 225 frames), and cleaner coverage gating. | Standard **PERCLOS** (`30s` rolling convention), stable blink-rate & IQR (`450` frames), matches `TemporalConfig.window_duration_ms = 30,000`. |
| **Feature Statistical Stability** | **Low**: a single `3s` camera-occlusion or downward glance equals **`60%` missingness** (violating `>=1/3` coverage or collapsing `ear_p10` from 7 frames). One blink drives `ear_iqr`/`ear_std` strongly. | **Moderate**: `p10` summarizes bottom ~15 frames (`~1.0s`); sensitive to a single `3–4s` talking/head-turn burst. | **Good**: `p10` spans ~22–23 frames (`~1.5s`); single transient face dropouts degrade coverage less severely. | **High**: `p10` averages ~45 frames (`~3.0s`); smoothing suppresses isolated artifact frames. |
| **Temporal Alert Latency** | Very fast (`~5s`), but noisy without strong smoothing. | Fast (`~10s` — clinically/operationally responsive for attention shifts). | Responsive (`~15s` sliding every `5s` or `15s`). | **Slow (`30s`)** if evaluated cold/non-overlapping; smears a brief 3s microsleep (`10%` PERCLOS weight in 30s vs `30%` in 10s). |
| **Weak-Label Propagation Risk (`UTA-RLDD`)** | **Severe risk**: A driver labeled `HIGHLY_DROWSY` across a 10-min clip will sit with eyes open and alert during many `5s` slices -> high intra-bag label noise (`false positive` targets during training). | **High risk**: Short `10s` slices capture true alert gaps inside drowsy videos unless event/frame annotations exist. | **Moderate-high risk**: Still mixes alert and drowsy episodes whenever weak video-level labels are broadcast. | **Lower dilution risk for slow tonic fatigue, higher dilution for brief phasic episodes**: captures macroscopic tonic state across 30s, though early alert minutes inside 10-min drowsy clips remain mislabeled. |
| **Compute & Training Cost** | Feature calc `~O(N)` unchanged; downstream ML fit **6x rows** (`RF` & `permutation_importance` 6x slower) without increasing subject $N$. | **3x rows**; trivial sklearn cost on 2.1k rows, ~3x I/O. | **2x rows**; fast sklearn fit. | **Minimal** (`702` rows fit LR+RF+perm in `<15s`). |

---

## 3. Window Overlap Considerations (`step_ms` vs `window_duration_ms`)

- **Current V2.1 config (`step = 30s`, overlap = `0%`) vs V1 (`step = 10s`, overlap = `66.7%`)**:
  - In training on `UTA-RLDD`, **overlapping windows (`step < duration`) do NOT add statistical power** because `participant_id = 12` and `session_id = 36` govern effective degrees of freedom, and adjacent 10s-step 30s windows share 2/3 of identical frames (`r > 0.99` correlation).
  - Worse, heavy overlap skews window-level metrics toward longer videos (`11 min` vs `7 min`) and slows cross-validation/permutation tests without helping generalization.
  - **Where overlap IS valuable**: **Live causal inference** (`30s` or `15s` sliding window evaluated every `1–5s` for responsiveness) and **event-aligned weak-label aggregation / MIL** only if paired with genuine sequence models (and never evaluated by naive window-count inflation!).

---

## 4. Direct Answers on Shortening vs Keeping 30 Seconds

1. **Will changing `30s` -> `5s`, `10s`, or `15s` solve Phase 4.1.5's weak generalization?**
   - **No.** Because `avg_ear` already shows `lag-1 r = 0.9895` across `30s` boundaries and `participant/session eta^2 = 79.4% / 98.3%`, shrinking the window size on uncalibrated UTA-RLDD features will NOT remove participant/session baseline variance (`0.13` vs `0.55`). In fact, shrinking to `5s` with weak video-level labels is **predicted to increase label noise** (short alert spans inside drowsy 10-min clips labeled `HIGHLY_DROWSY`)!
2. **When SHOULD alternative window durations be tested?**
   - **Only under two conditions**:
     1. **For frame/event-annotated or transition-focused datasets**: **`10s` or `15s` windows** (with valid calibration) dramatically improve detection of phasic microsleeps (`2–4s`) and transient eyelid/head-nod episodes that get averaged out across `30s` (`10%` vs `25%–33%` weight), while still retaining `150–225` frames for robust median/IQR estimation (`min_valid_observation_ms >= 5s–8s`).
     2. **For multi-scale live inference**: combining a **fast `10s` phasic buffer** (catching acute prolonged closures/nods) with a **slow `30s` tonic buffer** (PERCLOS & blink rate), keeping training and inference window contracts strictly matched.
3. **Why `5s` is generally NOT recommended as a standalone ML window here**:
   - At `15 FPS`, `5s` contains only `75` frames. A single natural `300ms` blink occupies `6%` of frames, talking/laughing or a brief rear-mirror check corrupts `ear_p10` / `ear_iqr` / `pitch_std`, and blink rate resolution quantizes to `12 blinks/min` increments.
