# Phase 4.1.10 — Stage A Repeatability & Diagnostic Comparison Report

> **Status: `STAGE A CLOSED — LIMITED TECHNICAL PILOT` (`2026-12-06`)**  
> **Stage B Authorization:** **`HOLD / NOT AUTHORIZED`** (`PENDING_STAGE_A_REVIEW` / deferred)  
> **Participant Accounting:** **`4` recorded participant IDs (`P001`, `P002`, `P003`, `P004`), representing `3–4` biological participants (identity uncertain due to `P004`)**. Does **not** claim `4` independent participants.

---

## 1. Repeat-Capture Coverage Overview

Out of `6` verified Stage A recordings (`repeat_recordings_count = 2`, `repeat_sessions_treated_as_independent = false`):
- **Cross-Session Same-Setup Repeat Pair (`P001`):** `P001__S001__R001` vs `P001__S002__R001` (~`35.5` hours apart; both `CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `glasses_worn=none`). Detailed in `p001_repeatability_review.md`.
- **Same-Sitting Camera-Position Diagnostic Pair (`P003`):** `P003__S001__R001` (`laptop_low`) vs `P003__S001__R002` (`eye_level`), ~`39.7` minutes apart in one physical sitting on `CAM_LAPTOP_01`. **Strictly separated by `camera_position_tag`** and detailed in `p003_camera_position_review.md`.
- **Untested Repeat Dimensions (`Not physically executed` under minimal Stage A closure):** No `S002` repeats exist for `P002` or `P004`, and no multi-condition captures exist for `off_axis`, varying lighting, glasses (`standard` / `anti_reflective`), or external webcams.

---

## 2. Within-Participant Same-Setup Contrast (`P001`: `S001` vs `S002` at `laptop_low`)

**Verification Basis:** Verified by actual pilot evidence (`p001_repeatability_review.md`).

| Metric | `P001__S001__R001` (`S001`) | `P001__S002__R001` (`S002`) | Observed Change (`S002 - S001`) |
|---|---|---|---|
| Capture Status | `completed_with_warnings` | `completed` | Startup warning resolved |
| Face Tracking / Max Missing Gap | `76.26%` / `6,171 ms` | `99.28%` / `188 ms` | `+23.02 pp` / `-5,983 ms` |
| Valid Measurements / Partial Landmarks | `65.71%` (`274/417`) / `44` (`10.55%`) | `99.28%` (`411/414`) / `0` (`0.00%`) | `+33.57 pp` / pose failures eliminated |
| EAR Median / Raw IQR | `0.392203` / `0.042963` | `0.327149` / `0.087524` | `-0.065054` / `2.04x` IQR |
| Open-Eye Subset (`EAR >= 0.25`) Median | `0.392203` (`IQR 0.043083`) | `0.343252` (`IQR 0.050383`, `n=320`) | `-0.04895` (`20` blink runs `<0.20` isolated to `S002`) |
| Pitch / Yaw / Roll Medians | `+9.425°` / `+8.315°` / `+5.883°` | `+2.242°` / `+2.366°` / `-7.291°` | `-7.18°` pitch / `-5.95°` yaw / `-13.17°` roll |
| `NeutralCalibrator` (Threshold Unchanged) | **ACCEPTED** (`59.2%`, baseline `0.393825`) | **ACCEPTED** (`53.1%`, baseline `0.350630`) | `-0.043195` (`-10.97%` observer baseline) |

**Repeatability Limitation:** Two captures (`n = 2`) on one participant ID improve operator workflow validation (`65.71% -> 99.28%` valid yield), but **do NOT establish statistical within-subject repeatability** — seated head tilt shifts (`-7.2°` pitch, `-13.2°` roll) and session blink density shifted the neutral EAR baseline noticeably between sittings.

---

## 3. Strictly Stratified Camera-Position Diagnostic (`P003`: `laptop_low` vs `eye_level`)

**Verification Basis:** Verified by actual pilot evidence (`p003_camera_position_review.md`). **Strata MUST remain separated and never pooled.**

| Metric | `P003__S001__R001` (`laptop_low`) | `P003__S001__R002` (`eye_level`) | Observed Difference |
|---|---|---|---|
| Face Coverage / Valid Measurements | `100.0%` (`417/417`) / `69.54%` (`290/417`) | `98.77%` (`403/408`) / `98.28%` (`401/408`) | `+28.74 pp` valid yield |
| Partial Landmarks (`pose_valid=False`) | `127` (`30.46%`; max dropout `2,375 ms`) | `2` (`0.49%`; max invalid gap `297 ms`) | `-29.97 pp` pose failures |
| Whole-Recording Valid EAR Median / IQR | `0.185510` / `0.137918` | `0.308820` / `0.061176` | `+0.123310` / `-0.076742` |
| Open-Eye (`EAR >= 0.25`) Median / IQR | `0.319409` / `0.052843` (`n=70`) | `0.317288` / `0.052728` (`n=346`) | Virtually identical (`-0.002121`) |
| `NeutralCalibrator` (Threshold Unchanged) | **REJECTED** (`15.83%`, `min_acceptance_ratio`) | **ACCEPTED** (`73.53%`, baseline `0.312392`) | `+57.70 pp` acceptance ratio |

**Diagnostic & Pooling Limitations:**
- Elevating `CAM_LAPTOP_01` to `eye_level` coincided with near-elimination of `pose_valid=False` losses and stable open-eye EAR medians (`~0.317–0.319`), while behavioral mouth/low-EAR co-variation (`MAR > 0.15` `23.10% -> 1.50%`, `EAR < 0.18` `49.31% -> 5.49%`) and time (`+39.7` min) also changed simultaneously. This single-participant (`n=1`, `2` captures) observation makes `eye_level` **promising for future evaluation only**, not causal or universally validated.
- Unmodified `analyze_pilot_corpus()` in `scripts/calibration_pilot/analyzer.py` pools `R001` (`laptop_low`) and `R002` (`eye_level`) into `within_participant_ear_median_spread = 0.12331` in `pilot_summary.json`; all formal reports must rely on stratified manifests rather than that pooled figure.

---

## 4. Independence & Governance Safeguards

- `analyze_pilot_corpus()` enforces `repeat_sessions_treated_as_independent=False`.
- Because `P004__S002__R001` identity remains unresolved (`3–4` biological individuals across `4` stored IDs), `P004` is kept untouched (`Not pooled with P001`).
- Stage A exploratory comparisons do **NOT** authorize modifying `src/sleepwatch/calibration.py` or opening Stage B (**`HOLD / NOT AUTHORIZED`**).
