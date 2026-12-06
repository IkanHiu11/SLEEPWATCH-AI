# Phase 4.1.10 — `P003` Camera-Position Diagnostic Technical Review (`laptop_low` vs `eye_level`)

**Audit Scope:** Strictly read-only technical review of `P003__S001__R001` (`laptop_low`) and `P003__S001__R002` (`eye_level`).  
**Preservation Status:** Zero modifications to source code, calibration thresholds, ML models, metadata, or any existing recording (`P001`–`P004`); `P004` biological identity uncertainty remains preserved (`3–4` true volunteers across `4` recorded IDs); **Stage B remains `HOLD / NOT AUTHORIZED` (`PENDING_STAGE_A_REVIEW`)**.

---

## 1. Experimental Setup & Controlled Variables

| Experimental Factor | `P003__S001__R001` (`laptop_low`) | `P003__S001__R002` (`eye_level`) | Control Status |
| :--- | :--- | :--- | :--- |
| **Participant / Session** | `P003` / `S001` (`uuid=e8ddb482...`) | `P003` / `S001` (`uuid=3950dccd...`) | Held constant (same volunteer & session) |
| **Recording Timestamp (UTC)** | `2026-12-06T04:24:56.747733+00:00` | `2026-12-06T05:04:38.865503+00:00` | ~`39.7` minutes elapsed (`same sitting` confirmed by operator) |
| **Pilot Stage & Condition** | `stage_a_technical` / `neutral_natural_blink` | `stage_a_technical` / `neutral_natural_blink` | Held constant |
| **Camera Setup & Index** | `CAM_LAPTOP_01` (`camera_index=0`, `640x480`, `30.0` req fps) | `CAM_LAPTOP_01` (`camera_index=0`, `640x480`, `30.0` req fps) | Same physical webcam (`CAM_LAPTOP_01`) elevated |
| **Camera Position Tag** | **`laptop_low`** | **`eye_level`** | **Intentional independent manipulation** |
| **Lighting & Eyewear** | `even_daylight` / `none` | `even_daylight` / `none` | Held constant in metadata |
| **Duration Target** | `30.0s` | `30.0s` | Held constant |

---

## 2. Recording Integrity & Privacy Verification

Both recordings satisfy all Stage A local-only privacy invariants with zero overwrites or raw video artifacts:
- **`P003__S001__R001` (`measurements.csv` SHA-256 `52916729CB3977D0A37FA40DA64602EBAE4F73B02E6CC251F26CC9B0CC7D684C`, `metadata.json` `E1DA4D45FE3B8EF380D1C13166B78DC8006D1D1315A0B4D9675520103F039D7B`):** `raw_video_recording_enabled=false`, `consent_confirmed=false`, `local_only=true`, `cloud_upload=false`, `raw_video_filename=null`, `thresholds_modified=false`, `clinically_validated=false`.
- **`P003__S001__R002` (`measurements.csv` SHA-256 `4A4CB360657E856FDA0F3B82B62AC4AF69519A67B8795ACB24A059C6E7B07D0D`, `metadata.json` `F970CC7568A33AAB2EC196D195ED607FAA85FC373E7B9D51344D6ED80A0CAAB6`):** `raw_video_recording_enabled=false`, `consent_confirmed=false`, `local_only=true`, `cloud_upload=false`, `raw_video_filename=null`, `thresholds_modified=false`, `clinically_validated=false`.
- Corpus-wide check confirms **`0` `.avi` / `.mp4` files** anywhere in `outputs/calibration_pilot/` and **`Derived Only`** status on both recordings.

---

## 3. Stratified Side-by-Side Comparison (`laptop_low` vs `eye_level`)

| Metric Category | `P003__S001__R001` (`laptop_low`) | `P003__S001__R002` (`eye_level`) | Stratum Difference (`eye_level - laptop_low`) |
| :--- | :--- | :--- | :--- |
| **Capture Status** | `completed` | `completed` | Clean completion in both |
| **Observed Duration / Obs** | `30.016s` / `417` | `30.016s` / `408` | Same duration / `-9` obs |
| **Effective FPS & Frame Gaps** | `13.859` fps (`mean 72.15 ms`, `max 110 ms`) | `13.559` fps (`mean 73.75 ms`, `max 125 ms`) | Both `0` gaps `> 200 ms` |
| **Timestamp Anomalies** | `0` dup / `0` non-mono / `0` inv (`417/417`) | `0` dup / `0` non-mono / `0` inv (`408/408`) | Clean `monotonic_clock_ms` in both |
| **Face Tracking Coverage** | `100.0%` (`417/417`; `0` `no_face`) | `98.77%` (`403/408`; `5` `no_face`) | `-1.23 pp` |
| **Valid Measurement Coverage** | `69.54%` (`290/417`) | **`98.28%` (`401/408`)** | **`+28.74 pp`** |
| **Landmark Flags (`eye / mouth / pose`)** | `417 / 417 / 290` (`pose_valid=69.54%`) | `403 / 403 / 401` (`pose_valid=98.28%`) | `+28.74 pp` pose availability |
| **Pose-Invalid Frames (`partial_landmarks`)** | **`127` (`30.46%`)** | **`2` (`0.49%`)** | **`-125` frames (`-29.97 pp`)** |
| **Tracking Dropout (Max Continuous Gap)** | `0 ms` missing-face / **`2,375 ms` invalid-pose** | `140 ms` missing-face / `297 ms` invalid | Continuous pose dropout reduced `-2,078 ms` |
| **Valid EAR Distribution (`count`)** | `n=290`: `med 0.18551` (`mean 0.188121`), `IQR 0.137918` (`rel 0.74345`), `p10..p90 0.0574..0.3275` | `n=401`: **`med 0.30882`** (`mean 0.299965`), **`IQR 0.061176`** (`rel 0.19810`), `p10..p90 0.2325..0.3561` | `+0.12331` median / `-0.076742` IQR |
| **Low-EAR Tail (`< 0.18` / `< 0.20`)** | `143/290` (`49.31%`) / `151/290` (`52.07%`) | `22/401` (`5.49%`) / `31/401` (`7.73%`) | `-43.82 pp` share `< 0.18` |
| **Open-Eye EAR Subset (`EAR >= 0.25`)** | `n=70/290` (`24.1%`): **`med 0.319409`**, **`IQR 0.052843`** (`mean 0.318553`) | `n=346/401` (`86.3%`): **`med 0.317288`**, **`IQR 0.052728`** (`mean 0.317163`) | **`-0.002121` med / `-0.000115` IQR** |
| **MAR Distribution (`count`)** | `n=290`: `med 0.014886` (`mean 0.088490`, `IQR 0.099339`, `max 0.453327`, `67` frames `>0.15` [`23.10%`]) | `n=401`: `med 0.014758` (`mean 0.023230`, `IQR 0.010106`, `max 0.453492`, `6` frames `>0.15` [`1.50%`]) | `MAR > 0.15` frequency `-21.60 pp` |
| **Pitch Median / IQR (`min..max`)** | `+8.597°` / `5.198°` (`+2.50°..+19.76°`) | **`-8.091°`** / `6.609°` (`-20.68°..+9.49°`) | `-16.689°` shift (aligned to eye horizon) |
| **Yaw Median / IQR (`min..max`)** | `+10.156°` / `2.592°` (`+0.08°..+20.00°`) | **`+1.239°`** / `3.979°` (`-6.34°..+19.07°`) | `-8.917°` shift (more frontal) |
| **Roll Median / IQR (`min..max`)** | `+1.718°` / `1.236°` (`-7.36°..+6.06°`) | `-2.576°` / `6.807°` (`-13.25°..+6.63°`) | `-4.294°` shift (`max_pose_iqr_deg 5.20° -> 6.81°`) |
| **`NeutralCalibrator` Observer** | **`REJECTED`** (`ratio=0.1583`, `66` acc, `min_acceptance_ratio`, `127` Incomplete / `143` Eyes closed / `34` Mouth open) | **`ACCEPTED`** (`ratio=0.7353`, `300` acc, `max_pose_iqr=8.35°`, `failed_checks=[]`, **`baseline=0.312392`** [`2` Incomplete / `22` Eyes closed / `5` Mouth open]) | Acceptance **`+57.70 pp`** |

---

## 4. Technical Measurement Quality vs Behavioral Co-Variation

1. **Technical Measurement Quality (`pose_valid` Solve Availability):** Under `laptop_low` (`R001`), face/eye/mouth tracking ran cleanly (`100%`), yet OpenCV 6-point PnP (`pose_valid`) failed on `127` frames (`30.46%`, max gap `2,375 ms`). With the same `CAM_LAPTOP_01` elevated to `eye_level` (`R002`) — alongside frontal alignment (`yaw` `+10.16° -> +1.24°`, `pitch` `+8.60° -> -8.09°`) — `pose_valid` failures almost vanished (`2` frames, `0.49%`), raising complete valid coverage from `69.54%` to **`98.28%`**.
2. **Behavioral Co-Variation:** `R002` simultaneously showed much higher protocol steadiness on non-pose channels: mouth-opening bursts (`MAR > 0.15`) dropped from `23.10%` (`67` frames) in `R001` to `1.50%` (`6` frames) in `R002`, and low-EAR `< 0.18` frames fell from `49.31%` (`143` frames) to `5.49%` (`22` frames). Both pose recovery and behavioral steadiness contributed simultaneously to the `NeutralCalibrator` jump (`15.83% REJECTED` -> `73.53% ACCEPTED`), and telemetry cannot isolate how much of the behavioral shift resulted from camera comfort vs participant practice/fatigue differences ~40 minutes later.

---

## 5. Significance of Nearly Identical Open-Eye EAR Medians

Across both camera positions, filtering to open-eye frames (`EAR >= 0.25`) reveals virtually identical baseline central tendency and spread:
- **`R001` (`laptop_low`, `n=70`):** median **`0.319409`**, IQR **`0.052843`**
- **`R002` (`eye_level`, `n=346`):** median **`0.317288`**, IQR **`0.052728`** (and `NeutralCalibrator` baseline **`0.312392`**)

**Why this matters:**
1. It indicates `P003`'s intrinsic open-eye geometric EAR (`~0.317–0.319`) did **not** jump artificially by `+0.123` due to camera elevation alone.
2. Instead, the dramatic shift in whole-recording valid `EAR median` (`0.18551 -> 0.30882`) and overall `EAR IQR` (`0.13792 -> 0.06118`) occurred because `R001`'s valid pool contained `49.3%` closed/low-EAR frames (`< 0.18`) while excluding `127` pose-invalid frames (`70` of which were `>= 0.25`; across all `417` `eye_valid` frames in `R001`, open-eye `>= 0.25` was `140` frames, `median=0.326955`), whereas `R002` captured `86.3%` stable open-eye frames cleanly with minimal pose exclusions.

---

## 6. Limitations, Stratum Separation, and Corpus Context

1. **Strict Small-Sample & Causal Boundaries:** This audit reflects **one participant (`P003`) and two unrandomized captures (`R001`, `R002`)**. Camera height changed alongside time (`+40 min`), head yaw (`+10.2° -> +1.2°`), and behavioral eye/mouth stability. It provides **zero basis** for causal claims, population-level generalization, production threshold changes, or clinical alertness inference.
2. **Eye-Level Status (`Promising, Not Universally Validated`):** Elevating `CAM_LAPTOP_01` to `eye_level` was associated with near-complete pose recovery and clean `NeutralCalibrator` acceptance in `P003`; however, `P004__S002__R001` and `P001__S002__R001` also achieved `0%` pose failures at `laptop_low` once settled. `eye_level` is therefore **promising for further controlled testing across additional participants/setups**, not a universally validated camera rule.
3. **Mandatory Stratum Separation (`pilot_summary.json` Caveat):** Unmodified `analyze_pilot_corpus()` in `scripts/calibration_pilot/analyzer.py:905-948` does not separate `camera_position_tag` and automatically reports a pooled `P003` `within_participant_ear_median_spread = 0.12331` and `participant_median_ear = 0.247165` across `R001` (`laptop_low`) + `R002` (`eye_level`). All Stage A repeatability calculations MUST keep `laptop_low` and `eye_level` separated (`pilot_manifest.csv` stratified by `camera_position_tag`) rather than citing the pooled spread.
4. **Corpus & Governance Gates Unchanged:** `outputs/calibration_pilot/` holds `6` recordings (`P001`–`P004`; `2` repeats; `P004` identity uncertainty [`3–4` actual individuals] preserved untouched; `0` corrupted dirs; `0` `.avi` files). **Stage A remains `IN PROGRESS`**; **Stage B remains `HOLD / NOT AUTHORIZED`**.
