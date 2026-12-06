# Phase 4.1.10 — `P003` Technical Quality Review & Stage A Corpus Assessment (`N=3`)

**Inspection Scope:** Strictly read-only technical review of `P003__S001__R001` (`outputs/calibration_pilot/participants/P003/sessions/S001/recordings/R001/`) and the full current Stage A corpus (`P001`, `P002`, `P003`).  
**Corpus State:** `3` independent participants (`N=3`), `3` total recordings (`0` repeat sessions), `0` corrupted directories, `0` raw video files.  
**Decision:** **`HOLD` on Stage A Sign-Off & Stage B Authorization** (`CONDITIONAL GO` strictly for targeted Stage A hardware/repeatability follow-ups within `N=3–5` target before closing Stage A).

---

## 1. Inspected Artifacts & Privacy / Integrity Verification

### Exact Files Inspected (`P003` Bundle)
On disk under `outputs/calibration_pilot/participants/P003/sessions/S001/recordings/R001/` (referenced conceptually as `P003__S001__R001`):
- `measurements.csv` (`73,230` bytes; SHA-256 `52916729CB3977D0A37FA40DA64602EBAE4F73B02E6CC251F26CC9B0CC7D684C`)
- `metadata.json` (`3,410` bytes; SHA-256 `E1DA4D45FE3B8EF380D1C13166B78DC8006D1D1315A0B4D9675520103F039D7B`)
- `quality_report.json` (`13,291` bytes; SHA-256 `3B8AD836E04ADB4EA3CE02D0EA83A80176E8DE88FD1F1F5A1497767AEFD81954`)
- `quality_report.md` (`3,067` bytes; SHA-256 `F303F8003F4AF60B779C21C49B04A5BC10B10510C7AB43DBF4D1C347DB755FF2`)

### Corpus Outputs Inspected (`outputs/calibration_pilot/`)
- `pilot_manifest.csv` (`1,575` bytes; SHA-256 `2BF6633BD2555ED9C0FC98FB67C18341469ECDA234BB979905F4C0B256D7DAFF`)
- `pilot_summary.json` (`4,398` bytes; SHA-256 `F203B0F51A5B2547D841BA83AE9F0B5666D7B521059CD5DAEF5996B975609F56`)
- `pilot_summary.md` (`1,341` bytes; SHA-256 `E90E2CA096F7BF8603033B5905BEAF0FAAC2AFB37AB342324D6EF70BBAF46D2F`)

### Privacy & Participant Independence Verification
- **Raw Video Disabled / Derived Only:** `metadata.json` confirms `raw_video_recording_enabled=false`, `consent_confirmed=false`, `raw_video_filename=null`, `raw_video_deleted_utc=null`, `local_only=true`, `cloud_upload=false`, `thresholds_modified=false`, and `clinically_validated=false`. Corpus search confirms zero `.avi` or `.mp4` files anywhere in `outputs/calibration_pilot/`. `pilot_manifest.csv` marks `raw_video_present=False` across all three recordings (`Derived Only` in UI).
- **Participant Independence:** `P001` (`80e7193d...`), `P002` (`0dbb3d41...`), and `P003` (`e8ddb482...`) represent `3` distinct anonymous participants with `0` repeat recordings (`repeat_sessions_treated_as_independent=false`). Existing `P001` and `P002` bundles remain byte-for-byte unchanged.

---

## 2. Why `P003` Has `100%` Face Coverage Yet Only `69.54%` Valid Measurements

Inspection of `P003/measurements.csv` and `P003/quality_report.json` shows zero missing-face frames (`face_detected_count = 417 / 417 = 100.0%`, `multi_face_count = 0`, `num_faces = 1` on every row):

| Measurement Validity Breakdown (`417` Total Frames) | Count | Share (%) | `eye_valid` | `mouth_valid` | `pose_valid` | `tracking_quality` |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| Complete valid measurements | `290` | `69.54%` | `True` (`290`) | `True` (`290`) | `True` (`290`) | `good` |
| Incomplete landmark measurements | `127` | `30.46%` | `True` (`127`) | `True` (`127`) | **`False` (`127`)** | **`partial_landmarks`** |
| Missing face (`no_face`) | `0` | `0.00%` | — | — | — | — |
| **Total Detected / Recorded** | **`417`** | **`100.00%`** | **`417 (100%)`** | **`417 (100%)`** | **`290 (69.54%)`** | — |

- **Exact Cause:** `eye_valid` and `mouth_valid` succeeded on **all `417` frames (`100%`)**, and numeric `ear`, `left_ear`, `right_ear`, and `mar` are populated in `measurements.csv` on every frame. The **entire `30.46%` (`127`-frame) validity loss comes exclusively from `pose_valid=False`** (`pitch`, `yaw`, `roll` returned `None` / empty CSV cells by `src/sleepwatch/features/head_pose.py`), which triggers `tracking_quality="partial_landmarks"` in `scripts/calibration_pilot/capture.py:100-134` (`candidate_rejection_reason="Incomplete facial measurements"`).
- **Temporal Clustering of `pose_valid=False` Failures:**
  - `96` of the `127` pose failures (`75.6%`) occurred in the first `15` seconds: `0–5s` (`31/68 = 45.6%`), `5–10s` (`34/70 = 48.6%`), and `10–15s` (`31/71 = 43.7%`), dropping to `11/68` (`15–20s`), `5/70` (`20–25s`), and `14/69` (`25–30s`).
  - Longest continuous invalid-measurement block lasted **`2,375 ms`** (`33` consecutive frames from `9,703 ms` to `12,000 ms`, `idx 134..166`), and the final `12` frames (`29,219 ms` to `30,016 ms`, `idx 405..416`, `797 ms`) also had `pose_valid=False`.

---

## 3. Timestamp Integrity, EAR Distribution, MAR, and Pose Metrics (`P003`)

### Timestamp Integrity
- **Zero Anomalies:** `timestamp_source="monotonic_clock_ms"`, `valid_timestamp_count=417 / 417`, `duplicate=0`, `non_monotonic=0`, `invalid=0`.
- **Duration & Cadence Stability:** `observed_duration_sec=30.016s` (`target=30.0s`), `effective_fps=13.859`, frame gap mean `72.15 ms` (std `12.74 ms`, median `78.0 ms`, IQR `15.0 ms`, min `32.0 ms`, **max `110.0 ms`**), `gaps_over_200ms=0`, `max_continuous_missing_face_ms=0`.

### Exploratory EAR Distribution (`n = 290` Valid Frames)
*(Descriptive telemetry only — low EAR is NOT interpreted as proof of drowsiness or clinical impairment.)*
- **Average EAR (`ear`):** `mean = 0.188121`, `std = 0.095403`, **`median = 0.18551`**, `min = 0.035115`, `p05 = 0.049238`, `p10 = 0.057393`, `p25 = 0.107138`, `p75 = 0.245056`, `p90 = 0.327515`, `p95 = 0.350004`, `max = 0.391571`.
- **Dispersion:** `IQR = 0.137918`, `scaled_mad = 0.101875`, **`relative_iqr = 0.74345`**, `cv = 0.50714`.
- **Laterality:** `left_ear` median `0.175302` (`IQR 0.113133`), `right_ear` median `0.193677` (`IQR 0.160698`); bilateral abs asymmetry median `0.02463` (`rel 0.15229`).
- **Valid EAR Bin Breakdown (`n = 290`):**
  - `< 0.10`: `67` (`23.10%`)
  - `0.10 .. < 0.18`: `76` (`26.21%`) -> **`143 / 290` (`49.31%`) below `0.18`** (`151 / 290 = 52.07%` below `0.20`)
  - `0.18 .. < 0.25`: `77` (`26.55%`)
  - `0.25 .. < 0.32`: `36` (`12.41%`)
  - `>= 0.32`: `34` (`11.72%`)
- **Temporal Trajectory (`5s` windows, valid frames only):** Median EAR stayed low across `0–5s` (`0.1754`, IQR `0.1240`), dropped sharply in `5–10s` (`0.0879`, IQR `0.0833`), remained low in `10–15s` (`0.1531`) and `15–20s` (`0.1787`, IQR `0.1792`), rose during `20–25s` (`0.2325`, IQR `0.0269`), and fell again in `25–30s` (`0.1562`, IQR `0.2217`) before ending on open-eye `partial_landmarks` frames (`0.3316–0.3495` at `29.16s–30.02s`). Note that valid median `0.18551` missed triggering `analyzer.py:618`'s `< 0.18` audit flag by just `0.0055`.

### MAR Distribution & Head Pose Stability (`n = 290` Valid Frames)
- **MAR:** `median = 0.014886`, `mean = 0.08849`, `std = 0.128692`, `IQR = 0.099339`, `p10 = 0.004199`, `p75 = 0.105392`, `p90 = 0.310561`, `p95 = 0.361245`, `max = 0.453327`. Across valid rows, **`67` frames (`23.10%`) had `MAR > 0.15`** (`78` of `417` across all rows), occurring across discrete intervals (`2.06–2.84s`, `6.63–7.05s`, `7.61–7.66s`, `20.81–22.80s`, `25.81–26.99s`, `28.19–28.69s`), with `mar_upper_3p5_mad_count = 84`.
- **Head Pose (on the `290` available frames):**
  - `pitch`: `median = 8.60°`, `mean = 8.54°`, `IQR = 5.20°` (`min = 2.50°`, `max = 19.76°`)
  - `yaw`: `median = 10.16°`, `mean = 10.33°`, `IQR = 2.59°` (`min = 0.08°`, `max = 20.00°`)
  - `roll`: `median = 1.72°`, `mean = 0.99°`, `IQR = 1.24°` (`min = -7.36°`, `max = 6.06°`)
  - `max_pose_iqr_deg = 5.197669°` (moderate spread on *successful* pose solves, while `30.46%` of frames failed pose estimation altogether).

---

## 4. Why Live UI `EAR (Avg)` (`0.3408`) Differs From Report Median (`0.18551`)

Yes — the difference is **expected** from how the two interfaces aggregate and filter measurements:
1. **Single-Frame Bilateral Mean vs 30-Second Valid-Frame Median (Primary Cause):** In `scripts/calibration_pilot/web/index.html:178`, `app.js:191`, and `capture.py:767`, the live tile labeled `EAR (Avg)` displays `(left_ear + right_ear) / 2` for the **single most recent frame only** — NOT a temporal average over the recording. In `P003/measurements.csv`, the final frame (`observation_index = 416`, `elapsed_ms = 30016`) recorded:
   - `ear = 0.34084` -> rounded to **`0.3408`**
   - `tracking_quality = "partial_landmarks"`
   - `pose_valid = False` -> `pitch = None` -> displayed as **`--`**
   When capture ended at `30.016s`, the UI held that final frame's live values (`0.3408`, `partial_landmarks`, `--`) directly in the metric tiles while `Last Saved Recording` reported the session-wide summary (`median = 0.18551`).
2. **Valid-Only Filtering Exclusion (`pose_valid=False` Frames Held Higher EAR):**
   - On the `290` complete (`pose_valid=True`) frames analyzed in `quality_report.json`, **`mean` (`0.188121`)** and **`median` (`0.18551`)** agree closely.
   - Across the **`127` excluded `partial_landmarks` (`pose_valid=False`) frames**, EAR was substantially higher (**`median = 0.257618`, `mean = 0.24906`**, reaching `0.3316–0.3495` in `29.16s–30.02s`). Across all `417` `eye_valid=True` frames without pose filtering, `median = 0.204781` and `mean = 0.20668`.
   - Therefore, showing **`0.3408`** alongside `partial_landmarks` / `--` on live UI while reporting **`0.18551`** in `quality_report.json` is normal pipeline behavior (last-frame instantaneous bilateral mean vs valid-frame recording median), though it reinforces why operators must read the saved `Last Saved Recording` card and quality report rather than live tiles for session metrics.

---

## 5. Descriptive Cross-Participant Corpus Comparison (`P001`, `P002`, `P003`)

All three captures shared identical declared setup tags (`stage_a_technical`, `neutral_natural_blink`, `CAM_LAPTOP_01`, `laptop_low`, `even_daylight`, `glasses_worn=none`, `640x480`), representing `3` independent participants and `0` repeat recordings:

| Metric | `P001__S001__R001` | `P002__S001__R001` | `P003__S001__R001` | Corpus `N=3` Median |
| :--- | :--- | :--- | :--- | :--- |
| **Capture Status** | `completed_with_warnings` | `completed` | `completed` | — |
| **Duration / FPS** | `30.015s` / `13.86 fps` | `30.047s` / `13.745 fps` | `30.016s` / `13.859 fps` | `13.859 fps` |
| **Timestamp Anomalies** | `0` | `0` | `0` | `0` |
| **Face Coverage % (`no_face`)** | `76.26%` (`99`) | `97.10%` (`12`) | `100.00%` (`0`) | `97.10%` |
| **Valid Measurement %** | `65.71%` (`274/417`) | `89.37%` (`370/414`) | `69.54%` (`290/417`) | `69.54%` |
| **Partial Landmarks (`pose_valid=False`)** | `44` (`10.55%`) | `32` (`7.73%`) | `127` (`30.46%`) | `44` |
| **EAR Median (`Mean`)** | `0.3922` (`0.3889`) | `0.3508` (`0.3217`) | `0.1855` (`0.1881`) | `0.3508` |
| **EAR IQR (`Rel IQR`)** | `0.0430` (`0.1095`) | `0.1346` (`0.3836`) | `0.1379` (`0.7435`) | `0.1346` (`0.3836`) |
| **Valid `EAR < 0.18` / `MAR > 0.15`** | `0` / `0` | `52` / `64` | `143` / `67` | — |
| **Max Pose IQR (`deg`)** | `4.18°` | `11.72°` | `5.20°` | — |
| **Production `NeutralCalibrator`** | **`ACCEPTED`** (`ratio=0.5923`) | **`REJECTED`** (`max_ear_std`, `0.3961`) | **`REJECTED`** (`min_acceptance_ratio`, `0.1583`) | `1/3 ACCEPTED` |

- Across `N=3`, **every recording under `CAM_LAPTOP_01` (`laptop_low`) had `pose_valid=False` losses** (`7.7%`, `10.6%`, `30.5%`), suggesting upward low-angle laptop webcam geometry consistently challenges 6-point PnP convergence — especially when eye/eyelid or facial geometry shifts.
- Cohort median EAR across `N=3` is `0.350805` with **wide inter-participant span (`0.18551` to `0.392202`, cohort `IQR = 0.103346`)**, reinforcing Phase 4.1.6's caution against fixed cross-subject EAR baselines.

---

## 6. Five-Tier Readiness Breakdown & Final Recommendation

| Assessment Dimension | Status | Evidence |
| :--- | :--- | :--- |
| **1. Capture Completion** | **`PASS`** | All `3` participants finished full `~30s` captures with `0` crashes, `0` timestamp anomalies, `~13.8 fps`, and `100%` Derived-Only privacy. |
| **2. Measurement Quality** | **`FAIL / UNRESOLVED GAPS`** | Only `1/3` (`P001` post-startup) achieved tight `EAR IQR` (`0.043`); `P003` lost `30.46%` valid frames solely to `pose_valid=False` (longest dropout `2,375 ms`) and recorded `MAR > 0.15` on `23.1%` of valid frames; `P002` had `15.1%` `<0.20` EAR & `-92°` pitch flip; `0` `eye_level` and `0` `S002` repeat checks exist. |
| **3. Calibration Observer (`NeutralCalibrator`)** | **`2 / 3 REJECTED`** | `P001` = `ACCEPTED` (`59.2%`); `P002` = `REJECTED` (`39.6%`, `max_ear_std`); `P003` = `REJECTED` (`15.8% < 25%` minimum, `143` low-EAR + `127` pose-invalid + `34` mouth-open rejections). |
| **4. Stage A Technical Readiness** | **`NOT PASSED YET`** | Minimum headcount (`N=3`) is reached, but quality/protocol checks remain incomplete without `eye_level` camera tests, pose-dropout root-cause confirmation, and at least repeat sessions (`S002`) verifying intra-subject repeatability. |
| **5. Stage B Authorization** | **`HOLD / NOT AUTHORIZED`** | Governance flag remains `PENDING_STAGE_A_REVIEW` (`0 / 25–30` Stage B recordings). |

### Recommendation: **`HOLD` Stage B & Stage A Sign-Off (`CONDITIONAL GO` Only for Targeted Stage A Follow-Up Captures)**

- **Do NOT proceed to Stage B (`HOLD`):** Advancing `25–30+` participants onto `CAM_LAPTOP_01` (`laptop_low`) before diagnosing why `30.5%` of `P003` frames failed `pose_valid` (`estimate_head_pose`) and why `2/3` participants triggered `MAR > 0.15` / `NeutralCalibrator = REJECTED` risks invalidating a large corpus.
- **Conditional Action Within Stage A (`CONDITIONAL GO` for `P004`–`P005` + `S002` Technical Checks):**
  1. Keep `P001`, `P002`, and `P003` unmodified in the corpus.
  2. Diagnose why `pose_valid=False` (`127` frames in `P003`) fires on `laptop_low` even when `face_detected=True` and `eye/mouth` succeed (inspecting `eye_level` vs `laptop_low` camera position first via `S002` or `P004`–`P005`, without altering `src/sleepwatch/` thresholds blindly).
  3. Require repeat sessions (`S002`) for `P001`–`P003` (or `P004`–`P005`) comparing `laptop_low` vs `eye_level` so Stage A repeatability (`repeat_sessions_treated_as_independent=False`) can actually be quantified.
  4. Reinforce participant framing & mouth/gaze instruction compliance (`neutral_natural_blink` without talking or exaggerated mouth opening) and advise operators to inspect `quality_report` / `Last Saved Recording` rather than single-frame live `EAR (Avg)`.
