# Phase 4.1.10 — `P001` Repeat-Session Analysis (`S001` vs `S002`) & Corpus Audit

**Scope:** Strictly read-only comparison of `P001__S002__R001` (`2026-12-06T04:47:35+00:00`) against `P001__S001__R001` (`2026-12-04T17:14:48+00:00`), ~`35.5` hours apart, plus an audit of `P004` identity ambiguity across the 5-recording Stage A corpus.  
**Preservation Status:** Zero modifications to source code, thresholds, calibration criteria, existing recordings, metadata, datasets, or trained ML models; **Stage B remains `HOLD / NOT AUTHORIZED` (`PENDING_STAGE_A_REVIEW`)**.

---

## 1. Setup & Metadata Comparability Check (`P001` `S001` vs `S002`)

| Configuration Dimension | `P001__S001__R001` | `P001__S002__R001` | Comparable? |
| :--- | :--- | :--- | :--- |
| **Participant / Recording UUID** | `P001` / `80e7193d...` | `P001` / `c0057549...` | Same anonymous participant ID; distinct recordings |
| **Capture Timestamp (UTC)** | `2026-12-04T17:14:48+00:00` (`00:15` local) | `2026-12-06T04:47:35+00:00` (`11:48` local) | ~`35.5` hrs apart (night vs midday) |
| **Stage & Condition** | `stage_a_technical` / `neutral_natural_blink` | `stage_a_technical` / `neutral_natural_blink` | Identical |
| **Camera Setup & Position** | `CAM_LAPTOP_01` / `laptop_low` (`640x480`, `30.0` req fps) | `CAM_LAPTOP_01` / `laptop_low` (`640x480`, `30.0` req fps) | Identical hardware & angle tag |
| **Lighting & Glasses** | `even_daylight` / `none` | `even_daylight` / `none` | Identical tags |
| **Privacy Settings** | Raw video `OFF`, `Derived Only`, local-only | Raw video `OFF`, `Derived Only`, local-only | Identical (`0` `.avi` files) |
| **Target Duration** | `30.0s` | `30.0s` | Identical |
| **Actual Coverage Parity** | `76.26%` face / `65.71%` valid (`274/417`) | `99.28%` face / `99.28%` valid (`411/414`) | **Major coverage & framing change** (`S002` much cleaner) |

*(Caveat: While declared metadata tags match completely, `P001`'s seated posture shifted noticeably between `S001` and `S002`, and unrecorded daylight intensity shifts between `00:15 AM` indoor/window lighting and `11:48 AM` daylight cannot be ruled out.)*

---

## 2. Side-by-Side Comparison: `P001__S001__R001` vs `P001__S002__R001`

| Metric | `P001__S001__R001` | `P001__S002__R001` | Delta (`S002 - S001`) |
| :--- | :--- | :--- | :--- |
| **Capture Status** | `completed_with_warnings` | **`completed`** | Warnings resolved |
| **Observed Duration / Obs Count** | `30.015s` / `417` | `30.016s` / `414` | `+0.001s` / `-3` obs |
| **Valid Timestamps / Anomalies** | `417/417` (`0` dup/non-mono/inv) | `414/414` (`0` dup/non-mono/inv) | Both clean (`0` anomalies) |
| **Effective FPS / Mean Frame Gap** | `13.86` fps / `72.15 ms` (`max=328 ms`) | `13.759` fps / `72.68 ms` (`max=110 ms`) | Comparable cadence; smoother max gap |
| **Face Tracking Coverage** | `76.26%` (`318/417`; `99` `no_face`) | **`99.28%`** (`411/414`; `3` `no_face`) | **`+23.02 pp`** |
| **Valid Measurement Percentage** | `65.71%` (`274/417`) | **`99.28%`** (`411/414`) | **`+33.57 pp`** |
| **Component Validity (`eye / mouth / pose`)** | `318 / 318 / 274` (`44` `partial_landmarks`) | **`411 / 411 / 411`** (`0` `partial_landmarks`) | Pose failures eliminated (`44 -> 0`) |
| **Missing-Face Intervals & Max Gap** | `4` spans [`6,171 ms` (`0–6.17s`), `203 ms`, `63 ms`, `203 ms`] | `1` brief span [`188 ms` (`4.03–4.22s`, `3` frames)] | Startup `6.17s` dropout eliminated |
| **EAR Mean / Median** | `0.388948` / `0.392203` | `0.305315` / `0.327149` | `-0.083633` / **`-0.065054`** |
| **EAR `p10` .. `p90` (`min`..`max`)** | `0.340657 .. 0.428467` (`0.2892 .. 0.5017`) | `0.154589 .. 0.382374` (`0.0607 .. 0.4910`) | Downward left tail added |
| **EAR IQR / Scaled MAD / Rel IQR** | `0.042963` / `0.030174` / `0.10954` | `0.087524` / `0.057121` / `0.26754` | **`+0.044561` IQR (`2.04x`)** |
| **Left / Right EAR Medians (`Asym Abs`)** | `0.364926` / `0.416528` (`0.053282`) | `0.328131` / `0.326588` (`0.015071`) | Symmetry improved (`-0.038211`) |
| **MAR Median / Mean / Max (`IQR`)** | `0.005973` / `0.008329` / `0.090015` (`0.0044`) | `0.013291` / `0.029650` / `0.314588` (`0.0178`) | Higher mouth motion (`3` brief bursts `>0.15`) |
| **Pitch Median / IQR (`min`..`max`)** | `9.425°` / `4.18°` (`-27.14°..19.46°`) | `2.242°` / `7.91°` (`-11.16°..16.49°`) | **`-7.18°`** median pitch |
| **Yaw Median / IQR (`min`..`max`)** | `8.315°` / `4.13°` (`0.49°..19.28°`) | `2.366°` / `5.39°` (`-10.30°..13.71°`) | **`-5.95°`** yaw (more frontal) |
| **Roll Median / IQR (`min`..`max`)** | `5.883°` / `1.67°` (`0.54°..14.35°`) | `-7.291°` / `3.06°` (`-17.67°..0.86°`) | **`-13.17°`** roll shift |
| **Unchanged `NeutralCalibrator` State** | **`ACCEPTED`** (`247` accepted, `ratio=0.5923`) | **`ACCEPTED`** (`220` accepted, `ratio=0.5314`) | Both `ACCEPTED` |
| **Observer Baseline Median EAR** | `0.393825` | `0.350630` | **`-0.043195`** (`-10.97%`) |

---

## 3. Why EAR Median Decreased (`0.3922 -> 0.3271`) and EAR IQR Doubled (`0.0430 -> 0.0875`)

Frame-by-frame inspection of `measurements.csv` isolates **two distinct, additive mechanisms** (neither implying clinical abnormality):

### Mechanism 1 — Deep Multi-Frame Blink Captures Driving the IQR Expansion (`0.0430 -> 0.0875`)
- In **`S001`** (`274` valid frames across `6.17s–30.02s`), **zero frames recorded `EAR < 0.25`** (`min = 0.289240`, `0` frames `< 0.20`, `0` downward `3.5x MAD` outliers). Natural blinks either did not occur strongly or fell between `~72 ms` sampling frames.
- In **`S002`** (`411` valid frames across `0.0s–30.02s`), **`20` distinct low-EAR `< 0.20` blink runs** occurred (`50` valid frames `< 0.18` [`12.17%`], **`91` valid frames `< 0.25` [`22.14%`]**, minimum `0.0607`, `27` downward `3.5x MAD` outliers), including slightly longer closures in `15–25s` (`6` frames/`344 ms` at `15.38–15.72s`, `7` frames/`454 ms` at `23.19–23.64s`), causing segment IQRs in `15–20s` (`0.1641`) and `20–25s` (`0.1935`) and pulling cohort `p10` from `0.3407` down to **`0.1546`** — nearly doubling raw IQR (`0.0430 -> 0.0875`).
- Removing blink frames (`EAR >= 0.25`, `n=320` open-eye frames in `S002`) brings `S002`'s open-eye IQR right back down to **`0.050383`** (close to `S001`'s `0.043083`).

### Mechanism 2 — Open-Eye Posture/Geometry Baseline Shift (`0.3922 -> 0.3433` open-eye; `0.3938 -> 0.3506` observer)
- Even after excluding all `< 0.25` blink frames, `S002`'s **open-eye median EAR (`0.343252`)** sits `-0.04895` lower than `S001`'s (`0.392203`), and the blink-trimmed `NeutralCalibrator` baseline shifted by `-0.043195` (`0.393825 -> 0.350630`).
- Simultaneously, `P001`'s head posture changed markedly between sittings: `pitch` dropped `-7.18°` (`+9.43° -> +2.24°`), `yaw` centered `-5.95°` (`+8.31° -> +2.37°`), and `roll` shifted `-13.17°` (`+5.88° -> -7.29°`), which eliminated bilateral eye asymmetry (`0.0533 -> 0.0151`) and altered vertical landmark perspective under `laptop_low` angle (`CAM_LAPTOP_01`). Three brief mouth openings (`MAR > 0.15`, `max=0.3146`, spanning `13.47–16.67s`) also appeared in `S002` (`15` frames vs `0` in `S001`).

---

## 4. `NeutralCalibrator` S002 Result (Production Thresholds Unchanged)

- **State:** **`ACCEPTED`** (`reason = "Accepted 220 neutral samples (131 frame-rejected, 63 outliers trimmed)."`).
- **Details:** `acceptance_ratio = 0.5314` (`220 / 414`, well above minimum `25%`), `face_detection_ratio = 0.9928`, `max_pose_iqr_deg = 7.5204°`, `failed_checks = []`, `candidate_baseline_median_ear = 0.350630`.
- **Rejection Causes (`131` frame-level + `63` trimmed outliers):**
  - `Eyes closed — keep both eyes open`: `50`
  - `Unstable eyes / blink transition`: `44`
  - `Mouth open — keep mouth closed`: `15`
  - `Unstable mouth movement`: `10`
  - `Head moving — hold head steady`: `9`
  - `No face detected`: `3`
- Notice why unchanged thresholds handled `S002` effectively: despite natural blinking (`0.0875` total raw EAR IQR), `NeutralCalibrator` filtered out the `94` blink/closed-eye frames and trimmed `63` outlier frames, leaving `220` steady open-eye neutral frames (`53.1%`) cleanly without requiring any threshold edits.

---

## 5. Measurement-Quality Improvement vs Repeatability Assessment

| Dimension | Finding | Interpretation |
| :--- | :--- | :--- |
| **Measurement Quality & Operator Workflow** | **Substantially Improved (`S002` vs `S001`)** | Waiting for seated alignment before pressing Start reduced `no_face` frames from `99` (`6,171 ms` startup gap) to `3` (`188 ms`), eliminated all `44` `pose_valid=False` partial frames (`0` in `S002`), and raised valid yield from `65.71%` to **`99.28%`**. |
| **Baseline Signal Repeatability** | **Not Yet Demonstrated (`-0.043` to `-0.065` EAR Shift; `n=2` sessions only)** | Two sessions showing a `-10.97%` open-eye baseline shift (`0.3938 -> 0.3506`), a `2.04x` raw IQR increase (`0.0430 -> 0.0875`), and `-7.2°` pitch / `-13.2°` roll re-seating shifts **do not establish statistical repeatability**. At `n=2`, session-to-session head tilt and natural blink density clearly move per-session EAR baselines. |

---

## 6. Corpus Audit & `P004` Identity Ambiguity

In `outputs/calibration_pilot/pilot_summary.json` (`5` total recordings, `repeat_recordings_count = 1`, `repeat_sessions_treated_as_independent = false`):
- **`P001`:** `2` recordings (`S001`, `S002`), `1` setup (`CAM_LAPTOP_01`), pooled participant median EAR `0.359676`, `within_participant_ear_median_spread = 0.065054`.
- **`P002`:** `1` recording (`S001`, `R001`), EAR median `0.350805`.
- **`P003`:** `1` recording (`S001`, `R001`), EAR median `0.18551`.
- **`P004`:** `1` recording (`S002`, `R001`), EAR median `0.337146` (`NeutralCalibrator` baseline `0.341422`, `pitch -3.24°`, `yaw -0.93°`, `roll -7.64°`).

**Participant-Count Uncertainty Reported Explicitly:**
- **Recorded Anonymous IDs (`pilot_summary.json`):** **`4`** participant folders (`P001`–`P004`).
- **Estimated True Biological Independent Participants:** **`3` or `4` (uncertain)** — because `P004__S002__R001` originated `7.5` minutes before `P001__S002__R001` during an intended `P001/S002/R001` attempt (and exhibits very similar `roll = -7.64°` vs `-7.29°`, `yaw = -0.93°` vs `+2.37°`, `bilateral asymmetry = 0.0104` vs `0.0151`, and `NeutralCalibrator` baseline `0.3414` vs `0.3506`). Derived metrics cannot prove identity, and `P004` is preserved unmodified (`Do not rename/delete`), so Stage A governance must explicitly report **`4` stored participant IDs (`3–4` distinct individuals pending offline identity confirmation)** rather than assuming `N=4` verified independent humans.

---

## 7. Next Smallest Step & Readiness Gates

- **Stage A Technical Readiness:** **`IN PROGRESS`**
  - Strengths verified: `99.28%` valid yield achieved once framed properly (`P001__S002__R001`), `NeutralCalibrator` robustly recovered open-eye baseline across natural blinks (`S002` `ACCEPTED`), and zero hardware/timestamp bugs observed.
  - Remaining gaps: `eye_level` vs `laptop_low` diagnostic on `P003` (`pose_valid=False` `30.46%` still untested at `eye_level`), `S002` repeats on `P002`/`P003`, offline `P004` identity annotation outside the repo, and formal Stage 0 closure (`desk_validation_results.md` `P000` edge-case log).
- **Stage B Authorization:** **`HOLD / NOT AUTHORIZED`** (`PENDING_STAGE_A_REVIEW`).
