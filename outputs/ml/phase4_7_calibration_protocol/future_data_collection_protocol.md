# SLEEPWATCH AI — Phase 4.1.7: Future Data Collection Protocol

**Purpose**: Structured acquisition blueprint for authentic calibrated, multi-camera, seated-webcam study/meeting datasets compatible with SLEEPWATCH AI (`FrameFeatures`, `NeutralCalibrator`, `DatasetManifest`, Schema `2.1`).  
**Scope Note**: Design specification ONLY — no videos were collected, downloaded, or extracted in Phase 4.1.7, and UTA-RLDD (`Fold1`) is treated strictly as driving data, **not** meeting data.

---

## 1. Cohort & Hardware Design Requirements

| Dimension | Minimum Viable Collection Target | Recommended Full Study Target | Specific Factors & Controls Required |
|---|---|---|---|
| **Independent Participants** | `>= 25–30` pilot subjects (for calibration gate & stability validation) | **`N >= 50–100+` independent participants** | Stratified across resting eye aperture shapes (narrow/deep-set to wide-set), ages, skin tones, facial hair, and **eyewear status** (no glasses, standard frames, anti-reflective vs reflective lenses; glasses status locked per calibrated session). |
| **Webcam Hardware Diversity** | `>= 3` camera classes | `>= 5` distinct webcam sensors | Integrated laptop webcams (`720p/1080p` 30 FPS), external monitor USB webcams (`1080p`), low-light auto-exposure cameras (`15–30 FPS` variability captured honestly via hardware timestamps). |
| **Camera Positioning (`camera_position_tag`)** | `3` controlled angles per subject in repeat sessions | Multi-position across setups | **(A)** Eye-level external monitor webcam (`pitch ≈ 0° to -5°`); **(B)** Low laptop screen webcam looking upward/tilt (`pitch ≈ -10° to -20°`, matching `neutral_baseline.json = -14.8°`); **(C)** Slight side off-axis second-monitor camera (`10°–20°` yaw offset) to test bilateral asymmetry (`left_ear` vs `right_ear`). Measure setup height/distance class (`40–80 cm`). |
| **Lighting Conditions** | `2` setups (bright vs dim) | `4` realistic ambient presets | Front daylight/desk lamp (even), overhead office fluorescent, dim evening screen-illuminated face (`low lux` testing auto-exposure noise & tracking continuity), and mild side-window asymmetry (no severe silhouette saturation). |
| **Repeated Independent Sessions** | `>= 2` sessions/subject (same-day repeat + camera-moved repeat) | **`>= 3` sessions/subject on separate days/times** | (1) Same camera setup back-to-back repeat calibration (`test-retest` baseline noise); (2) Same subject after deliberately moving laptop/chair (`cross-setup` shift test); (3) Different times of day (rested morning `ALERT` vs genuine evening/late-night post-work fatigue). |

---

## 2. Session Structure: Strict Separation of Calibration & Evaluation Segments

Each recorded session **MUST** store separate, unmerged media segments/timestamps:

```text
[Session Setup Metadata: participant_id, session_id, camera_setup_id, lighting_tag, glasses_worn]
   │
   ├─► SEGMENT 1: Dedicated Neutral Calibration Capture (30 seconds)
   │     - Prompt: "Sit naturally in your normal working posture looking at the screen center dot.
   │                Keep your mouth gently closed and blink naturally."
   │     - Purpose: Ground-truth testbed to compare 10s/15s/20s/25s/30s sub-windows & quality gates.
   │     - Strictly excluded from all downstream evaluation windows & labels!
   │
   ├─► SEGMENT 2 (Optional Stress Control): Calibration Stress Clips (10–15 seconds)
   │     - Deliberate calibration-rejection scenarios on subset of subjects:
   │       (a) eyes mostly closed/drowsy during calibration, (b) talking during calibration,
   │       (c) continuous looking away/nodding, (d) frozen/occluded face.
   │     - Purpose: Directly test calibration rejection specificity WITHOUT hurting healthy narrow eyes!
   │
   └─► SEGMENT 3: Evaluation Segments (5–15 min per condition under fixed camera setup)
         Must explicitly cover ALL realistic seated meeting / study behaviors:
         1. Quiet Alert Task (alert reading/attention baseline, eyes naturally open + normal blinking)
         2. Alert Speaking / Conversational Meeting Block (`MAR` movement, smiling, conversational nods)
         3. Alert Keyboard / Document Reading Block (sustained mild downward head pitch `-10° to -20°`
            while eyes remain OPEN — critical negative control against false `head_nod` / `PERCLOS`!)
         4. Natural Drowsy / Fatigue Block (genuine late-night/post-sleep-restriction alertness decline,
            KSS >= 6–8, slow blinks, prolonged closures, true head nods — strictly under ethical lab safety, NEVER driving!)
```

---

## 3. Annotation Methodology (Eliminating Weak Video-Level Label Dilution)

Weak whole-video labels (`UTA-RLDD`) conflate brief alert moments with prolonged fatigue across 10 minutes. Future dataset collection requires **two complementary annotation layers**:

1. **Block/Window Vigilance Ground Truth**:
   - **Karolinska Sleepiness Scale (KSS, `1–9`)** or validated behavioral attention scale recorded immediately before/after short `2–3 minute` structured task blocks (`Alert <= 3–4`, `Mild/Slightly Drowsy 5–6`, `Highly Drowsy/Sleepy >= 7–8`), avoiding retrospective memory smoothing over 10+ minutes.
   - Optional objective psychomotor probe (`PVT` reaction lapses) between seated blocks where feasible in lab studies.
2. **Timestamped Frame/Event Annotations (Trained Raters + Inter-Rater Reliability)**:
   - Independently timestamp `[start_ms, end_ms]` for:
     - **Prolonged eye closures (`>= 500 ms`) & microsleep episodes (`>= 2,000–2,500 ms`)** — essential to empirically test `TemporalConfig.ear_close_ratio = 0.62` across narrow (`0.14`) vs wide (`0.54`) human eyes!
     - **True yawns** vs **speech/talking intervals** (`negative control` for `possible_yawn_rate_per_min` and `avg_mar`).
     - **Drowsy head nods** vs **intentional reading/looking-down periods** (`negative control` for `head_nod_rate_per_min` & `active_head_down_ms`).
     - Occlusions / hand-on-face / glasses glare events.
   - Require double-annotation on `>= 15%–20%` of clips to measure Cohen's $\kappa$ inter-rater agreement.

---

## 4. Feasibility & Limitations of Seated Webcam Collection

1. **Authentic Severe Drowsiness Scarcity (`HIGHLY_DROWSY` Class Balance)**: Unlike simulated or sleep-deprived driving simulators, ethically compliant seated desk recordings rarely trigger repeated overt microsleeps unless recorded at genuine late circadian hours or mildly sleep-restricted rest schedules (strictly non-driving, zero safety risk, IRB/consent governed). **Mitigation**: schedule morning rested vs late-evening/post-circadian-dip paired sessions (`with informed consent`).
2. **Domain Confounds in Real Meetings (`Speech` & `Downward Reading`)**: Speaking alters `MAR`, smiling narrows `EAR` slightly (Duchenne smile!), and looking down at a laptop keyboard lowers camera-relative `EAR` and `pitch`. Recording explicit **alert speaking** and **alert reading** control blocks ensures calibration thresholds & future models do not mistake active engagement for drowsiness!
3. **Privacy & Storage Constraints**: Raw video contains identifiable PII (`face`). Pipeline design (`DatasetManifest`) should extract encrypted/access-controlled offline `FrameFeatures` + `CalibrationBaseline` logs under formal participant consent, preserving raw video hashes only inside secure research storage and never leaking personal calibration profiles publicly.
4. **UTA-RLDD vs Target Meeting Domain**: Any data from UTA-RLDD (`Folds 1–5`) remains **auxiliary driver-benchmark evidence** for uncalibrated/temporal dynamics only — **never** cited as proof of seated meeting calibration or deployment performance.
