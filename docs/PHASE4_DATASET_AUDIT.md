# SLEEPWATCH AI — Phase 4 Dataset Audit

## 1. Current Workspace Inspection

Inspected on `2026-11-23`:

- `data/raw/`: Empty (contains only `.gitkeep`). **No raw video dataset downloaded.**
- `data/processed/`: Empty (contains only `.gitkeep`). **No extracted feature tables present.**
- `data/manifests/`: Empty (contains only `.gitkeep`). **No dataset manifests present.**
- `models/`: Contains `face_landmarker.task` (`3,758,596` bytes). **No trained ML models under `models/ml/` yet.**
- `outputs/`: Contains `calibration/neutral_baseline.json` (`348` bytes). **No ML evaluation reports under `outputs/ml/` yet.**
- Existing config & code: `src/sleepwatch/config.py` defines `DATA_DIR`, `MODELS_DIR`, `OUTPUTS_DIR`, `CalibrationQualityConfig`, and `TemporalConfig`; `src/sleepwatch/ml/__init__.py` is currently a placeholder package docstring.

**Conclusion:** No labeled public or private drowsiness dataset is currently present on disk. Therefore, Phase 4 builds the full dataset manifest, feature extraction, label mapping, participant-disjoint splitting, training, evaluation, and comparison infrastructure, without fabricating datasets or claiming real-world model accuracy yet.

---

## 2. Candidate Datasets Assessment

| Dataset | Domain & Format | Participant & Session Structure | Documented Source Labels | License & Access Notes | Role in SLEEPWATCH AI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UTA-RLDD** *(University of Texas at Arlington Real-Life Drowsiness Dataset)* | RGB webcam-style driving videos (`.mp4` / `.avi` / `.mov` depending on distribution), ~60 participants, ~180 videos (~30 hours total) | Participant directories (`participant_1`, ..., or `01`..`60`), 3 recordings per subject | `0` (**Alert**), `5` (**Low Vigilant**), `10` (**Drowsy**) | Academic research use; requires citation of Ghoddoosian et al. (CVPRW 2019). Very large (~tens of GBs); **not auto-downloaded**. | **Primary supervised training & evaluation candidate** for 3-class alertness (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY`). |
| **YawDD** *(Yawning Detection Dataset)* | In-car `.avi` videos under two camera placements: `Dash/` and `Mirror/` | Participant & glasses attributes encoded in filenames (e.g., `1-FemaleNoGlasses.avi`, `23-FemaleNoGlasses-Talking&Yawning.avi`) | `Normal`, `Talking` / `Singing`, `Yawning` (YawDD+ adds binary `Yawn` / `No-Yawn`) | Academic research use with citation (Abtahi et al., ACM MMSys 2014). | **Auxiliary yawning vs. talking test dataset only.** Must **not** be mapped to drowsiness classes (`SLIGHTLY_DROWSY` / `HIGHLY_DROWSY`). |
| **NTHU-DDD** *(NTHU Driver Drowsiness Dataset)* | Simulated IR/grayscale driving clips across scenarios (glasses, night, etc.) | 36 subjects (canonical 18 train / 18 test subject split) | `nonsleepy` / `alert` vs. `sleepy` / `drowsy` (plus yawning/head-nod action labels in sub-annotations) | Restricted academic access; requires signing and submitting the NTHU License Agreement. | **Optional future cross-dataset generalization benchmark.** Do not mix blindly with RGB 3-class UTA-RLDD. |

---

## 3. Critical Constraints & Domain-Gap Findings

1. **No `POSSIBLE_SLEEP` Label in Public Datasets:**
   None of UTA-RLDD, YawDD, or NTHU-DDD provides clinical polysomnography sleep ground truth or a `POSSIBLE_SLEEP` class. Supervised ML models must train **only** on documented dataset labels (`ALERT`, `SLIGHTLY_DROWSY`, `HIGHLY_DROWSY` for UTA-RLDD), while the Phase 3 `POSSIBLE_SLEEP` warning remains an independent, transparent temporal rule for sustained eye closure.
2. **Participant-Disjoint Splitting Required:**
   Sliding windows extracted from the same 10-minute participant video are strongly correlated. Splitting windows randomly across train and test leaks participant identity, camera distance, lighting, and facial geometry. All splits **must** group strictly by `participant_id`.
3. **Driver vs. Meeting Domain Gap:**
   All three candidate datasets depict **drivers** in vehicles, not seated laptop users in online meetings (where talking, looking at dual monitors, typing, and notebook lighting differ significantly). Model metrics measured on UTA-RLDD measure driver-dataset performance only and **cannot** be claimed as validated meeting-monitoring accuracy without dedicated meeting-domain evaluation.

---

## 4. Recommended Preparation Strategy

1. Download **UTA-RLDD** manually from its official source / authorized mirror and place it under `data/raw/uta_rldd/` (preserving participant folders and original state labels).
2. Run `scripts/build_dataset_manifest.py` to generate and validate `data/manifests/uta_rldd_manifest.csv` (checking participant IDs, non-duplicate intervals, video paths, and documented labels).
3. Run `scripts/extract_ml_features.py` to extract bounded 30s temporal window features (`data/processed/uta_rldd_features.csv`) using the exact Phase 1–3 pipeline (`VideoInput` -> `FaceLandmarkerWrapper` -> `FeatureExtractor` -> `TemporalAnalysisPipeline`).
4. Run `scripts/train_ml_baselines.py` to create a strict participant-disjoint split (`StratifiedGroupKFold` / `GroupShuffleSplit`), train `LogisticRegression` and `RandomForestClassifier`, save validated artifacts under `models/ml/`, and store evaluation reports under `outputs/ml/`.
5. Run `scripts/compare_classifiers.py` to compare the ML model against the Phase 3 `RuleClassifier` on held-out test participants.
