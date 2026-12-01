# SLEEPWATCH AI — Phase 4.1.8: Regression & Preservation Verification Report

## 1. Test Execution Summary (`Phase G`)

- **Command**: `.\.venv\Scripts\python.exe -m pytest -v` (executed after final code & test edits)
- **Result**: **`113 passed in 89.60s`** (`0` failed, `0` skipped)

| Suite File | Count | Result | Coverage Focus |
|---|---:|---|---|
| `tests/test_phase1_core.py` | `11` | `PASSED` | Core config, video I/O, Face Landmarker |
| `tests/test_phase2_features.py` | `14` | `PASSED` | EAR, MAR, Head Pose, legacy calibration compatibility |
| `tests/test_phase3_temporal.py` | `9` | `PASSED` | Tracker, Blink, PERCLOS, Yawn, Head Nod, RuleClassifier |
| `tests/test_phase4_1_temporal_integrity.py` | `7` | `PASSED` | Window boundaries & interval clipping |
| `tests/test_phase4_2_personal_calibration.py` | `10` | `PASSED` | `CalibrationState`, MAD outliers, proxy causality, parity |
| `tests/test_phase4_3_feature_engineering.py` | `8` | `PASSED` | Schema V2.0, coverage, duplicate prevention, signed pose checks |
| `tests/test_phase4_4_schema_v2_1.py` | `11` | `PASSED` | Schema V2.1 provenance, fallback exclusion, V2.1 validation |
| `tests/test_phase4_5_v2_1_experiment.py` | `4` | `PASSED` | V2.1 5-fold CV isolation, scaling, discovery safety |
| **`tests/test_phase4_8_calibration_integrity.py` (NEW)** | **`8`** | **`PASSED`** | Threshold freeze guard; Phase B accepted-anchor & consecutive pose oscillation; multi-frame/NaN/no-face recovery; Phase C `CalibrationProgress`, burst/pause/duplicate/backwards timestamps; Phase D independent `max_pose_iqr_deg` & coverage `failed_checks`; Phase E live/offline signed parity & `±15°` symmetric cancellation |
| `tests/test_phase4_ml.py` | `12` | `PASSED` | Manifest, splitting, V1 CV, preprocessing, checkpoints |
| `tests/test_phase5_dashboard.py` | `11` | `PASSED` | Dashboard HTTP/SSE, `MonitoringService`, `SessionRecorder` |
| `tests/test_phase6_validation.py` | `8` | `PASSED` | E2E reliability, atomic saves, launcher preflight |

---

## 2. Preservation & SHA-256 Verification

All protected datasets, V1/V2.1 models, CV evaluation reports, audit artifacts, Phase 4.1.7 design documents, and `neutral_baseline.json` matched pre-Phase-4.1.8 SHA-256 hashes identically:

| Protected Asset | Verified SHA-256 Digest |
|---|---|
| `data/processed/uta_rldd_features.csv` | `F0E8AACBBC6291CC346D15E86E2F66A6685473B005367A773297330933CE9560` |
| `data/processed/uta_rldd_features.metadata.json` | `720CA4330F42DA026F2DA3B2CAF726A1C9D0FF9E11AF664BB62BDBF2925FFBBB` |
| `data/processed/uta_rldd_features_v2_1.csv` | `6C3B847F8CCB07864D7B4FCB64D331A94A5EB7BB7B645CCBCD0EB53AD7AD1D69` |
| `data/processed/uta_rldd_features_v2_1.metadata.json` | `845A3777D50AE999372E9B359CF9C04A524598878D7080243E2F87E1927D8A57` |
| `outputs/ml/fold1_cv_evaluation.json` | `0ECB954C26773D2EF10FF4DE14D9D1F8B536DA9785A288ADE5D64F429F0E7741` |
| `outputs/ml/phase4_5_v2_1/evaluation.json` | `77A123DBE33AD3C7EAB7ECEDC75FF8E1E37D519B8AF58B3D412A5EDF94404794` |
| `outputs/ml/phase4_6_generalization_audit/audit_summary_stats.json` | `FFCFC85FA25A953FFE17C33DA0652890DBAFD0B772D74B2E6ECA10F4BACA7DCC` |
| `outputs/ml/phase4_7_calibration_protocol/phase4_7_summary.md` | `7444D8C59826385C81DFE507533E611162FCB3B093C3F416ADBF4382A39DACAF` |
| `models/ml/logistic_regression/model.joblib` | `7E3DFC57209FFC41F5F864F0E24AB5915F4C768CBE261854223FE693F6DCE18E` |
| `models/ml/random_forest/model.joblib` | `2C1B42F3241A3A2E6A1FD51E3770CC6AE31DD36C33AEC820CAB74A8679CE7F31` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/model.joblib` | `99516B7F1FA1C153243F0CB0EDD22BAF8511D253D9E5A57508F66642B7309229` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/model.joblib` | `423E3A99F8135805AABA2CB6F713E2AB90727480ACB3C4501414A57504F27094` |
| `outputs/calibration/neutral_baseline.json` | `32941AC7CC75A9BEA4C1D4E6BF25B66A7239E74641E75CDDF1A0CB6E17ACEFBF` |
