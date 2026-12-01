# SLEEPWATCH AI — Phase 4.1.9: Pilot Testing & Preservation Verification Report

## 1. Automated Test Execution Summary

- **Command**: `.\.venv\Scripts\python.exe -m pytest -v` (executed after final edits to `scripts/calibration_pilot/` and `tests/test_phase4_9_calibration_pilot.py`)
- **Result**: **`120 passed in 97.25s (0:01:37)`** (`0` failed, `0` skipped)

| Suite File | Passed | Focus Verified |
|---|---:|---|
| `tests/test_phase1_core.py` | `11` | Config validation, `VideoInput`, FaceLandmarker wrapper |
| `tests/test_phase2_features.py` | `14` | EAR, MAR, Head Pose, legacy calibration behavior |
| `tests/test_phase3_temporal.py` | `9` | Tracker, Blink, PERCLOS, Yawn, Head Nod, RuleClassifier |
| `tests/test_phase4_1_temporal_integrity.py` | `7` | Window interval boundary clipping |
| `tests/test_phase4_2_personal_calibration.py` | `10` | Calibration states, MAD outliers, parity |
| `tests/test_phase4_3_feature_engineering.py` | `10` | Schema V2.0 coverage, duplicate guards, signed pose features |
| `tests/test_phase4_4_schema_v2_1.py` | `11` | Schema V2.1 provenance & missingness validation |
| `tests/test_phase4_5_v2_1_experiment.py` | `4` | V2.1 5-fold CV isolation & live model discovery safety |
| `tests/test_phase4_8_calibration_integrity.py` | `8` | Phase 4.1.8 anchor isolation, progress semantics, pose IQR diagnostics |
| **`tests/test_phase4_9_calibration_pilot.py` (NEW)** | **`7`** | Anonymous IDs/PII block & duplicate guard; raw-video-off default & opt-in consent + delete; duplicate/non-monotonic/invalid timestamp audit & missing face gaps; early-stop & failure/retry recovery; repeat-session non-inflation & corpus analysis; local HTTP UI/MJPEG API & production threshold isolation; standalone `analyze.py` CLI |
| `tests/test_phase4_ml.py` | `12` | Manifest, participant splits, V1 CV, checkpoints |
| `tests/test_phase5_dashboard.py` | `11` | Production dashboard HTTP/MJPEG, `MonitoringService`, `SessionStore` |
| `tests/test_phase6_validation.py` | `6` | E2E pipeline reliability, atomic saves, launcher preflight |

---

## 2. CLI Pre-Flight & Physical Data Hygiene

- `.\.venv\Scripts\python.exe scripts/calibration_pilot/run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot` -> **`PASSED` (exit 0)**.
- `.\.venv\Scripts\python.exe scripts/calibration_pilot/acquire.py --check-only --participant-id P001 --session-id S001 --recording-id R001 --pilot-dir outputs/calibration_pilot` -> **`PASSED` (exit 0)**.
- Verified `outputs/calibration_pilot/` contains **zero fabricated participant data** (`Get-ChildItem -Recurse -Force outputs/calibration_pilot` empty prior to real participant acquisition).

---

## 3. Protected Production & Historical Asset Preservation (SHA-256)

Every protected source, configuration, calibration JSON, dataset CSV, CV result, and saved model artifact matched its pre-Phase-4.1.9 SHA-256 digest identically:

| Asset | Verified SHA-256 |
|---|---|
| `src/sleepwatch/config.py` | `C6FDE19BBB2628FFBB4741E8E68CABB30815F0F0C8F682800CE6672693EECCBD` |
| `src/sleepwatch/calibration.py` | `9E5CC82E5461772A5DEAEEB30092958536E780389FEDA30C220E80F9FEB40A50` |
| `src/sleepwatch/classification/rule_classifier.py` | `EF80A5E6A4487CFBAE1C49493E07BB377AECC2FFBD85B4FDD41C11B87047675F` |
| `src/sleepwatch/dashboard/monitor_service.py` | `3ACC22BA7F46D1365E5C2F398D4D9229862FEFA00915003C562EAD44639E6C2B` |
| `src/sleepwatch/dashboard/server.py` | `0DE5E19000F1EF15FD8C3E5D0EFCECE7899D4496E654ABDAC4C64D8D71DC304A` |
| `src/sleepwatch/dashboard/session_store.py` | `C18E76C0B1337AD08CE77B9B97A9F3616627140D3B4EB338A3B1ED1ED5F75C3E` |
| `src/sleepwatch/ml/feature_builder.py` | `3720ED97D89B86061A4422F41F234CC80920F32FF4D9A955F6342DEECEFF3230` |
| `data/processed/uta_rldd_features.csv` | `F0E8AACBBC6291CC346D15E86E2F66A6685473B005367A773297330933CE9560` |
| `data/processed/uta_rldd_features.metadata.json` | `720CA4330F42DA026F2DA3B2CAF726A1C9D0FF9E11AF664BB62BDBF2925FFBBB` |
| `data/processed/uta_rldd_features_v2_1.csv` | `6C3B847F8CCB07864D7B4FCB64D331A94A5EB7BB7B645CCBCD0EB53AD7AD1D69` |
| `data/processed/uta_rldd_features_v2_1.metadata.json` | `845A3777D50AE999372E9B359CF9C04A524598878D7080243E2F87E1927D8A57` |
| `outputs/calibration/neutral_baseline.json` | `32941AC7CC75A9BEA4C1D4E6BF25B66A7239E74641E75CDDF1A0CB6E17ACEFBF` |
| `outputs/ml/fold1_cv_evaluation.json` | `0ECB954C26773D2EF10FF4DE14D9D1F8B536DA9785A288ADE5D64F429F0E7741` |
| `outputs/ml/phase4_5_v2_1/evaluation.json` | `77A123DBE33AD3C7EAB7ECEDC75FF8E1E37D519B8AF58B3D412A5EDF94404794` |
| `models/ml/logistic_regression/model.joblib` | `7E3DFC57209FFC41F5F864F0E24AB5915F4C768CBE261854223FE693F6DCE18E` |
| `models/ml/random_forest/model.joblib` | `2C1B42F3241A3A2E6A1FD51E3770CC6AE31DD36C33AEC820CAB74A8679CE7F31` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/model.joblib` | `99516B7F1FA1C153243F0CB0EDD22BAF8511D253D9E5A57508F66642B7309229` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/model.joblib` | `423E3A99F8135805AABA2CB6F713E2AB90727480ACB3C4501414A57504F27094` |
