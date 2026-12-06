# Phase 4.1.10 — Pre-Pilot Code & Safety Inspection

**Inspection Scope:** Phase 4.1.9 Calibration Pilot Acquisition Infrastructure (`scripts/calibration_pilot/`), local web UI assets (`scripts/calibration_pilot/web/`), Phase 4.1.9 automated test suite (`tests/test_phase4_9_calibration_pilot.py`), and Phase 4.1.9 documentation (`outputs/ml/phase4_9_calibration_pilot/`).  
**Verdict:** **`PASSED` — Zero blocking code defects found. Ready for Stage 0 Physical Desk Validation (`desk_validation_protocol.md`).**

---

## 1. Ten-Point Privacy, Safety, and Correctness Audit

| # | Audit Requirement | Verification Result | Source Evidence Inspected |
| :--- | :--- | :--- | :--- |
| 1 | Local HTTP server binds exclusively to `127.0.0.1` by default | **PASS** | `PilotAcquisitionServer` defaults `host="127.0.0.1"`, `port=8055` (`server.py`, `DEFAULT_PILOT_MIN_UI_PORT=8055` in `models.py`); `run_pilot_ui.py --host` defaults to `"127.0.0.1"`. |
| 2 | Zero external network upload or telemetry | **PASS** | `PilotPrivacyConfig` enforces `local_only=True` and `cloud_upload=False`; `web/index.html` references local `/static/*` and `/api/*` paths only (zero CDNs, analytics, or external URLs). |
| 3 | Raw video recording disabled by default | **PASS** | `PilotPrivacyConfig.record_raw_video=False` by default; UI checkbox in `web/index.html` starts unchecked; `acquire.py` `--record-raw-video` is `store_true`; `capture.py` skips opening `cv2.VideoWriter` unless opted in. |
| 4 | Explicit consent required before raw video capture | **PASS** | `PilotPrivacyConfig.__post_init__` raises `ValueError` unless `consent_confirmed=True` when `record_raw_video=True`; HTTP `POST /api/start` rejects unconsented raw video opt-in with `400`. |
| 5 | Anonymous participant/session/recording IDs and PII blocking | **PASS** | Regex validation enforces `_PARTICIPANT_ID_RE` (`^P[0-9]{3,4}$`), `_SESSION_ID_RE` (`^S[0-9]{3,4}$`), `_RECORDING_ID_RE` (`^R[0-9]{3,4}$`), backed by `_PII_REJECT_PATTERNS` blocklist in `models.py`. |
| 6 | Timestamp anomalies & missing measurements preserved without silent fabrication | **PASS** | `TimestampAuditTracker` in `analyzer.py` explicitly classifies `valid`, `duplicate`, `non_monotonic`, and `invalid`; missing-face or partial-landmark frames serialize as `None` / empty `""` CSV cells rather than `0.0`. |
| 7 | Recording IDs cannot silently overwrite prior captures | **PASS** | `PilotStorage.assert_unique_recording` checks target path `participants/<P>/sessions/<S>/recordings/<R>` before start and persistence, raising `DuplicateIdentifierError`; HTTP server returns `409 Conflict`. |
| 8 | Repeat sessions & camera setups handled without violating sample independence | **PASS** | Storage hierarchy separates `sessions/<S>/recordings/<R>/`; metadata records camera/position/lighting/glasses tags; `analyze_pilot_corpus()` groups sessions under `participant_id` with `repeat_sessions_treated_as_independent=False`. |
| 9 | Graceful termination and hardware cleanup on failure / early stop | **PASS** | `capture.py` uses a `finally:` block to release hardware handles (`raw_writer`, `video`, `landmarker`), flushes atomic temp-file writes in `storage.py`, and records explicit `FAILED` / `STOPPED_EARLY` status with partial observations. |
| 10 | Zero pilot imports or hooks into `src/sleepwatch/` | **PASS** | `Select-String -Path src/sleepwatch/**/*.py, src/sleepwatch/*.py -Pattern "calibration_pilot"` returned `0` matches across production code. |

---

## 2. Non-Blocking Operational Notes (Documented for Operator SOP)

No bugs requiring source modifications were discovered in `scripts/calibration_pilot/`. Three minor operational behaviors are documented for operator awareness during Stage 0 and Stage A:

1. **`run_pilot_ui.py --host` Flag Override Responsibility:** Default binding is safely `127.0.0.1`, but `--host` remains configurable from CLI. Stage 0 and Stage A SOPs mandate using default `--host 127.0.0.1` only.
2. **Immediate `503` Device-Open Failure UI Input Retention (`web/app.js`):** If `POST /api/start` fails immediately when opening the webcam (`503` response; `failed` metadata saved to disk for auditability), `web/app.js` refreshes the recording table without auto-advancing the `recordingId` text box (unlike `pollState()`, which calls `suggestIds(true)` after an active capture stops). Attempting to start again with the same `Rxxx` cleanly triggers `409 Conflict`; clicking **Suggest Next IDs** or incrementing `Rxxx` resolves it cleanly.
3. **Opt-In Raw Video Codec (`MJPG` `.avi`):** When explicitly opted in with consent, `capture.py` writes local `MJPG` `.avi` video via `cv2.VideoWriter`. Operators should delete any troubleshooting `.avi` promptly via `/api/raw_video/delete` after visual inspection.

---

## 3. Automated Pre-Pilot Verification Results

- **Full Regression Suite (`.\.venv\Scripts\python.exe -m pytest -v`):** **`120 passed`** (`120` collected, `0` failed, `0` skipped, completed in `85.86s`), including all `7` Phase 4.1.9 unit/integration tests in `tests/test_phase4_9_calibration_pilot.py`.
- **UI Pre-Flight Check (`run_pilot_ui.py --check-only --pilot-dir outputs/calibration_pilot`):** `Calibration Pilot pre-flight check PASSED.` (Exit `0`).
- **CLI Pre-Flight Check (`acquire.py --check-only --participant-id P001 --session-id S001 --recording-id R001 --pilot-dir outputs/calibration_pilot`):** `[CHECK PASSED] Configuration, anonymity IDs, and privacy defaults verified.` (Exit `0`).
- **Pilot Data Directory State:** `outputs/calibration_pilot/` verified empty (`0` recordings) before Stage 0.

---

## 4. Protected Baseline SHA-256 Checksums

The following SHA-256 digests confirm that core `src/sleepwatch/`, datasets, trained ML artifacts, and Phase 4.1.9 scripts remained untouched during inspection:

| Artifact | SHA-256 |
| :--- | :--- |
| `src/sleepwatch/config.py` | `C6FDE19BBB2628FFBB4741E8E68CABB30815F0F0C8F682800CE6672693EECCBD` |
| `src/sleepwatch/calibration.py` | `9E5CC82E5461772A5DEAEEB30092958536E780389FEDA30C220E80F9FEB40A50` |
| `src/sleepwatch/classification/rule_classifier.py` | `EF80A5E6A4487CFBAE1C49493E07BB377AECC2FFBD85B4FDD41C11B87047675F` |
| `src/sleepwatch/dashboard/monitor_service.py` | `3ACC22BA7F46D1365E5C2F398D4D9229862FEFA00915003C562EAD44639E6C2B` |
| `src/sleepwatch/dashboard/server.py` | `0DE5E19000F1EF15FD8C3E5D0EFCECE7899D4496E654ABDAC4C64D8D71DC304A` |
| `src/sleepwatch/dashboard/session_store.py` | `C18E76C0B1337AD08CE77B9B97A9F3616627140D3B4EB338A3B1ED1ED5F75C3E` |
| `src/sleepwatch/ml/feature_builder.py` | `3720ED97D89B86061A4422F41F234CC80920F32FF4D9A955F6342DEECEFF3230` |
| `scripts/calibration_pilot/models.py` | `AC38541F80BA45C37E764D9581FAB6045BC8A8CA552B813F5AD98F0D0FF79C4B` |
| `scripts/calibration_pilot/storage.py` | `FCEDD662E97DFA869F4F94811E52C34C2C21CF3F1FE48841136DBB66E20C2D8F` |
| `scripts/calibration_pilot/analyzer.py` | `BBE08F3E386BCE2133C2E66167FEF48CCE6CA33B31C6B236BD23F92C1D5C4A77` |
| `scripts/calibration_pilot/capture.py` | `82EFAA1C8FC45C4645061CC90CACA0576FAEED6FA4FC5E9DADC62C51122A29CD` |
| `scripts/calibration_pilot/server.py` | `370DC0789DFAF5AA2EDF1F7AFA3F2CA6A3282350E33B62AE547FC4FAF2E2210F` |
| `scripts/calibration_pilot/run_pilot_ui.py` | `54FD9F722834518E1974D9596D861996709EA7F362D1D284` |
| `scripts/calibration_pilot/acquire.py` | `FE622B53ECD1BA7AF2CC00D13F3E39915A7BC1E28742C97FF56618843367E921` |
| `scripts/calibration_pilot/analyze.py` | `A1863C11BC0F4E581D8827D797D6BF7CFEB0B1233FBCA25C0C72BB751695D1AC` |
| `data/processed/uta_rldd_features.csv` | `F0E8AACBBC6291CC346D15E86E2F66A6685473B005367A773297330933CE9560` |
| `data/processed/uta_rldd_features_v2_1.csv` | `6C3B847F8CCB07864D7B4FCB64D331A94A5EB7BB7B645CCBCD0EB53AD7AD1D69` |
| `outputs/calibration/neutral_baseline.json` | `32941AC7CC75A9BEA4C1D4E6BF25B66A7239E74641E75CDDF1A0CB6E17ACEFBF` |
| `outputs/ml/fold1_cv_evaluation.json` | `0ECB954C26773D2EF10FF4DE14D9D1F8B536DA9785A288ADE5D64F429F0E7741` |
| `outputs/ml/phase4_5_v2_1/evaluation.json` | `77A123DBE33AD3C7EAB7ECEDC75FF8E1E37D519B8AF58B3D412A5EDF94404794` |
| `models/ml/logistic_regression/model.joblib` | `7E3DFC57209FFC41F5F864F0E24AB5915F4C768CBE261854223FE693F6DCE18E` |
| `models/ml/random_forest/model.joblib` | `2C1B42F3241A3A2E6A1FD51E3770CC6AE31DD36C33AEC820CAB74A8679CE7F31` |
| `models/ml/experiments/phase4_5_v2_1/logistic_regression/model.joblib` | `99516B7F1FA1C153243F0CB0EDD22BAF8511D253D9E5A57508F66642B7309229` |
| `models/ml/experiments/phase4_5_v2_1/random_forest/model.joblib` | `423E3A99F8135805AABA2CB6F713E2AB90727480ACB3C4501414A57504F27094` |
