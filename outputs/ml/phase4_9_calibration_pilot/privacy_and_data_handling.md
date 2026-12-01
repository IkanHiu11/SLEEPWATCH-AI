# SLEEPWATCH AI — Phase 4.1.9: Privacy & Data Handling Specification

## 1. Core Privacy Architecture (Derived-First, Local-Only)

| Control | Implementation Detail | Enforcement Location |
|---|---|---|
| **Raw Video OFF by Default** | `PilotPrivacyConfig.record_raw_video` defaults strictly to `False`. Normal pilot acquisition writes only numeric CSV measurements (`EAR`, `MAR`, pose angles), timestamps, and anonymous metadata. No facial images or video frames are saved. | `scripts/calibration_pilot/models.py` (`PilotPrivacyConfig`), `web/index.html` |
| **Explicit Opt-In + Consent Gate** | Setting `record_raw_video=True` without `consent_confirmed=True` raises `ValueError` and is rejected by HTTP API (`400 Bad Request`). The UI displays the full local-only consent statement and requires active checkbox confirmation before capture can start. | `models.py` (`PilotPrivacyConfig.__post_init__`), `server.py` |
| **Strict Local-Only / Zero Cloud** | `local_only=True` and `cloud_upload=False` are non-overridable invariants (`PilotPrivacyConfig.__post_init__`). No HTTP client calls, telemetry uploads, or remote endpoints exist anywhere in `scripts/calibration_pilot/`. UI binds strictly to `127.0.0.1` loopback. | `models.py`, `run_pilot_ui.py`, `server.py` |
| **Zero PII in Identifiers or Filenames** | `validate_participant_id` accepts only anonymous codes (`P001..P9999`); `validate_session_id` (`S001..S9999`), `validate_recording_id` (`R001..R9999`), and `validate_camera_setup_id` reject emails (`@`), spaces, student keywords, path traversal (`..`), and free-form names. Even opt-in raw video is named neutrally as `raw_capture.avi`. | `models.py` (`_check_no_pii_or_unsafe`, `InvalidIdentifierError`), `capture.py` |
| **One-Click Deletion & Audit Trail** | `PilotStorage.delete_raw_video()` (and HTTP `POST /api/raw_video/delete` / UI **Delete Raw Video** button) permanently removes any local `.avi`/`.mp4` video file while optionally preserving anonymous derived metrics and logging `raw_video_deleted_utc` in `metadata.json`. | `storage.py` (`delete_raw_video`), `server.py`, `web/app.js` |

---

## 2. Retention & Governance Guidelines for Pilot Operators

1. **Do NOT maintain PII lookup tables inside the repository or cloud storage.** Keep any offline recruitment/consent sheet separate from `outputs/calibration_pilot/` under institutional access controls.
2. **Use derived-only mode (`record_raw_video=False`)** unless visual debugging is specifically justified for Stage A camera/landmark troubleshooting.
3. **Immediate Post-Inspection Cleanup**: If any opt-in raw video clip is recorded during Stage A technical debugging, delete it via `Delete Raw Video` as soon as landmark inspection finishes.
4. **Exclusion From Git / Public Artifacts**: Treat `outputs/calibration_pilot/` strictly as local study artifacts (do not publish participant captures or opt-in videos to public repositories).
5. **Non-Medical Boundary**: Present `NON_CLINICAL_PILOT_NOTICE` before every recording; participants must understand the capture checks camera/landmark behavior only and provides no health or fatigue diagnosis.
