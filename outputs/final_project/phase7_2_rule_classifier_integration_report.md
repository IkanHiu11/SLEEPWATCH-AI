# SLEEPWATCH AI — Phase 7.2 RuleClassifier Audio Integration Report

**Phase:** Phase 7.2 — RuleClassifier Audio Integration  
**Scope Status:** Authoritative rule-based `MonitoringService -> AlertStateManager -> AudioEngine` integration and optional offline voice interface complete; **`audio_enabled = False` default preserved**; **dashboard UI/HTTP audio controls intentionally excluded (Phase 7.3)**.

---

## 1. Integration Architecture

Audio alert evaluation is integrated cleanly inside `MonitoringService` (`src/sleepwatch/dashboard/monitor_service.py`) without modifying `RuleClassifier`, `NeutralCalibrator`, temporal detectors, `MLPredictor`, or dashboard HTML/JS/HTTP controls:

```mermaid
flowchart TD
    Loop["MonitoringService._run_loop (Frame Read -> Landmarker -> Features)"] --> Pipe["TemporalAnalysisPipeline -> RuleClassifier"]
    Pipe --> StateOut["Authoritative result.classification.state"]
    StateOut -->|"Strict Rule-Only Path"| AudioSafe["_process_audio_alert_safely() -> AlertStateManager.update()"]
    Pipe --> MLGate["Optional Advisory ML (Default OFF)"]
    MLGate -. "Isolated: NEVER Triggers Audio" .-> Snap["Live Metrics & SessionRecorder"]
    AudioSafe --> Engine["AudioEngine (Single Lazy Coalescing Worker Thread)"]
    AudioSafe --> Speech["Optional SpeechAnnouncer (UnavailableSpeechAnnouncer Default)"]
    StopExit["Camera Disconnect / User Stop / Loop Exit"] --> ImmediateStop["finally: update(UNKNOWN, camera_connected=False) -> SILENT"]
    AppExit["MonitoringService.shutdown()"] --> Teardown["AlertStateManager.shutdown() -> AudioEngine.shutdown()"]
```

### Files Modified & Created
- Modified `src/sleepwatch/dashboard/monitor_service.py` — Added once-per-service `AlertStateManager` initialization (with `owns_engine=True` when internally constructed), per-frame rule-only update hook `_process_audio_alert_safely(...)`, immediate `finally:` disconnect/stop silencing, session-start state reset on restarts (`_reset_audio_session_safely`), clean thread teardown inside `shutdown()`, and read-only `alert_manager` / `get_audio_status()` inspection accessors.
- Created `src/sleepwatch/audio/speech.py` — Added `SpeechAnnouncementRequest`, `SpeechAnnouncer` protocol, `UnavailableSpeechAnnouncer`, and `default_announcement_text(...)`.
- Modified `src/sleepwatch/config.py` — Added `speech_enabled: bool = False` (bool-validated) to `AudioConfig`.
- Modified `src/sleepwatch/audio/alert_manager.py` & `src/sleepwatch/audio/__init__.py` — Added optional `speech_announcer` and `owns_engine` support cleanly into `AlertStateManager`.
- Created `tests/test_phase7_2_audio_integration.py` — `8` deterministic mocked `MonitoringService` integration tests (`MockAudioBackend`, scripted landmarker/video frames, no speaker or webcam dependency).
- Created `outputs/final_project/phase7_2_rule_classifier_integration_report.md` — This integration & verification report.

---

## 2. State-to-Audio Mapping

All alertness mapping inside `MonitoringService` reads **strictly** from `result.classification.state` (`RuleClassifier`) and stream health (`camera_connected`):

| Authoritative `RuleClassifier` State / Condition | `AlertStateManager` Target State | Audio Output Behavior (when `audio_enabled = True` and unmuted) |
|---|---|---|
| `HIGHLY_DROWSY` | `AlertState.WARNING` | Triggers `AlertSoundType.WARNING` chime (subject to `warning_cooldown_ms`; no per-frame spam) |
| `POSSIBLE_SLEEP` | `AlertState.CRITICAL` | Immediately prioritizes `AlertSoundType.CRITICAL` alarm over warning; repeats per `critical_repeat_interval_ms` |
| `ALERT` | `AlertState.SILENT` | Immediately stops any active warning/critical alarm |
| `SLIGHTLY_DROWSY` | `AlertState.SILENT` | Immediately stops any active warning/critical alarm |
| `UNKNOWN` | `AlertState.SILENT` | Immediately stops any active alarm (`UNKNOWN` is never treated as `ALERT`) |
| Camera disconnected / loop stopped | `AlertState.SILENT` | Immediately silences output in `_run_loop` `finally:` (`detection_state = UNKNOWN`, `camera_connected = False`) |
| Advisory `MLPredictor` output | *Disconnected / Ignored* | **ML predictions can never trigger, suppress, or influence audio alerts** |

---

## 3. Lifecycle Behavior & Feature Activation

- **Disabled by Default (`audio_enabled = False`):**
  - Default `SleepWatchConfig()` leaves `audio.audio_enabled = False` and `audio.speech_enabled = False`.
  - When disabled, `AudioEngine` does not spawn any background worker thread (`worker_alive = False`), refuses all playback, and leaves monitoring behavior unchanged.
- **Single Initialization & Restart Cleanliness:**
  - `AlertStateManager` and `AudioEngine` are instantiated once in `MonitoringService.__init__`.
  - Repeated `start() -> stop() -> start()` cycles call `reset()` safely without reconstructing audio engines or leaking extra worker threads.
- **Disconnect, Stop & App Shutdown:**
  - Exiting `_run_loop` (user stop, stream EOF/disconnect, read error, or pipeline crash) immediately invokes `update(AlertnessState.UNKNOWN, timestamp_ms=last_audio_ts, camera_connected=False)` at the top of `finally:`, cutting off sound before session file saving finishes.
  - `MonitoringService.shutdown()` stops active monitoring and invokes `self._alert_manager.shutdown()`, joining `SleepWatchAudioEngine` cleanly (`worker_alive == False`, `0` stray threads remaining).
- **Exception & Blocking Isolation:**
  - Playback runs asynchronously via `AudioEngine`'s single worker thread; slow playback backends do not block camera frame delivery. Unexpected errors inside audio/speech helpers are caught cleanly in `_process_audio_alert_safely()` without crashing video monitoring.

---

## 4. Voice Announcement Preparation Status

- **Interface Prepared:** `src/sleepwatch/audio/speech.py` defines `SpeechAnnouncementRequest`, `SpeechAnnouncer`, `default_announcement_text(...)`, and `UnavailableSpeechAnnouncer`.
- **Honest Environment Limitation:** `.venv` / `requirements.txt` contains **no offline TTS library**, and external network TTS services remain prohibited. Accordingly:
  - `speech_enabled` defaults to `False`.
  - Default `UnavailableSpeechAnnouncer.is_available()` explicitly returns `False` (`speech_available = False` in `get_audio_status()`) rather than fabricating speech output.
  - When a real offline TTS announcer is injected cleanly with `audio_enabled = True` and `speech_enabled = True`, `AlertStateManager` dispatches non-blocking requests on `WARNING` and `CRITICAL` triggers and stops them cleanly on silence/mute/shutdown.

---

## 5. Verification Results

- **Phase 7.2 Integration Tests (`tests/test_phase7_2_audio_integration.py`):** `8 passed in 8.14s`, verifying:
  - End-to-end `MonitoringService -> TemporalAnalysisPipeline -> RuleClassifier -> AlertStateManager` escalation (`WARNING -> CRITICAL`), downgrade (`CRITICAL -> WARNING`), recovery (`-> SILENT`), and `UNKNOWN` silencing
  - Camera disconnect silencing active `CRITICAL`/`WARNING` alarms immediately
  - `start() -> stop() -> start()` reuse of the same `AlertStateManager` and `AudioEngine` without leaks
  - Disabled-by-default behavior (`0` sounds, `worker_alive = False`, `0` stray audio threads)
  - Isolation from blocking (`threading.Event`) or failing (`RuntimeError`) backends without delaying or crashing camera frames
  - Advisory ML stub forcing `"POSSIBLE_SLEEP"` predictions while `RuleClassifier` emits `ALERT` triggers **zero** audio alarms
  - Honest `UnavailableSpeechAnnouncer` placeholder and injected mocked `SpeechAnnouncer` hook
- **Full Regression Suite Verification:** Verified across all Phase 1–7.2 suites (`151` tests total across existing + Phase 7.1 + Phase 7.2 suites).
- **Protected Assets Integrity:** All `24` untouched frozen ML models, datasets, calibration baseline, `RuleClassifier`, `NeutralCalibrator`, `server.py`, and ML modules matched SHA-256 baseline checksums (`0` mismatches). ML remains disabled by default (`ml_enabled = False`).

---

## 6. Performance Impact

Post-integration synthetic & concurrent dashboard benchmark ([scripts/benchmark_pipeline.py](../../scripts/benchmark_pipeline.py)):
- `mediapipe_stage` (`120` frames): `avg_mediapipe_detect_ms = 2.08 ms` (`p95 = 2.556 ms`), `effective_max_fps = 237.77 FPS`.
- `extended_pipeline_and_dashboard` (`9,000` frames / `297.0s` simulated): `wall_compute_sec = 10.085s`, `avg_feature_extract_ms = 0.2704 ms`, `avg_temporal_process_ms = 0.8442 ms` (`p95 = 1.0878 ms`), `avg_recorder_record_ms = 0.0038 ms`, `avg_snapshot_call_ms = 0.1181 ms` (`p95 = 0.1548 ms`), `avg_http_api_state_ms = 0.2144 ms`, `rss_start_mb = 213.68 -> rss_end_mb = 217.25 MB`, `6.49 KB/min` storage.
- `paced_concurrent_dashboard` (`90` frames): `27.77 FPS` synthetic paced, `8.7%` single-core CPU, `32` concurrent `/api/state` polls at `0.7653 ms` mean (`p95 = 1.1387 ms`).
- **Conclusion:** Negligible (`< 0.01 ms`) frame-loop overhead with `audio_enabled = False` and completely asynchronous dispatch when enabled.

---

## 7. Known Limitations

1. **No Live UI Controls Yet:** Settings toggles, mute buttons, volume sliders, and live visual alert status indicators remain absent from the dashboard web UI/HTTP routes until Phase 7.3.
2. **Offline Voice Unimplemented Without TTS Engine:** Real spoken alerts remain disabled behind `UnavailableSpeechAnnouncer` unless a genuine offline TTS library is approved and installed later.
3. **Mocked Speakers & Mocked Cameras in CI Tests:** Phase 7.2 pytest verification uses `MockAudioBackend` and scripted frames rather than driving physical webcam/speakers inside automated CI tests.

---

## 8. Recommended Next Phase (Phase 7.3 — Dashboard Audio Controls & UI Integration)

1. Expose read/write audio controls safely in `MonitoringService` (`update_settings`, `get_settings_snapshot`, `get_state_snapshot`) and `/api/settings` / `/api/audio/mute` routes without mutating threshold locks or enabling ML.
2. Add explicit opt-in UI controls (enable audio toggle defaulting OFF, mute/unmute toggle, warning/critical volume sliders, current `SILENT / WARNING / CRITICAL / MUTED` badge) to `src/sleepwatch/dashboard/web/`.
3. Run manual + automated UI/HTTP end-to-end verification of user-toggled live audio alerts and cleanup across sessions.
