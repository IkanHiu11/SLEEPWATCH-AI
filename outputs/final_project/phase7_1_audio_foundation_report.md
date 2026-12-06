# SLEEPWATCH AI — Phase 7.1 Smart Audio Alert Foundation Report

**Phase:** Phase 7.1 — Smart Audio Alert Foundation (Decoupled Audio Infrastructure & Alert State Management)  
**Scope Status:** Standalone audio subsystem & configuration complete; **NOT yet integrated** into live `RuleClassifier`, `MonitoringService`, or dashboard UI (reserved cleanly for Phase 7.2).

---

## 1. Architecture Overview

Phase 7.1 introduces a modular, thread-safe local audio package (`src/sleepwatch/audio/`) matching existing `src/sleepwatch/` conventions (`features/`, `temporal/`, `classification/`, `dashboard/`):

```mermaid
flowchart TD
    Cfg["AudioConfig in config.py (audio_enabled=False Default)"] --> Mgr["AlertStateManager (SILENT / WARNING / CRITICAL / MUTED)"]
    Rule["Rule-Based AlertnessState (Phase 7.2 Future Input)"] -. "Decoupled in Phase 7.1" .-> Mgr
    Mgr --> Eng["AudioEngine (Single Coalescing Worker Thread)"]
    Eng --> Tones["tones.py (PCM16 Mono WAV Synthesis & Volume Scaling)"]
    Eng --> Back["AudioBackend Protocol (WinsoundAudioBackend / MockAudioBackend)"]
```

### Key Architectural Guarantees
1. **Strict Phase Boundaries:** Neither `RuleClassifier`, `NeutralCalibrator`, `MonitoringService`, `SleepWatchDashboardServer`, nor the HTML/JS web UI was altered. ML predictions (`MLPredictor`) have zero input path into `AlertStateManager`.
2. **Non-Blocking Single-Worker Dispatch (`AudioEngine`):** `play()` and `stop()` update a coalescing latest-request slot under a lightweight lock and return immediately without blocking monitoring loops. At most one worker thread (`SleepWatchAudioEngine`) ever spawns—and zero threads spawn while `audio_enabled = False`.
3. **Priority, Cooldowns, Mute & Fail-Closed Safety (`AlertStateManager`):**
   - `HIGHLY_DROWSY -> AlertState.WARNING`, `POSSIBLE_SLEEP -> AlertState.CRITICAL`; `ALERT`, `SLIGHTLY_DROWSY`, `UNKNOWN`, and `camera_connected=False` all resolve cleanly to `AlertState.SILENT` and stop any active playback (`UNKNOWN` is never treated as `ALERT`).
   - Escalation (`WARNING -> CRITICAL`) takes immediate priority over warning sounds; downgrading (`CRITICAL -> WARNING`) immediately silences the critical alarm and respects `warning_cooldown_ms`.
   - `mute()` silences audio output and reports `AlertState.MUTED` while preserving live `detection_state` and `target_level` updates; `unmute()` resumes or lands cleanly in `SILENT` if the condition cleared.
   - `warning_cooldown_ms`, `critical_cooldown_ms`, and `critical_repeat_interval_ms` eliminate frame-by-frame duplicate playback.

---

## 2. Files Added & Modified

### Created Files
- `src/sleepwatch/audio/__init__.py` — Public audio module exports.
- `src/sleepwatch/audio/tones.py` — Pure-stdlib 16-bit PCM mono WAV synthesizer (`WARNING_TONE_PATTERN`, `CRITICAL_TONE_PATTERN`), attack/release envelopes, and custom WAV volume scaling (`load_scaled_wav_file`).
- `src/sleepwatch/audio/engine.py` — `AudioEngine`, `AlertSoundType`, `AudioBackend` protocol, `WinsoundAudioBackend`, `AudioPlaybackStatus`, and graceful device/exception handling.
- `src/sleepwatch/audio/alert_manager.py` — `AlertStateManager`, `AlertState` (`SILENT`, `WARNING`, `CRITICAL`, `MUTED`), `AlertDecision`, `AlertManagerStatus`, and `map_detection_to_target_alert`.
- `tests/test_phase7_audio_foundation.py` — `13` deterministic automated tests using an in-memory `MockAudioBackend` and monkeypatched `WinsoundAudioBackend` (zero physical speaker dependency).
- `outputs/final_project/phase7_1_audio_foundation_report.md` — This architecture & verification report.

### Modified Files
- `src/sleepwatch/config.py` — Added `AudioConfig`, `VALID_AUDIO_FAILURE_MODES`, shared `validate_audio_volume` / `validate_non_negative_ms` validators, and `SleepWatchConfig.audio` (with `audio_enabled = False` default). Zero existing thresholds (`TemporalConfig`, `CalibrationQualityConfig`, `MLConfig`, `DashboardConfig`) were changed.

---

## 3. Dependency Decisions

**Decision: Zero new third-party dependencies added (`requirements.txt` and `pyproject.toml` unchanged).**

- **Chosen Implementation:** Pure Python 3.11 standard library (`winsound`, `wave`, `struct`, `math`, `io`, `tempfile`, `ctypes` `winmm.waveOutGetNumDevs`).
- **Reasoning:**
  1. During pre-implementation testing on Python `3.11.9` Windows, `winsound.PlaySound(..., SND_MEMORY | SND_ASYNC)` raised `RuntimeError: Cannot play asynchronously from memory`.
  2. Rotating short synthesized PCM16 WAV files in a managed `tempfile.TemporaryDirectory` using `winsound.PlaySound(path, SND_FILENAME | SND_ASYNC | SND_NODEFAULT)` preceded by `winsound.PlaySound(None, SND_PURGE)` provides non-blocking playback, instantaneous interruption/replacement, true sample-level per-severity volume scaling, zero cloud/network activity, and complete cleanup on `shutdown()`—without heavy native wheels such as `pygame`, `simpleaudio`, or `pyaudio`.
  3. An explicit `AudioBackend` protocol cleanly decouples OS playback from engine logic so future Linux/macOS backends or test doubles drop in without rewriting `AudioEngine`.

---

## 4. Verification Summary

- **Mocked Phase 7.1 Audio Test Suite (`tests/test_phase7_audio_foundation.py`):** `13 passed in 4.98s` covering:
  - Default `AudioConfig` (`audio_enabled=False`) & invalid volume/interval/boolean/failure-mode rejection
  - Synthesized PCM16 WAV amplitude scaling & custom WAV error handling
  - Non-blocking `AudioEngine` dispatch, single-worker thread uniqueness, duplicate/lower-priority suppression, stop & replace
  - Missing audio device & playback exception recovery (`"degrade"` vs `"raise"`)
  - Clean shutdown with zero lingering `SleepWatchAudioEngine` threads
  - Escalation (`WARNING -> CRITICAL`), downgrade (`CRITICAL -> WARNING`), recovery (`-> SILENT`), cooldown intervals, `critical_repeat_interval_ms`, mute/unmute detection preservation, and `UNKNOWN` / `camera_connected=False` fail-safe handling
  - Unchanged `MonitoringService` defaults (`ml_enabled=False`, `inference_mode="RULE_BASED"`)
- **Full Regression Suite Verification:** Verified across all `143` automated tests (`tests/test_phase1_core.py` through `tests/test_phase7_audio_foundation.py`).
- **Protected Assets Integrity:** Verified `25` untouched frozen ML models, datasets, calibration baseline, and unmodified core source modules (`0` SHA-256 mismatches).

---

## 5. Known Limitations

1. **Windows Primary OS Backend:** `WinsoundAudioBackend` targets Windows `winmm`/`winsound`; non-Windows hosts report `device_available = False` unless another `AudioBackend` (e.g., `aplay`/`afplay`) is supplied cleanly.
2. **Unconnected in Phase 7.1:** Audio alerts remain disabled (`audio_enabled = False`) and decoupled from `MonitoringService` and dashboard controls per Phase 7.1 scope.
3. **Automated Tests Mock Speakers:** Hardware playback end-to-end is smoke-checked separately from unit/CI pytest runs, which rely exclusively on mocked backends for determinism.

---

## 6. Recommendations for Phase 7.2 (Dashboard & Live RuleClassifier Integration)

1. **Hook Strictly to `RuleClassifier`:** In `MonitoringService._run_loop`, feed ONLY `result.classification.state` and `self._camera_connected` into `AlertStateManager.update(..., timestamp_ms=result.classification.timestamp_ms)`—never `ml_pred`.
2. **Enforce Teardown Order:** Inside `MonitoringService.stop()` / `finally:` and `shutdown()`, call `alert_manager.reset()` on stream stop and `alert_manager.shutdown()` on service exit to join `SleepWatchAudioEngine` cleanly.
3. **Add Opt-In Controls Safely:** Expose `audio_enabled`, `muted`, `warning_volume`, `critical_volume`, and `alert_state` through `MonitoringService` settings/state snapshots and `/api/settings`, keeping `audio_enabled = False` safe until explicitly toggled by the user.
4. **Add Loop-Latency Guard Check:** Re-run `scripts/benchmark_pipeline.py` after wiring Phase 7.2 to verify `< 0.1 ms` per-frame audio dispatch overhead on the monitoring loop.
