# SLEEPWATCH AI — Phase 7.4: Offline Voice Alerts & Audio Refinement Report

## 1. Executive Summary

Phase 7.4 implements functional offline spoken drowsiness announcements and coordinates spoken voice playback cleanly with the Phase 7.1–7.3 tone alert engine, monitoring service, REST API, and web dashboard.

- **Decision:** **`OFFLINE_TTS_SELECTED`** — Windows native `.NET System.Speech.Synthesis.SpeechSynthesizer` accessed strictly offline via `powershell.exe -NoProfile -NonInteractive -EncodedCommand` (no internet access, no cloud APIs, no API keys, no large model downloads, and zero additional third-party Python dependencies).
- **Default Safety Preserved:** `AudioConfig.audio_enabled = False`, `AudioConfig.speech_enabled = False`, `AudioConfig.muted = False`, and `MonitoringService` advisory ML (`ml_enabled = False`) remain disabled by default.
- **Detection Isolation Preserved:** `RuleClassifier` thresholds/hysteresis, `NeutralCalibrator`, and all frozen Phase 4 ML models and datasets remain unmodified; audio and speech alerts continue to be driven exclusively by authoritative `RuleClassifier` states (`HIGHLY_DROWSY` and `POSSIBLE_SLEEP`).

---

## 2. Offline TTS Engine Selection & Environment Audit

### 2.1 Environment Capability Audit

Checking `.venv` (`Python 3.11.9` on Windows) showed no third-party offline TTS packages installed (`pyttsx3`, `win32com`, `comtypes`, `espeak`, `piper`, and `pwsh` absent). However, Windows ships both:
1. Windows COM SAPI / `.NET System.Speech.Synthesis.SpeechSynthesizer` (accessible via built-in `powershell.exe`).
2. Installed host English desktop voices enumerated on this machine outside restricted sandboxing:
   - `Microsoft David Desktop` (`en-US`)
   - `Microsoft Zira Desktop` (`en-US`)

### 2.2 Selected Architecture (`WindowsSapiSpeechAnnouncer`)

Instead of calling blocking COM/PowerShell playback directly during every alert cycle:
1. **Lazy Host Voice Probing (`probe_windows_sapi_voices`):** Voice enumeration happens on demand via `WindowsSapiSpeechAnnouncer.available_voices()` / `is_available()`, cached via `_get_cached_host_voices()`, avoiding slow constructor startup. If voice enumeration returns empty (e.g., restricted registry access inside a sandboxed environment or missing voices), `is_available()` honestly reports `False` and sets `DEFAULT_SPEECH_UNAVAILABLE_REASON`, leaving tone alerts fully operational.
2. **Offline WAV Synthesis & Full-Amplitude Caching (`synthesize_windows_sapi_wav`):** On the first spoken announcement for a given `(message, voice_name)` pair, `System.Speech.Synthesis.SpeechSynthesizer` renders speech at full internal volume (`$s.Volume = 100`) to a temporary PCM WAV file cleanly using base64-decoded UTF-8 arguments (safe against shell quoting/injection).
3. **Sub-millisecond Runtime PCM Volume Scaling (`scale_pcm16_wav_bytes`):** Full-scale WAV buffers are cached in memory per `(message, voice_name)` and dynamically scaled in Python for `warning_volume` / `critical_volume` on repeat alerts or volume changes without re-invoking PowerShell.
4. **Unified Device Playback (`WinsoundAudioBackend`):** Both alert tones and synthesized speech WAVs flow through the same background worker and `winsound` rotation queue (`AudioEngine`), eliminating simultaneous audio-stream collisions.

---

## 3. Canonical Spoken Messages & Coordination Rules

### 3.1 Canonical Phrases (`src/sleepwatch/audio/speech.py`)

- **`WARNING_SPEECH_TEXT`** (triggered on authoritative `RuleClassifier` state `HIGHLY_DROWSY`):
  `"Warning! You are getting drowsy. Please pay attention."`
- **`CRITICAL_SPEECH_TEXT`** (triggered on authoritative `RuleClassifier` state `POSSIBLE_SLEEP`):
  `"Critical alert! Please stay awake and take a break."`
- `default_announcement_text(alert_level)` returns the canonical string for `"WARNING"` and `"CRITICAL"`, and `None` otherwise.

### 3.2 Tone–Speech Coordination, Priority, and Cancellation

1. **Sequential Tone -> Speech Delivery (`AudioEngine._run_coordinated_speech`):** When speech is eligible for an alert event, `AudioEngine` plays the tone WAV first, waits interruptibly across the tone duration (`tone_speech_gap_cap_ms`-bounded wait via `_interruptible_wait_locked`), and only then plays the speech WAV on the same backend. Tone WAV and speech WAV never play simultaneously.
2. **Non-Interrupted Active Speech:** While `active_phase == "SPEECH"`, queued repeat tone requests of same or lower priority (`allow_interrupt_speech=False`) do not cut off ongoing spoken guidance.
3. **`CRITICAL` Priority Preemption:** Escalating from `WARNING` (`HIGHLY_DROWSY`) to `CRITICAL` (`POSSIBLE_SLEEP`) passes `allow_interrupt_speech=True`, immediately canceling any pending or playing `WARNING` tone/speech and dispatching `CRITICAL` tone -> `CRITICAL` speech without being blocked by the independent `WARNING` speech cooldown.
4. **Independent Speech Cooldowns & Duplicate Suppression (`AlertStateManager`):**
   - `speech_cooldown_ms` defaults to `12_000 ms` (`AudioConfig.speech_cooldown_ms`), validated via `validate_non_negative_ms`.
   - Separate `_last_warning_speech_ms` and `_last_critical_speech_ms` timestamps prevent rapid speech chatter across duplicate or repeat frames while still letting repeat `CRITICAL` beeps sound on `critical_repeat_interval_ms`.
5. **Immediate Cancellation & Fault Isolation:**
   - Returning to `ALERT` / `SLIGHTLY_DROWSY`, entering `UNKNOWN`, camera disconnection, muting, disabling audio (`audio_enabled=False`) or disabling speech (`speech_enabled=False`), or calling `shutdown()` invokes `cancel_pending_speech()` / `engine.stop()`.
   - Missing SAPI voices or synthesized/backend exceptions are caught safely inside the audio worker thread and recorded in `speech_degraded` / `speech_error` without interrupting tone alerts or blocking the camera loop or dashboard.

---

## 4. Configuration, Backend API, and Dashboard UI Changes

### 4.1 Modified & Added Files

- **`src/sleepwatch/config.py`**: Added `speech_cooldown_ms: int = 12_000` and `speech_voice: str | None = None` to `AudioConfig` (`audio_enabled=False`, `speech_enabled=False`, `muted=False` defaults unchanged).
- **`src/sleepwatch/audio/tones.py`**: Extracted shared `scale_pcm16_wav_bytes(wav_bytes, volume)` and added `get_wav_duration_ms(wav_bytes)`.
- **`src/sleepwatch/audio/speech.py`**: Added `WARNING_SPEECH_TEXT`, `CRITICAL_SPEECH_TEXT`, `DEFAULT_SPEECH_UNAVAILABLE_REASON`, `SpeechSynthesisError`, `probe_windows_sapi_voices`, `synthesize_windows_sapi_wav`, `WindowsSapiSpeechAnnouncer`, and `create_default_speech_announcer`.
- **`src/sleepwatch/audio/engine.py`**: Added `tone_speech_gap_cap_ms`, `cancel_pending_speech()`, `_interruptible_wait_locked`, `_run_coordinated_speech`, and `AudioPlaybackStatus` fields (`active_phase`, `speech_play_count`, `speech_degraded`, `speech_error`).
- **`src/sleepwatch/audio/alert_manager.py`**: Integrated `create_default_speech_announcer`, independent warning/critical speech cooldown tracking, `set_speech_settings(...)`, critical preemption (`allow_interrupt_speech=True`), cancellation on recovery/mute/disable/`UNKNOWN`/disconnect, and extended `AlertManagerStatus`.
- **`src/sleepwatch/audio/__init__.py`**: Exported updated speech and WAV utilities.
- **`src/sleepwatch/dashboard/monitor_service.py`**: Extended `get_audio_status()` (`speech_cooldown_ms`, `speech_voice`, `available_voices`, `speech_degraded`, `speech_play_count`, `active_phase`, `speech_status_message`) and `update_audio_settings(...)` (atomic validation of `speech_enabled`, `speech_cooldown_ms`, `speech_voice`, and `update_speech_voice`).
- **`src/sleepwatch/dashboard/server.py`**: Updated `POST /api/audio/settings` validation to support `speech_enabled`, `speech_cooldown_ms`, and `speech_voice` (permitting `null` strictly to reset `speech_voice` back to system default).
- **`src/sleepwatch/dashboard/web/index.html` & `src/sleepwatch/dashboard/web/app.js`**: Added spoken-alert controls (`#setSpeechEnabled`, disabled automatically when `!audio.speech_available`; `#setSpeechCooldownSec`; dynamically populated `#setSpeechVoice` dropdown when `available_voices.length > 0`) and `.audio-status-warn` visual indicator on speech degradation.
- **Tests:** Updated `tests/test_phase7_2_audio_integration.py` and `tests/test_phase7_3_dashboard_audio_controls.py` (deterministic `UnavailableSpeechAnnouncer()` injection for unavailable-status API assertions), and added `tests/test_phase7_4_voice_alerts.py` (7 comprehensive Phase 7.4 tests).

---

## 5. Verification Results (Honest Observed Measurements)

### 5.1 Automated Verification, Integrity, and JavaScript Syntax Check

- `node --check src/sleepwatch/dashboard/web/app.js`: **passed** (exit code `0`).
- `.\.venv\Scripts\python.exe -m pytest -v`: **163 passed, 0 failed, 0 skipped** across Phases 1–7.4 (`tests/test_phase7_4_voice_alerts.py` contributes 7 tests: `test_offline_speech_config_defaults_and_sapi_announcer_availability_and_caching`, `test_coordinated_warning_critical_priority_and_non_interrupted_speech`, `test_critical_priority_preempts_warning_and_tone_does_not_interrupt_active_critical_speech`, `test_recovery_mute_and_disable_cancel_pending_speech`, `test_speech_unavailable_and_exceptions_do_not_break_alert_tones`, `test_monitoring_loop_nonblocking_with_slow_speech_and_thread_cleanup`, `test_dashboard_speech_api_and_js_ui_sync`).
- In `test_coordinated_warning_critical_priority_and_non_interrupted_speech`, assertions explicitly verify WAV synthesis caching vs. device playback counts without altering production speech caching (`len(spoken_msgs) == 2` synthesis calls, `engine.get_status().speech_play_count == 3`, `len(backend.played_wavs()) == 7`; disk persistence verified at `28,726` bytes, SHA-256 `7A3958AC397FB97D486885ABA880C74FC3DAEC0E60D042553B24E5343F3D3BE0`).
- **Integrity, Defaults & Thread Hygiene:** `23/23` protected model, dataset, calibration, and source SHA-256 hashes verified unchanged (`0` mismatches); `0` raw `.avi`/`.mp4` files in `outputs/calibration_pilot`; `AudioConfig` & `MonitoringService` safe defaults verified (`audio_enabled=False`, `speech_enabled=False`, `muted=False`, `speech_cooldown_ms=12000`, `speech_voice=None`, `ml_enabled=False`); and `0` leaked `SleepWatchAudioEngine` background threads.
- Automated unit and integration tests mock `probe_fn`/`synth_fn` and audio backends so suites run fast and deterministically in headless/sandboxed environments; live OS speech verification was tested separately below.

### 5.2 Real Local Windows SAPI Smoke Test (Sandboxed vs. Live Windows OS)

Executed `create_default_speech_announcer()`, `WinsoundAudioBackend`, `AudioEngine`, and `AlertStateManager` without mocks via `.\.venv\Scripts\python.exe` against the local scratch smoke script:

1. **Inside Restricted Sandbox:**
   - `announcer_type=WindowsSapiSpeechAnnouncer`
   - `speech_available=False` (`probe_ms=675.0`), `voices=[]`, `winsound_backend_available=True`
   - Confirmed graceful fallback without crashing when OS registry voice enumeration is sandbox-blocked.
2. **On Real Windows Host OS (outside sandbox):**
   - `speech_available=True` (`probe_ms=355.4`), `voices=['Microsoft David Desktop', 'Microsoft Zira Desktop']`, `winsound_backend_available=True`
   - **Canonical `WARNING_SPEECH_TEXT` synthesis:** cold `2547.7 ms`, warm cached scale `35.285 ms`, `239,676` bytes (`22,050 Hz`, `1` ch, `16-bit PCM`, duration `5,434 ms`).
   - **Canonical `CRITICAL_SPEECH_TEXT` synthesis:** cold `495.1 ms`, warm cached scale `27.401 ms`, `193,374` bytes (`22,050 Hz`, `1` ch, `16-bit PCM`, duration `4,384 ms`).
   - **Coordinated `WinsoundAudioBackend` dispatch & recovery cancellation:** `HIGHLY_DROWSY` triggered `warn_played=True` -> entered `mid_phase=SPEECH` (`mid_speech_count=1`) -> `ALERT` recovery canceled playback cleanly (`rec_silent=SILENT`, `idle_ok=True`, `speech_play_count=1`, `speech_degraded=False`, `active_phase=None`) -> clean shutdown (`worker_alive=False`).
   - *Limitation note:* This programmatic check verified OS SAPI synthesis, WAV validity, async `winsound` dispatch without errors, and clean thread shutdown; physical human-ear speaker listening validation requires interactive desktop playback.

### 5.3 Pipeline Performance Benchmark (`scripts/benchmark_pipeline.py`)

Executed `.\.venv\Scripts\python.exe scripts/benchmark_pipeline.py` after Phase 7.4 code changes:
- **MediaPipe stage (`120` frames):** `effective_max_fps: 223.39`, `avg_mediapipe_detect_ms: 2.301` (`p95: 2.737`), `rss_after_mb: 238.05 MB`.
- **Extended pipeline & dashboard (`9,000` frames):** `avg_feature_extract_ms: 0.2746`, `avg_temporal_process_ms: 0.8646` (`p95: 1.2092`), `avg_snapshot_call_ms: 1.4182`, `avg_http_api_state_ms: 0.2988`, `rss_start_mb: 212.77 MB` -> `rss_end_mb: 216.35 MB`.
- **Paced concurrent dashboard (`90` frames):** `observed_avg_fps: 27.75`, `paced_cpu_pct_single_core: 6.3%`, `avg_concurrent_api_state_ms: 0.8871` (`p95: 1.0796`).

---

## 6. Known Limitations & Recommended Manual Hardware Checks

1. **First-Phrase Cold Synthesis Latency:** Cold first-time invocation of PowerShell `.NET System.Speech` measured ~`2.55 s` (subsequent cold phrases ~`0.50 s`, cached phrases ~`27–35 ms`). Because synthesis runs inside the dedicated audio worker thread and is cached per phrase, monitoring frame acquisition remains non-blocking (`<1 ms` dispatch), though the very first spoken sentence in a session starts slightly later than subsequent cached announcements.
2. **Recommended Phase 7.5 Manual Hardware Verification:** Before live demonstration/defense:
   - Start `.\.venv\Scripts\python.exe -m sleepwatch --dashboard` on desktop Windows with speakers/headphones connected and webcam active.
   - Verify UI toggles (`Enable Audio Alerts`, `Enable Spoken Alerts`, volume sliders, cooldown input, voice selector `Microsoft David Desktop` / `Microsoft Zira Desktop`) and confirm audible warning/critical speech quality, recovery silencing, and no webcam frame-rate drop.
