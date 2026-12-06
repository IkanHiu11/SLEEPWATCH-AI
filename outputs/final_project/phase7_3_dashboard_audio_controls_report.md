# SLEEPWATCH AI — Phase 7.3 Dashboard Audio Controls Report

**Phase:** Phase 7.3 — Dashboard Audio Controls  
**Scope Status:** Web dashboard UI controls, validation, thread-safe REST APIs, and Node/HTTP automated tests complete; **`audio_enabled = False` and `ml_enabled = False` defaults preserved**; physical speaker verification not claimed in automated pytest runs (`MockAudioBackend` used).

---

## 1. Implementation Summary

Phase 7.3 exposes safe, live dashboard controls for the Phase 7.1/7.2 Smart Audio Alert system without restarting camera streams, exposing filesystem paths, enabling ML, or allowing classification threshold edits:

```mermaid
flowchart LR
    UI["Dashboard UI (index.html + app.js + styles.css)"] -->|"GET /api/audio & 350ms /api/state"| Server["DashboardRequestHandler (server.py)"]
    UI -->|"POST /api/audio/settings, /mute, /unmute"| Server
    Server -->|"Strict Input & Locked-Field Validation"| Svc["MonitoringService (_audio_control_lock)"]
    Svc -->|"No Camera Restart / Rule-Only Decision"| Mgr["AlertStateManager (SILENT / WARNING / CRITICAL / MUTED)"]
    Mgr -->|"Non-Blocking AudioEngine"| Out["WinsoundAudioBackend / MockAudioBackend"]
```

### Files Modified & Created
- `src/sleepwatch/dashboard/monitor_service.py`: Added thread-safe `_audio_control_lock`, atomic pre-validated `update_audio_settings(...)` & `set_audio_muted(...)`, path-sanitized `get_audio_status()` (`device_status_message`, `speech_status_message`, `warning_volume_pct`, `critical_volume_pct`, `[path]` error scrubbing), and `"audio"` status inclusion inside `get_state_snapshot()` & `get_settings_snapshot()`.
- `src/sleepwatch/audio/alert_manager.py`: Added `_last_update_wall_ms` clock anchor inside `update(...)` and `_current_stream_timestamp_ms_locked()` so live HTTP `unmute()` / `set_audio_enabled()` calls respect active session cooldown rules cleanly without distorting or resetting frame timestamps; ensured `set_audio_enabled(False)` stops both tone and speech outputs immediately.
- `src/sleepwatch/dashboard/server.py`: Added `GET /api/audio`, `POST /api/audio/settings`, `POST /api/audio/mute`, and `POST /api/audio/unmute` endpoints with strict key whitelisting, boolean/volume/null rejection (`400 Bad Request`), and thread-safe state responses (`200 OK`).
- `src/sleepwatch/dashboard/web/index.html`: Added **Audio Alert Settings** card (`#audioSettingsCard` under Settings tab) + Overview & Live Monitor audio indicator (`#ovAudioState`, `#liveAudioStateBadge`, `#btnQuickMute`).
- `src/sleepwatch/dashboard/web/styles.css`: Styled `.audio-pill`, `.audio-SILENT`, `.audio-WARNING`, `.audio-CRITICAL`, `.audio-MUTED`, `.range-slider`, `.audio-status-box`, and `.audio-status-warn` cleanly using existing responsive dark-theme CSS variables.
- `src/sleepwatch/dashboard/web/app.js`: Added `renderAudioStatus`, `updateAudioSettings`, `toggleMuteAudio`, slider drag guards (preventing `350 ms` `pollState()` flicker during adjustment), mute/unmute sync, unavailable device/speech banners, and API error feedback.
- `tests/test_phase7_3_dashboard_audio_controls.py`: `5` automated HTTP/concurrency/HTML/CSS/Node-VM JavaScript tests using `_MockAudioBackend`.
- `outputs/final_project/phase7_3_dashboard_audio_controls_report.md`: This verification & architecture report.

---

## 2. Backend REST API Reference

| Method & Route | Allowed Request Body | Response (`200 OK`) | Validation & Safety Behavior |
|---|---|---|---|
| `GET /api/audio` | — | Full sanitized audio settings & status JSON | Path-free; reports `SILENT` / `WARNING` / `CRITICAL` / `MUTED`, device & speech availability. |
| `POST /api/audio/settings` | Non-empty subset of `{"audio_enabled": bool, "muted": bool, "warning_volume": float, "critical_volume": float}` | Updated audio snapshot | Rejects `null`, non-booleans, volumes outside `[0.0, 1.0]`, `NaN`/`inf`, empty `{}` or unknown/threshold keys with **`400 Bad Request`**. Never restarts monitoring/camera. |
| `POST /api/audio/mute` | `{}` or `{"muted": bool}` | Updated audio snapshot | Preserves live `detection_state`; immediately stops active alarms when muted; `400` on invalid payload. |
| `POST /api/audio/unmute` | `{}` | Updated audio snapshot | Restores active `WARNING`/`CRITICAL` only if underlying `RuleClassifier` trigger persists and cooldown rules allow it; `400` on extra keys. |

*Note:* Existing `POST /api/settings` behavior remains preserved (`409 Conflict` when updating camera/ML settings during active monitoring).

---

## 3. Dashboard UI Changes

1. **Audio Alert Settings Card (`#audioSettingsCard`):**
   - **Enable / Disable Audio Alerts (`#setAudioEnabled`)**: defaults unchecked (`audio_enabled = False`).
   - **Mute / Unmute Toggle (`#btnAudioMute`, `aria-pressed`)**: reflects muted state and preserves underlying detection state.
   - **Warning & Critical Volume Sliders (`0–100%`) (`#setWarningVolume`, `#setCriticalVolume`)**: real-time `%` label feedback, synced cleanly with `0.0–1.0` backend validation.
   - **Alert State Indicator & Legend**: displays active state (`SILENT`, `WARNING`, `CRITICAL`, or `MUTED`).
   - **Device & Speech Availability Notices**: `#audioDeviceNotice` highlights warning state whenever no audio endpoint is present or output degrades; `#audioSpeechNotice` explicitly displays offline TTS unavailability (`No offline text-to-speech engine...`).
2. **Overview Strip & Live Monitor Callout (`#ovAudioState`, `#liveAudioStateBadge`, `#btnQuickMute`):**
   - Surfaces real-time `SILENT / WARNING / CRITICAL / MUTED` badge and 1-click live mute button while watching the video feed.

---

## 4. Validation & Automated Test Coverage

- **Phase 7.3 Test Suite (`tests/test_phase7_3_dashboard_audio_controls.py` — `5` tests):**
  - Default `/api/audio`, `/api/state["audio"]`, `/api/settings["audio"]`, `ml_enabled=False`, device unavailable & speech unavailable reporting, and `[path]` sanitization on exception strings.
  - Enable/disable, mute/unmute, valid `0.0–1.0` warning/critical volumes, and `400 Bad Request` rejection of negative/excessive volumes, `bool`/string/`null` coercion, invalid JSON, and locked classifier threshold keys.
  - Live monitoring updates: toggling audio ON/OFF, updating volume (`0.77`), muting (preserving `detection_state`), respecting `critical_cooldown_ms` on unmute, and immediate stop on disable **without** restarting camera/monitoring session (`videos[0].open_count == 1`).
  - Concurrency stress: `24` concurrent requests across `8` threads mixed with active monitoring maintain consistent bounded state without corruption.
  - Served HTML/CSS presence + real **Node.js VM DOM & mocked `fetch` test** executing `src/sleepwatch/dashboard/web/app.js` directly (`renderAudioStatus`, device/speech warnings, enable toggle, `75%` warning & `82%` critical sliders, mute/unmute clicks).
- **Full Project Suite:** Verified across all `156` tests (`tests/test_phase1_core.py` through `tests/test_phase7_3_dashboard_audio_controls.py`).
- **Protected Integrity:** All untouched frozen ML models, datasets, calibration files, Stage A recordings, `RuleClassifier`, `NeutralCalibrator`, and ML code modules verified unchanged (`0` SHA-256 mismatches).

---

## 5. Known Limitations

1. **Automated Tests Do Not Assert Live Audio Output on Physical Speakers:** Unit/HTTP suites use `_MockAudioBackend`; physical acoustic loudness/device playback should be manually verified with `audio_enabled` toggled ON from a browser in Phase 7.4 hardware QA.
2. **Slider Step Precision:** Browser `<input type="range" min="0" max="100" step="1">` sends integer-percentage steps (`0.00–1.00`), while `/api/audio/settings` supports finer `0.0–1.0` floats programmatically.
3. **Offline Voice Announcements Still Uninstalled:** Speech status card honestly surfaces offline TTS unavailability until an approved offline TTS package is added cleanly.

---

## 6. Recommended Next Phase (Phase 7.4 — End-to-End Hardware & Live UI QA)

1. Launch the local dashboard cleanly (`.\.venv\Scripts\python.exe scripts/run_dashboard.py`) in Chrome on Windows with webcam `0` and physical speakers connected.
2. Verify live opt-in audio activation, volume slider attenuation, mute/unmute responsiveness during real blink/eye-closure trials (`RuleClassifier` -> `WARNING`/`CRITICAL`), camera disconnect silencing, and clean browser-exit cleanup.
3. Document final Phase 7 acceptance sign-off in `outputs/final_project/` before closing the Smart Audio Alert milestone.
