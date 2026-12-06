"""Deterministic mocked tests for Phase 7.1 Smart Audio Alert Foundation."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import threading
import wave

import pytest

from sleepwatch.audio import (
    AlertSoundType,
    AlertState,
    AlertStateManager,
    AudioAssetError,
    AudioDeviceError,
    AudioEngine,
    WinsoundAudioBackend,
    encode_pcm16_wav,
    load_scaled_wav_file,
    synthesize_pattern_wav,
    WARNING_TONE_PATTERN,
)
import sleepwatch.audio.engine as audio_engine_mod
from sleepwatch.classification import AlertnessState
from sleepwatch.config import AudioConfig, SleepWatchConfig
from sleepwatch.dashboard import MonitoringService, SessionStore


class MockAudioBackend:
    """In-memory audio backend for fast, speaker-free deterministic unit tests."""

    def __init__(
        self,
        *,
        device_available: bool = True,
        raise_on_play: Exception | None = None,
        play_blocker: threading.Event | None = None,
    ) -> None:
        self.device_available = device_available
        self.raise_on_play = raise_on_play
        self.play_blocker = play_blocker
        self.play_started = threading.Event()
        self.lock = threading.Lock()
        self.events: list[tuple[str, AlertSoundType | None, float | None, int | None]] = []
        self.closed = False

    def is_device_available(self) -> bool:
        return self.device_available

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        with self.lock:
            self.events.append(("play", sound_type, volume, len(wav_bytes)))
            self.play_started.set()
        if self.play_blocker is not None:
            self.play_blocker.wait(timeout=2.0)
        if self.raise_on_play is not None:
            raise self.raise_on_play

    def stop(self) -> None:
        with self.lock:
            self.events.append(("stop", None, None, None))
        if self.play_blocker is not None:
            self.play_blocker.set()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.events.append(("close", None, None, None))

    def play_calls(self) -> list[tuple[AlertSoundType, float, int]]:
        with self.lock:
            return [
                (stype, float(vol), int(nbytes))
                for kind, stype, vol, nbytes in self.events
                if kind == "play" and stype is not None
            ]

    def stop_count(self) -> int:
        with self.lock:
            return sum(1 for kind, *_ in self.events if kind == "stop")


def test_audio_config_defaults_and_disabled_by_default() -> None:
    cfg = SleepWatchConfig()
    assert isinstance(cfg.audio, AudioConfig)
    assert cfg.audio.audio_enabled is False
    assert cfg.audio.muted is False
    assert cfg.audio.warning_volume == pytest.approx(0.6)
    assert cfg.audio.critical_volume == pytest.approx(0.9)
    assert cfg.audio.warning_cooldown_ms == 8_000
    assert cfg.audio.critical_cooldown_ms == 2_000
    assert cfg.audio.critical_repeat_interval_ms == 3_000
    assert cfg.audio.device_failure_mode == "degrade"


def test_audio_config_and_volume_validation_rejects_invalid_inputs() -> None:
    for bad_vol in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            AudioConfig(warning_volume=bad_vol)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AudioConfig(critical_volume=bad_vol)  # type: ignore[arg-type]

    for bad_interval in (-1, -500, True, 12.5):
        with pytest.raises(ValueError):
            AudioConfig(warning_cooldown_ms=bad_interval)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AudioConfig(critical_cooldown_ms=bad_interval)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AudioConfig(critical_repeat_interval_ms=bad_interval)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        AudioConfig(device_failure_mode="panic")
    with pytest.raises(ValueError):
        AudioConfig(audio_enabled="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AudioConfig(muted=1)  # type: ignore[arg-type]

    backend = MockAudioBackend()
    mgr = AlertStateManager(config=AudioConfig(audio_enabled=True), engine=AudioEngine(AudioConfig(audio_enabled=True), backend=backend))
    try:
        assert mgr.set_volumes(warning_volume=0.35, critical_volume=0.85) == pytest.approx((0.35, 0.85))
        with pytest.raises(ValueError):
            mgr.set_volumes(warning_volume=1.5)
        with pytest.raises(ValueError):
            mgr.set_volumes(critical_volume=-0.1)
    finally:
        mgr.engine.shutdown()


def test_synthesized_wav_tones_and_custom_wav_scaling(tmp_path: Path) -> None:
    wav_quiet = synthesize_pattern_wav(WARNING_TONE_PATTERN, volume=0.0)
    wav_half = synthesize_pattern_wav(WARNING_TONE_PATTERN, volume=0.5)
    wav_full = synthesize_pattern_wav(WARNING_TONE_PATTERN, volume=1.0)

    def _peak_pcm(data: bytes) -> int:
        with wave.open(io.BytesIO(data), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            frames = w.readframes(w.getnframes())
        samples = struct.unpack(f"<{len(frames) // 2}h", frames)
        return max(abs(s) for s in samples)

    assert _peak_pcm(wav_quiet) == 0
    assert _peak_pcm(wav_half) == pytest.approx(_peak_pcm(wav_full) / 2.0, abs=2.0)

    custom_path = tmp_path / "custom.wav"
    custom_path.write_bytes(encode_pcm16_wav([10_000, -10_000, 5_000]))
    scaled = load_scaled_wav_file(custom_path, volume=0.4)
    assert _peak_pcm(scaled) == 4_000

    with pytest.raises(AudioAssetError):
        load_scaled_wav_file(tmp_path / "missing.wav", volume=0.5)


def test_audio_engine_disabled_by_default_and_initialization() -> None:
    backend = MockAudioBackend()
    engine = AudioEngine(config=AudioConfig(), backend=backend)
    try:
        status = engine.get_status()
        assert status.audio_enabled is False
        assert status.worker_alive is False
        assert engine.play(AlertSoundType.WARNING) is False
        assert engine.play(AlertSoundType.CRITICAL) is False
        assert backend.play_calls() == []
    finally:
        engine.shutdown()


def test_audio_engine_nonblocking_playback_stop_replace_and_no_overlap() -> None:
    blocker = threading.Event()
    backend = MockAudioBackend(play_blocker=blocker)
    cfg = AudioConfig(audio_enabled=True, warning_volume=0.5, critical_volume=0.95)
    engine = AudioEngine(config=cfg, backend=backend)
    try:
        # Caller returns immediately without waiting on blocker inside backend.play_wav
        assert engine.play(AlertSoundType.WARNING) is True
        assert backend.play_started.wait(timeout=1.0)

        # Duplicate non-replacing request of same severity or lower-priority warning is ignored
        assert engine.play(AlertSoundType.WARNING, replace_active=False) is False

        # Only one audio worker thread exists
        audio_threads = [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine"]
        assert len(audio_threads) == 1

        # Unblock first playback cleanly, then test stop and critical priority replacement
        blocker.set()
        assert engine.wait_idle(timeout_sec=1.0)
        assert backend.play_calls()[-1][0] == AlertSoundType.WARNING

        assert engine.play(AlertSoundType.CRITICAL, replace_active=True) is True
        assert engine.wait_idle(timeout_sec=1.0)
        assert engine.play(AlertSoundType.WARNING, replace_active=False) is False
        assert backend.play_calls()[-1][0] == AlertSoundType.CRITICAL

        engine.stop()
        assert engine.get_status().active_sound is None
        assert backend.stop_count() >= 1
    finally:
        engine.shutdown()


def test_audio_engine_missing_device_and_playback_exceptions() -> None:
    # 1. Missing device degrades cleanly under default "degrade" mode
    missing_backend = MockAudioBackend(device_available=False)
    engine = AudioEngine(config=AudioConfig(audio_enabled=True), backend=missing_backend)
    try:
        assert engine.check_device() is False
        assert engine.play(AlertSoundType.CRITICAL) is True
        assert engine.wait_idle(timeout_sec=1.0)
        status = engine.get_status()
        assert status.degraded is True
        assert status.failure_count >= 1
        assert status.last_error is not None
        assert missing_backend.play_calls() == []

        # Device recovers cleanly
        missing_backend.device_available = True
        assert engine.check_device() is True
        assert engine.play(AlertSoundType.WARNING) is True
        assert engine.wait_idle(timeout_sec=1.0)
        assert engine.get_status().degraded is False
        assert len(missing_backend.play_calls()) == 1
    finally:
        engine.shutdown()

    # 2. Playback RuntimeError caught safely in worker without crashing caller
    failing_backend = MockAudioBackend(device_available=True, raise_on_play=RuntimeError("Audio endpoint lost"))
    engine_err = AudioEngine(config=AudioConfig(audio_enabled=True), backend=failing_backend)
    try:
        assert engine_err.play(AlertSoundType.WARNING) is True
        assert engine_err.wait_idle(timeout_sec=1.0)
        st = engine_err.get_status()
        assert st.degraded is True
        assert st.failure_count == 1
        assert "Audio endpoint lost" in (st.last_error or "")
    finally:
        engine_err.shutdown()

    # 3. Strict device_failure_mode="raise" surfaces AudioDeviceError on check_device()
    strict_engine = AudioEngine(
        config=AudioConfig(audio_enabled=True, device_failure_mode="raise"),
        backend=MockAudioBackend(device_available=False),
    )
    try:
        with pytest.raises(AudioDeviceError):
            strict_engine.check_device()
    finally:
        strict_engine.shutdown()


def test_audio_engine_clean_shutdown_leaves_no_stray_audio_threads() -> None:
    backend = MockAudioBackend()
    engine = AudioEngine(config=AudioConfig(audio_enabled=True), backend=backend)
    assert engine.play(AlertSoundType.WARNING) is True
    assert engine.wait_idle(timeout_sec=1.0)
    assert engine.get_status().worker_alive is True

    engine.shutdown(timeout_sec=2.0)
    status = engine.get_status()
    assert status.worker_alive is False
    assert backend.closed is True
    assert engine.play(AlertSoundType.CRITICAL) is False
    stray = [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()]
    assert stray == []


def test_alert_manager_priority_escalation_downgrade_and_recovery_to_silent() -> None:
    backend = MockAudioBackend()
    cfg = AudioConfig(
        audio_enabled=True,
        warning_volume=0.45,
        critical_volume=0.95,
        warning_cooldown_ms=5_000,
        critical_cooldown_ms=1_000,
        critical_repeat_interval_ms=0,
    )
    engine = AudioEngine(config=cfg, backend=backend)
    mgr = AlertStateManager(config=cfg, engine=engine)
    try:
        # Normal & slightly drowsy remain SILENT
        d_alert = mgr.update(AlertnessState.ALERT, timestamp_ms=1_000)
        assert d_alert.alert_state == AlertState.SILENT and d_alert.played is False
        d_slight = mgr.update(AlertnessState.SLIGHTLY_DROWSY, timestamp_ms=2_000)
        assert d_slight.alert_state == AlertState.SILENT and d_slight.played is False

        # HIGHLY_DROWSY triggers WARNING once and avoids frame-by-frame duplicates
        d_warn1 = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=3_000)
        assert d_warn1.alert_state == AlertState.WARNING and d_warn1.played is True
        assert engine.wait_idle(timeout_sec=1.0)
        d_warn2 = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=3_100)
        assert d_warn2.alert_state == AlertState.WARNING
        assert d_warn2.played is False and d_warn2.suppression_reason == "duplicate_same_state"

        # Warning -> Critical priority escalation triggers immediately even within warning cooldown
        d_crit = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=3_200)
        assert d_crit.alert_state == AlertState.CRITICAL
        assert d_crit.sound_action == "play_critical" and d_crit.played is True
        assert engine.wait_idle(timeout_sec=1.0)

        # Critical -> Warning downgrade within warning cooldown stops critical cleanly without re-spam
        d_down_cool = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=4_000)
        assert d_down_cool.alert_state == AlertState.WARNING
        assert d_down_cool.sound_action == "stop" and d_down_cool.suppression_reason == "warning_cooldown"

        # Critical -> Warning downgrade after warning cooldown plays softer WARNING tone cleanly
        d_crit2 = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=9_000)
        assert d_crit2.alert_state == AlertState.CRITICAL and d_crit2.played is True
        assert engine.wait_idle(timeout_sec=1.0)
        d_down_ready = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=10_000)
        assert d_down_ready.alert_state == AlertState.WARNING
        assert d_down_ready.sound_action == "play_warning" and d_down_ready.played is True
        assert engine.wait_idle(timeout_sec=1.0)

        # Recovery to ALERT clears to SILENT and stops active audio
        d_rec = mgr.update(AlertnessState.ALERT, timestamp_ms=11_000)
        assert d_rec.alert_state == AlertState.SILENT and d_rec.sound_action == "stop"

        plays = backend.play_calls()
        assert [(s, pytest.approx(v)) for s, v, _ in plays] == [
            (AlertSoundType.WARNING, 0.45),
            (AlertSoundType.CRITICAL, 0.95),
            (AlertSoundType.CRITICAL, 0.95),
            (AlertSoundType.WARNING, 0.45),
        ]
    finally:
        mgr.shutdown()
        engine.shutdown()


def test_alert_manager_cooldowns_and_critical_repeat_interval() -> None:
    backend = MockAudioBackend()
    cfg = AudioConfig(
        audio_enabled=True,
        warning_cooldown_ms=4_000,
        critical_cooldown_ms=2_000,
        critical_repeat_interval_ms=3_000,
    )
    engine = AudioEngine(config=cfg, backend=backend)
    mgr = AlertStateManager(config=cfg, engine=engine)
    try:
        # Rapid exit & re-entry into HIGHLY_DROWSY respects warning_cooldown_ms
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=1_000).played is True
        assert mgr.update(AlertnessState.ALERT, timestamp_ms=1_500).sound_action == "stop"
        d_cool = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=2_500)
        assert d_cool.alert_state == AlertState.WARNING and d_cool.played is False
        assert d_cool.suppression_reason == "warning_cooldown"
        assert mgr.update(AlertnessState.ALERT, timestamp_ms=4_500).alert_state == AlertState.SILENT
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=5_500).played is True

        # Sustained POSSIBLE_SLEEP repeats ONLY at critical_repeat_interval_ms
        assert mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=6_000).played is True
        assert mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=7_500).played is False
        assert mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=8_999).played is False
        d_rep = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=9_000)
        assert d_rep.alert_state == AlertState.CRITICAL
        assert d_rep.sound_action == "play_critical" and d_rep.played is True
    finally:
        mgr.shutdown()
        engine.shutdown()


def test_alert_manager_mute_unmute_preserves_underlying_detection_state() -> None:
    backend = MockAudioBackend()
    cfg = AudioConfig(
        audio_enabled=True,
        warning_cooldown_ms=1_000,
        critical_cooldown_ms=1_000,
        critical_repeat_interval_ms=0,
    )
    engine = AudioEngine(config=cfg, backend=backend)
    mgr = AlertStateManager(config=cfg, engine=engine)
    try:
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=1_000).played is True

        # Muting stops audio while preserving underlying HIGHLY_DROWSY detection state
        d_mute = mgr.mute(timestamp_ms=1_200)
        assert d_mute.alert_state == AlertState.MUTED
        assert d_mute.detection_state == AlertnessState.HIGHLY_DROWSY
        assert d_mute.target_level == AlertState.WARNING
        assert d_mute.sound_action == "stop" and d_mute.played is False

        # Underlying detection escalates to POSSIBLE_SLEEP while still MUTED -> 0 sounds emitted
        d_esc_muted = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_500)
        assert d_esc_muted.alert_state == AlertState.MUTED
        assert d_esc_muted.detection_state == AlertnessState.POSSIBLE_SLEEP
        assert d_esc_muted.target_level == AlertState.CRITICAL
        assert d_esc_muted.played is False

        # Unmuting while still POSSIBLE_SLEEP restores CRITICAL alarm immediately
        d_unmute_crit = mgr.unmute(timestamp_ms=2_500)
        assert d_unmute_crit.alert_state == AlertState.CRITICAL
        assert d_unmute_crit.sound_action == "play_critical" and d_unmute_crit.played is True

        # Mute again, recover to ALERT while muted, then unmute -> cleanly lands in SILENT without playing
        mgr.mute(timestamp_ms=2_600)
        d_rec_muted = mgr.update(AlertnessState.ALERT, timestamp_ms=3_000)
        assert d_rec_muted.alert_state == AlertState.MUTED and d_rec_muted.target_level == AlertState.SILENT
        d_unmute_silent = mgr.unmute(timestamp_ms=3_500)
        assert d_unmute_silent.alert_state == AlertState.SILENT
        assert d_unmute_silent.played is False and d_unmute_silent.sound_action == "none"
    finally:
        mgr.shutdown()
        engine.shutdown()


def test_alert_manager_unknown_and_camera_disconnected_never_interpreted_as_alert() -> None:
    backend = MockAudioBackend()
    cfg = AudioConfig(audio_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0)
    engine = AudioEngine(config=cfg, backend=backend)
    mgr = AlertStateManager(config=cfg, engine=engine)
    try:
        # Starts safely in UNKNOWN without treating UNKNOWN as ALERT
        init_st = mgr.get_status()
        assert init_st.detection_state == AlertnessState.UNKNOWN
        assert init_st.alert_state == AlertState.SILENT

        # UNKNOWN stops active CRITICAL alarm and keeps underlying detection_state as UNKNOWN
        assert mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_000, camera_connected=True).played is True
        d_unk = mgr.update(AlertnessState.UNKNOWN, timestamp_ms=1_500, camera_connected=True)
        assert d_unk.detection_state == AlertnessState.UNKNOWN
        assert d_unk.detection_state != AlertnessState.ALERT
        assert d_unk.alert_state == AlertState.SILENT
        assert d_unk.sound_action == "stop"
        assert d_unk.suppression_reason == "unknown_or_disconnected"

        # Camera disconnected suppresses WARNING/CRITICAL and stops any active sound
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=2_000, camera_connected=True).played is True
        d_disc = mgr.update(
            AlertnessState.HIGHLY_DROWSY,
            timestamp_ms=2_500,
            camera_connected=False,
        )
        assert d_disc.camera_connected is False
        assert d_disc.alert_state == AlertState.SILENT
        assert d_disc.target_level == AlertState.SILENT
        assert d_disc.sound_action == "stop"
        assert d_disc.played is False

        # Non-rule / unknown label inputs rejected cleanly (cannot pass ML probabilities/strings)
        with pytest.raises(ValueError):
            mgr.update("DROWSY_ML_PROB_0.9", timestamp_ms=3_000)
    finally:
        mgr.shutdown()
        engine.shutdown()


def test_disabled_audio_manager_and_untouched_monitoring_defaults(tmp_path: Path) -> None:
    backend = MockAudioBackend()
    engine = AudioEngine(AudioConfig(), backend=backend)
    mgr = AlertStateManager(config=AudioConfig(), engine=engine)
    try:
        # Even POSSIBLE_SLEEP stays silent cleanly while audio_enabled=False
        d = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_000, camera_connected=True)
        assert d.alert_state == AlertState.CRITICAL
        assert d.played is False
        assert d.suppression_reason == "audio_disabled"
        assert backend.play_calls() == []
    finally:
        mgr.shutdown()
        engine.shutdown()

    # MonitoringService remains completely isolated with ML disabled and RULE_BASED primary
    svc = MonitoringService(config=SleepWatchConfig(), session_store=SessionStore(tmp_path / "sessions"))
    snap = svc.get_state_snapshot()
    assert snap["ml_enabled"] is False
    assert snap["inference_mode"] == "RULE_BASED"
    assert svc.config.audio.audio_enabled is False
    # Explicitly verify zero audio threads remain running across the entire test suite
    assert [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()] == []


def test_winsound_backend_mocked_purge_rotation_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str | None, int]] = []

    class _FakeWinsound:
        SND_PURGE = 1
        SND_FILENAME = 2
        SND_ASYNC = 4
        SND_NODEFAULT = 8

        @staticmethod
        def PlaySound(sound: str | None, flags: int) -> None:
            calls.append((sound, flags))

    monkeypatch.setattr(audio_engine_mod, "_winsound", _FakeWinsound)
    monkeypatch.setattr(audio_engine_mod.platform, "system", lambda: "Windows")
    backend = WinsoundAudioBackend()
    monkeypatch.setattr(backend, "is_device_available", lambda: True)

    wav_data = synthesize_pattern_wav(WARNING_TONE_PATTERN, volume=0.5)
    backend.play_wav(wav_data, AlertSoundType.WARNING, 0.5)
    temp_dir_path = Path(backend._temp_dir.name)
    assert temp_dir_path.is_dir()
    assert calls[0] == (None, _FakeWinsound.SND_PURGE)
    assert calls[1][0] is not None and calls[1][0].endswith("alert_0.wav")
    assert calls[1][1] == (
        _FakeWinsound.SND_FILENAME | _FakeWinsound.SND_ASYNC | _FakeWinsound.SND_NODEFAULT
    )

    backend.close()
    assert backend._temp_dir is None
    assert not temp_dir_path.exists()
    assert calls[-1] == (None, _FakeWinsound.SND_PURGE)
