"""Deterministic mocked tests for Phase 7.4 Offline Voice Alerts & Audio Refinement."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import threading
import time
from typing import Any
import wave

import numpy as np
import pytest

from sleepwatch.audio import (
    AlertSoundType,
    AlertState,
    AlertStateManager,
    AudioEngine,
    CRITICAL_SPEECH_TEXT,
    SpeechAnnouncementRequest,
    SpeechSynthesisError,
    WARNING_SPEECH_TEXT,
    WindowsSapiSpeechAnnouncer,
    default_announcement_text,
    encode_pcm16_wav,
    synthesize_pattern_wav,
)
from sleepwatch.calibration import CalibrationBaseline, save_calibration
from sleepwatch.classification import AlertnessState
from sleepwatch.config import (
    AudioConfig,
    CALIBRATION_SCHEMA_VERSION,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_EAR_INDICES,
    SleepWatchConfig,
    TemporalConfig,
)
from sleepwatch.dashboard import MonitoringService, SessionStore
from sleepwatch.dashboard.server import WEB_DIR, _make_handler_class
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.video_io import VideoFrame


def _sample_wav_pcm(duration_ms: int = 80, amp: int = 12_000, rate: int = 16_000) -> bytes:
    frames = max(1, int(rate * duration_ms / 1000))
    return encode_pcm16_wav([amp if (i % 20) < 10 else -amp for i in range(frames)], sample_rate_hz=rate)


class _RecordingBackend:
    """In-memory audio backend recording exact WAV sizes and chronological order."""

    def __init__(self, *, device_available: bool = True) -> None:
        self.device_available = device_available
        self.lock = threading.Lock()
        self.events: list[tuple[str, AlertSoundType | None, float | None, bytes | None]] = []
        self.closed = False

    def is_device_available(self) -> bool:
        return self.device_available

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        with self.lock:
            self.events.append(("play", sound_type, volume, wav_bytes))

    def stop(self) -> None:
        with self.lock:
            self.events.append(("stop", None, None, None))

    def close(self) -> None:
        with self.lock:
            self.closed = True

    def played_wavs(self) -> list[tuple[AlertSoundType, float, bytes]]:
        with self.lock:
            return [
                (st, float(vol), bytes(data))
                for kind, st, vol, data in self.events
                if kind == "play" and st is not None and data is not None
            ]

    def stop_count(self) -> int:
        with self.lock:
            return sum(1 for kind, *_ in self.events if kind == "stop")


class _InProcessSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> Any:
        return self._in if "r" in mode else self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)

    def setsockopt(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _dispatch_json(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
    lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    if payload is not None:
        lines.extend(["Content-Type: application/json", f"Content-Length: {len(body_bytes)}"])
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
    sock = _InProcessSocket(raw_req)
    handler_cls(sock, ("127.0.0.1", 50000), object())
    head_raw, body = sock.out.getvalue().split(b"\r\n\r\n", 1)
    status = int(head_raw.decode("latin-1").split("\r\n")[0].split(" ", 2)[1])
    return status, json.loads(body.decode("utf-8"))


def _make_landmarks(*, closed: bool) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.50, y=0.50, z=0.0) for _ in range(478)]

    def set_pt(idx: int, x: float, y: float, z: float = 0.0) -> None:
        pts[idx] = LandmarkPoint(x=x, y=y, z=z)

    set_pt(1, 0.50, 0.52, -0.04)
    set_pt(152, 0.50, 0.72, 0.01)

    dy = 0.002 if closed else 0.014
    for idx, (px, py) in zip(
        RIGHT_EYE_EAR_INDICES,
        [(0.40, 0.42), (0.42, 0.42 - dy), (0.44, 0.42 - dy), (0.46, 0.42), (0.44, 0.42 + dy), (0.42, 0.42 + dy)],
    ):
        set_pt(idx, px, py)
    for idx, (px, py) in zip(
        LEFT_EYE_EAR_INDICES,
        [(0.54, 0.42), (0.56, 0.42 - dy), (0.58, 0.42 - dy), (0.60, 0.42), (0.58, 0.42 + dy), (0.56, 0.42 + dy)],
    ):
        set_pt(idx, px, py)

    set_pt(HEAD_POSE_LANDMARK_INDICES[2], 0.40, 0.42, 0.02)
    set_pt(HEAD_POSE_LANDMARK_INDICES[3], 0.60, 0.42, 0.02)
    set_pt(MOUTH_HORIZONTAL_INDICES[0], 0.44, 0.60, 0.02)
    set_pt(MOUTH_HORIZONTAL_INDICES[1], 0.56, 0.60, 0.02)
    for (up_idx, lo_idx), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        set_pt(up_idx, px, 0.60 - 0.004)
        set_pt(lo_idx, px, 0.60 + 0.004)
    return pts


class _ScriptedVideo:
    def __init__(self, schedule: list[tuple[int, str]], *, step_delay_s: float = 0.01) -> None:
        self.schedule = schedule
        self.step_delay_s = step_delay_s
        self.idx = 0
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def read(self) -> VideoFrame | None:
        if not self.opened:
            return None
        time.sleep(self.step_delay_s)
        ts_ms = self.idx * 200
        tag = self.schedule[self.idx][1] if self.idx < len(self.schedule) else self.schedule[-1][1]
        bgr = np.full((240, 320, 3), 32, dtype=np.uint8)
        bgr[0, 0, 0] = 2 if tag == "CLOSED" else 1
        frame = VideoFrame(
            bgr_frame=bgr,
            rgb_frame=bgr[:, :, ::-1].copy(),
            timestamp_ms=ts_ms,
            frame_index=self.idx,
            width=320,
            height=240,
        )
        self.idx += 1
        return frame

    def close(self) -> None:
        self.opened = False
        self.closed = True


class _ScriptedLandmarker:
    def __init__(self) -> None:
        self._open_lm = _make_landmarks(closed=False)
        self._closed_lm = _make_landmarks(closed=True)

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        closed = int(rgb_frame[0, 0, 2]) == 2
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=self._closed_lm if closed else self._open_lm, blendshapes={})],
        )

    def close(self) -> None:
        return None


def _fast_temporal_cfg() -> TemporalConfig:
    return TemporalConfig(
        window_duration_ms=4_000,
        min_valid_observation_ms=600,
        prolonged_closure_duration_ms=600,
        possible_sleep_closure_ms=1_000,
        perclos_slightly_drowsy_pct=15.0,
        perclos_highly_drowsy_pct=30.0,
        escalation_persistence_ms=0,
        recovery_persistence_ms=0,
        possible_sleep_persistence_ms=0,
        max_face_absent_ms=500,
        max_frame_gap_ms=1_000,
    )


def _baseline() -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-12-06T00:00:00+00:00",
        sample_count=40,
        duration_seconds=5.0,
        ear=0.40,
        mar=0.01,
        pitch=-5.0,
        yaw=0.0,
        roll=0.0,
    )


def test_offline_speech_config_defaults_and_sapi_announcer_availability_and_caching() -> None:
    cfg = SleepWatchConfig()
    assert cfg.audio.audio_enabled is False
    assert cfg.audio.speech_enabled is False
    assert cfg.audio.speech_cooldown_ms == 12_000
    assert cfg.audio.speech_voice is None

    with pytest.raises(ValueError):
        AudioConfig(speech_cooldown_ms=-1)
    with pytest.raises(ValueError):
        AudioConfig(speech_voice="   ")

    assert default_announcement_text("HIGHLY_DROWSY") is None  # Mapped via AlertState strings
    assert default_announcement_text("WARNING") == WARNING_SPEECH_TEXT
    assert default_announcement_text("CRITICAL") == CRITICAL_SPEECH_TEXT

    synth_calls: list[tuple[str, str | None]] = []

    def _fake_synth(msg: str, voice: str | None) -> bytes:
        synth_calls.append((msg, voice))
        return _sample_wav_pcm(duration_ms=60, amp=10_000)

    announcer = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft David Desktop", "Microsoft Zira Desktop"],
        synth_fn=_fake_synth,
    )
    assert announcer.is_available() is True
    assert announcer.available_voices() == ["Microsoft David Desktop", "Microsoft Zira Desktop"]

    # First synthesis calls synth_fn once and scales volume; second reuses cached WAV
    w1 = announcer.synthesize_wav(
        SpeechAnnouncementRequest("WARNING", WARNING_SPEECH_TEXT, volume=0.5, timestamp_ms=100)
    )
    w2 = announcer.synthesize_wav(
        SpeechAnnouncementRequest("WARNING", WARNING_SPEECH_TEXT, volume=1.0, timestamp_ms=200)
    )
    assert len(synth_calls) == 1

    with wave.open(io.BytesIO(w1), "rb") as r1, wave.open(io.BytesIO(w2), "rb") as r2:
        p1 = max(abs(x) for x in struct.unpack(f"<{r1.getnframes()}h", r1.readframes(r1.getnframes())))
        p2 = max(abs(x) for x in struct.unpack(f"<{r2.getnframes()}h", r2.readframes(r2.getnframes())))
    assert p1 == pytest.approx(5_000, abs=2)
    assert p2 == pytest.approx(10_000, abs=2)

    with pytest.raises(SpeechSynthesisError, match="not installed"):
        announcer.synthesize_wav(
            SpeechAnnouncementRequest(
                "CRITICAL", CRITICAL_SPEECH_TEXT, volume=0.9, timestamp_ms=300, voice_name="GhostVoice"
            )
        )
    announcer.shutdown()


def test_coordinated_warning_critical_priority_and_non_interrupted_speech() -> None:
    backend = _RecordingBackend()
    spoken_msgs: list[tuple[str, str | None]] = []

    def _fake_synth(msg: str, voice: str | None) -> bytes:
        spoken_msgs.append((msg, voice))
        return _sample_wav_pcm(duration_ms=120, amp=10_000)

    announcer = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft Zira Desktop"],
        synth_fn=_fake_synth,
    )
    cfg = AudioConfig(
        audio_enabled=True,
        speech_enabled=True,
        warning_cooldown_ms=500,
        critical_cooldown_ms=200,
        critical_repeat_interval_ms=300,
        speech_cooldown_ms=4_000,
        speech_voice="Microsoft Zira Desktop",
    )
    engine = AudioEngine(config=cfg, backend=backend, tone_speech_gap_cap_ms=15)
    mgr = AlertStateManager(config=cfg, engine=engine, speech_announcer=announcer, owns_engine=True)
    try:
        # 1. HIGHLY_DROWSY triggers WARNING tone THEN WARNING speech sequentially
        d_warn = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=1_000)
        assert d_warn.played is True
        # Duplicate frame does NOT repeat speech
        d_dup = mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=1_050)
        assert d_dup.played is False
        assert engine.wait_idle(timeout_sec=2.0)

        assert spoken_msgs[-1] == (WARNING_SPEECH_TEXT, "Microsoft Zira Desktop")
        played_1 = backend.played_wavs()
        assert len(played_1) == 2  # Tone WAV followed by Speech WAV
        assert played_1[0][0] == AlertSoundType.WARNING
        assert played_1[1][0] == AlertSoundType.WARNING

        # 2. Immediate escalation to POSSIBLE_SLEEP is NOT blocked by recent WARNING speech cooldown!
        d_crit = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_500)
        assert d_crit.alert_state == AlertState.CRITICAL and d_crit.played is True
        assert engine.wait_idle(timeout_sec=2.0)
        assert spoken_msgs[-1] == (CRITICAL_SPEECH_TEXT, "Microsoft Zira Desktop")

        # 3. While CRITICAL repeat tone interval passes (< speech_cooldown_ms=4000ms),
        # tone plays without repeating speech!
        d_rep_tone_only = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=2_200)
        assert d_rep_tone_only.played is True
        assert engine.wait_idle(timeout_sec=2.0)
        assert len(spoken_msgs) == 2
        assert engine.get_status().speech_play_count == 2
        assert len(backend.played_wavs()) == 5

        # 4. After speech_cooldown_ms elapses (>= 4000ms after 1500 -> >= 5500ms),
        # CRITICAL speaks again using cached SAPI synthesis (synthesis=2, play_count=3, wavs=7)
        d_rep_with_speech = mgr.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=5_600)
        assert d_rep_with_speech.played is True
        assert engine.wait_idle(timeout_sec=2.0)
        assert engine.get_status().speech_play_count == 3
        assert len(spoken_msgs) == 2
        assert len(backend.played_wavs()) == 7
    finally:
        mgr.shutdown()
        assert engine.get_status().worker_alive is False


def test_critical_priority_preempts_warning_and_tone_does_not_interrupt_active_critical_speech() -> None:
    backend = _RecordingBackend()
    speech_blocker = threading.Event()
    synth_calls: list[str] = []

    class _SyncSpeech:
        estimated_duration_ms = 250

        def __init__(self) -> None:
            self.stopped = 0
            self.started = threading.Event()

        def is_available(self) -> bool:
            return True

        def announce(self, req: SpeechAnnouncementRequest) -> bool:
            synth_calls.append(req.message)
            self.started.set()
            speech_blocker.wait(timeout=2.0)
            return True

        def stop(self) -> None:
            self.stopped += 1
            speech_blocker.set()

        def shutdown(self) -> None:
            self.stop()

    tts = _SyncSpeech()
    cfg = AudioConfig(
        audio_enabled=True,
        speech_enabled=True,
        warning_cooldown_ms=0,
        critical_cooldown_ms=0,
        critical_repeat_interval_ms=0,
        speech_cooldown_ms=0,
    )
    engine = AudioEngine(config=cfg, backend=backend, tone_speech_gap_cap_ms=30)
    try:
        crit_req = SpeechAnnouncementRequest("CRITICAL", CRITICAL_SPEECH_TEXT, volume=0.9, timestamp_ms=1_000)
        warn_req = SpeechAnnouncementRequest("WARNING", WARNING_SPEECH_TEXT, volume=0.6, timestamp_ms=1_100)

        assert engine.play(
            AlertSoundType.CRITICAL,
            speech_request=crit_req,
            speech_announcer=tts,
            allow_interrupt_speech=True,
        )
        assert tts.started.wait(timeout=1.5)
        assert engine.get_status().active_phase == "SPEECH"

        # Same or lower-priority non-preemptive tone MUST NOT interrupt ongoing CRITICAL speech
        assert (
            engine.play(
                AlertSoundType.CRITICAL,
                replace_active=True,
                allow_interrupt_speech=False,
            )
            is False
        )
        assert (
            engine.play(
                AlertSoundType.WARNING,
                speech_request=warn_req,
                speech_announcer=tts,
                replace_active=True,
                allow_interrupt_speech=False,
            )
            is False
        )

        speech_blocker.set()
        assert engine.wait_idle(timeout_sec=1.5)
        assert synth_calls == [CRITICAL_SPEECH_TEXT]
    finally:
        engine.shutdown()


def test_recovery_mute_and_disable_cancel_pending_speech() -> None:
    backend = _RecordingBackend()
    spoken: list[str] = []

    announcer = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft David Desktop"],
        synth_fn=lambda msg, _v: spoken.append(msg) or _sample_wav_pcm(duration_ms=120),
    )
    # Use real 380ms tone delay before speech so recovery / mute inside <50ms cancels speech deterministically!
    cfg = AudioConfig(
        audio_enabled=True,
        speech_enabled=True,
        warning_cooldown_ms=0,
        critical_cooldown_ms=0,
        speech_cooldown_ms=0,
    )
    engine = AudioEngine(config=cfg, backend=backend)
    mgr = AlertStateManager(config=cfg, engine=engine, speech_announcer=announcer, owns_engine=True)
    try:
        # 1. Fast recovery cancels pending speech cleanly before tone finishes
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=1_000).played is True
        time.sleep(0.05)
        d_rec = mgr.update(AlertnessState.ALERT, timestamp_ms=1_050)
        assert d_rec.alert_state == AlertState.SILENT and d_rec.sound_action == "stop"
        assert engine.wait_idle(timeout_sec=1.0)
        assert spoken == []

        # 2. Mute during WARNING tone cancels pending speech cleanly
        assert mgr.update(AlertnessState.HIGHLY_DROWSY, timestamp_ms=2_000).played is True
        time.sleep(0.05)
        d_mute = mgr.mute(timestamp_ms=2_050)
        assert d_mute.alert_state == AlertState.MUTED
        assert engine.wait_idle(timeout_sec=1.0)
        assert spoken == []
        mgr.unmute(timestamp_ms=2_100)
        mgr.update(AlertnessState.ALERT, timestamp_ms=2_200)

        # 3. Disabling speech_enabled cancels pending speech cleanly without breaking tone
        assert mgr.update(AlertnessState.CRITICAL if hasattr(AlertnessState, "CRITICAL") else AlertnessState.POSSIBLE_SLEEP, timestamp_ms=3_000).played is True
        time.sleep(0.05)
        mgr.set_speech_settings(speech_enabled=False)
        assert engine.wait_idle(timeout_sec=1.0)
        assert spoken == []
    finally:
        mgr.shutdown()


def test_speech_unavailable_and_exceptions_do_not_break_alert_tones(tmp_path: Path) -> None:
    # 1. Unavailable SAPI announcer degrades cleanly; tone alerting continues unaffected
    backend_unavail = _RecordingBackend()
    no_voice_announcer = WindowsSapiSpeechAnnouncer(probe_fn=lambda: [])
    cfg = AudioConfig(audio_enabled=True, speech_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0)
    eng1 = AudioEngine(config=cfg, backend=backend_unavail)
    mgr1 = AlertStateManager(config=cfg, engine=eng1, speech_announcer=no_voice_announcer, owns_engine=True)
    try:
        assert mgr1.get_status().speech_available is False
        d = mgr1.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_000)
        assert d.played is True
        assert eng1.wait_idle(timeout_sec=1.0)
        assert len(backend_unavail.played_wavs()) == 1  # CRITICAL tone played normally
    finally:
        mgr1.shutdown()

    # 2. Synthesis exception marks speech_degraded without weakening alert tones
    backend_err = _RecordingBackend()
    failing_announcer = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft David Desktop"],
        synth_fn=lambda _m, _v: (_ for _ in ()).throw(RuntimeError("SAPI COM crashed")),
    )
    eng2 = AudioEngine(config=cfg, backend=backend_err, tone_speech_gap_cap_ms=5)
    mgr2 = AlertStateManager(config=cfg, engine=eng2, speech_announcer=failing_announcer, owns_engine=True)
    try:
        d = mgr2.update(AlertnessState.POSSIBLE_SLEEP, timestamp_ms=1_000)
        assert d.played is True
        assert eng2.wait_idle(timeout_sec=1.5)
        st = eng2.get_status()
        assert st.degraded is False  # Tone audio remains healthy!
        assert st.speech_degraded is True
        assert "SAPI COM crashed" in (st.speech_error or "")
        assert len(backend_err.played_wavs()) == 1  # CRITICAL tone succeeded!
    finally:
        mgr2.shutdown()


def test_monitoring_loop_nonblocking_with_slow_speech_and_thread_cleanup(tmp_path: Path) -> None:
    calib = tmp_path / "calib.json"
    save_calibration(_baseline(), calib)

    synth_blocker = threading.Event()
    synth_started = threading.Event()

    def _slow_synth(_msg: str, _voice: str | None) -> bytes:
        synth_started.set()
        synth_blocker.wait(timeout=2.0)
        return _sample_wav_pcm(duration_ms=40)

    slow_tts = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft David Desktop"],
        synth_fn=_slow_synth,
    )
    backend = _RecordingBackend()
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 3_600, 200)]
    videos: list[_ScriptedVideo] = []

    def v_factory(_idx: int) -> _ScriptedVideo:
        v = _ScriptedVideo(schedule, step_delay_s=0.005)
        videos.append(v)
        return v

    svc = MonitoringService(
        config=SleepWatchConfig(
            temporal=_fast_temporal_cfg(),
            audio=AudioConfig(
                audio_enabled=True,
                speech_enabled=True,
                warning_cooldown_ms=0,
                critical_cooldown_ms=0,
                speech_cooldown_ms=0,
            ),
        ),
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=calib,
        ml_models_dir=tmp_path / "no_ml",
        video_factory=v_factory,
        landmarker_factory=lambda _cfg: _ScriptedLandmarker(),
        audio_backend=backend,
        speech_announcer=slow_tts,
    )
    try:
        svc.start()
        deadline = time.time() + 3.0
        while svc.is_streaming_active() and time.time() < deadline:
            time.sleep(0.01)
        # Camera frame loop completed all frames cleanly without stalling on slow TTS
        assert videos[0].idx >= len(schedule)
    finally:
        synth_blocker.set()
        svc.shutdown()
        assert svc.get_audio_status()["worker_alive"] is False
        assert [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()] == []


def test_dashboard_speech_api_and_js_ui_sync(tmp_path: Path) -> None:
    calib = tmp_path / "calib.json"
    save_calibration(_baseline(), calib)

    mock_sapi = WindowsSapiSpeechAnnouncer(
        probe_fn=lambda: ["Microsoft David Desktop", "Microsoft Zira Desktop"],
        synth_fn=lambda _m, _v: _sample_wav_pcm(duration_ms=40),
    )
    svc = MonitoringService(
        config=SleepWatchConfig(),
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=calib,
        ml_models_dir=tmp_path / "no_ml",
        audio_backend=_RecordingBackend(),
        speech_announcer=mock_sapi,
    )
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)
        c0, a0 = _dispatch_json(handler_cls, "GET", "/api/audio")
        assert c0 == 200
        assert a0["audio_enabled"] is False
        assert a0["speech_enabled"] is False
        assert a0["speech_available"] is True
        assert a0["speech_cooldown_ms"] == 12_000
        assert a0["available_voices"] == ["Microsoft David Desktop", "Microsoft Zira Desktop"]

        # Valid speech updates via /api/audio/settings
        c1, a1 = _dispatch_json(
            handler_cls,
            "POST",
            "/api/audio/settings",
            payload={
                "audio_enabled": True,
                "speech_enabled": True,
                "speech_cooldown_ms": 6_000,
                "speech_voice": "Microsoft Zira Desktop",
            },
        )
        assert c1 == 200
        assert a1["speech_enabled"] is True
        assert a1["speech_cooldown_ms"] == 6_000
        assert a1["speech_voice"] == "Microsoft Zira Desktop"
        assert "Microsoft Zira Desktop" in a1["speech_status_message"]

        # Invalid cooldown/voice rejected with 400
        assert _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload={"speech_cooldown_ms": -5})[0] == 400
        assert _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload={"speech_voice": "FakeVoice"})[0] == 400
        assert _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload={"speech_enabled": 1})[0] == 400

        # Reset voice back to default via null
        c2, a2 = _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload={"speech_voice": None})
        assert c2 == 200 and a2["speech_voice"] is None
    finally:
        svc.shutdown()

    # Execute actual app.js UI bindings when Node.js is available
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("Node.js unavailable")

    app_js_path = (WEB_DIR / "app.js").resolve()
    node_script = f"""
const fs = require("fs");
const vm = require("vm");
const elements = new Map();
function makeEl(id) {{
  if (elements.has(id)) return elements.get(id);
  const el = {{
    id, value: "", checked: false, disabled: false, textContent: "", innerHTML: "", className: "",
    dataset: {{}}, attrs: {{}}, listeners: {{}}, style: {{}},
    classList: {{
      classes: new Set(),
      add(c) {{ this.classes.add(c); }}, remove(c) {{ this.classes.delete(c); }},
      toggle(c, force) {{ if (force) this.classes.add(c); else this.classes.delete(c); }},
      contains(c) {{ return this.classes.has(c); }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = v; }},
    addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }},
    dispatch(ev) {{ for (const fn of (this.listeners[ev] || [])) fn({{ target: el }}); }},
    removeAttribute() {{}},
    getContext() {{ return {{ clearRect(){{}}, fillRect(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}}, stroke(){{}}, fillText(){{}}, setLineDash(){{}} }}; }},
    getBoundingClientRect() {{ return {{ left: 0, width: 100 }}; }},
  }};
  elements.set(id, el);
  return el;
}}
const calls = [];
let mockAudio = {{
  audio_enabled: true, muted: false, alert_state: "SILENT", detection_state: "UNKNOWN",
  device_available: true, device_status_message: "Audio output device ready.", degraded: false,
  warning_volume_pct: 60, critical_volume_pct: 90,
  speech_enabled: false, speech_available: true, speech_degraded: false,
  speech_cooldown_ms: 12000, speech_voice: null,
  available_voices: ["Microsoft David Desktop", "Microsoft Zira Desktop"],
  speech_status_message: "Offline speech ready (2 voice(s) installed; disabled by default).",
}};
const sandbox = {{
  document: {{
    getElementById: (id) => makeEl(id), querySelectorAll: () => [], querySelector: () => null,
    createElement: () => makeEl("tmp"), body: {{ appendChild(){{}} }}, activeElement: null,
  }},
  fetch: async (url, opts = {{}}) => {{
    calls.push({{ url, body: opts.body || null }});
    if (url === "/api/settings") return {{ ok: true, json: async () => ({{ camera_index: 0, sessions_dir: "s", ml_available: false, available_ml_models: [], ml_enabled: false, ml_status_message: "No", calibration: {{ loaded: false, message: "No" }}, thresholds_locked_notice: "Locked", audio: mockAudio }}) }};
    if (url === "/api/sessions") return {{ ok: true, json: async () => ({{ sessions: [], corrupted_sessions: [] }}) }};
    if (url === "/api/state") return {{ ok: true, json: async () => ({{ status: "IDLE", camera_connected: false, camera_index: 0, inference_mode: "RULE_BASED", metrics: {{ alertness_state: "UNKNOWN" }}, audio: mockAudio }}) }};
    if (url === "/api/audio/settings") {{
      const p = JSON.parse(opts.body);
      Object.assign(mockAudio, p);
      return {{ ok: true, json: async () => mockAudio }};
    }}
    return {{ ok: true, json: async () => mockAudio }};
  }},
  setInterval: () => 1, Number, Boolean, Math, JSON, Date, encodeURIComponent,
}};
vm.runInNewContext(fs.readFileSync({json.dumps(str(app_js_path))}, "utf8"), sandbox);
(async () => {{
  await new Promise((r) => setTimeout(r, 30));
  if (makeEl("setSpeechEnabled").disabled !== false) throw new Error("Expected speech toggle enabled when backend available");
  if (makeEl("setSpeechVoice").classList.contains("hidden")) throw new Error("Expected voice dropdown visible");

  makeEl("setSpeechEnabled").checked = true;
  makeEl("setSpeechEnabled").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  makeEl("setSpeechCooldownSec").value = "8";
  makeEl("setSpeechCooldownSec").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  makeEl("setSpeechVoice").value = "Microsoft Zira Desktop";
  makeEl("setSpeechVoice").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  console.log(JSON.stringify({{ calls }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    proc = subprocess.run([node_exe, "-e", node_script], capture_output=True, text=True, check=True, timeout=15)
    parsed = json.loads(proc.stdout)
    bodies = [json.loads(c["body"]) for c in parsed["calls"] if c["url"] == "/api/audio/settings"]
    assert {"speech_enabled": True} in bodies
    assert {"speech_cooldown_ms": 8000} in bodies
    assert {"speech_voice": "Microsoft Zira Desktop"} in bodies

