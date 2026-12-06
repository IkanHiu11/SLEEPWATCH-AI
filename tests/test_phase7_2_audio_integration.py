"""Deterministic mocked integration tests for Phase 7.2 RuleClassifier -> Audio linking."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from sleepwatch.audio import (
    AlertSoundType,
    AlertState,
    DEFAULT_SPEECH_UNAVAILABLE_REASON,
    SpeechAnnouncementRequest,
    UnavailableSpeechAnnouncer,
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
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.ml import CORE_TEMPORAL_FEATURE_NAMES, ModelArtifactBundle, save_model_bundle
from sleepwatch.ml.predictor import MLPredictionResult, MLPredictor
from sleepwatch.video_io import VideoFrame


class _MockAudioBackend:
    """In-memory audio backend for deterministic MonitoringService integration tests."""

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
        self.events: list[tuple[str, AlertSoundType | None]] = []
        self.closed = False

    def is_device_available(self) -> bool:
        return self.device_available

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        del wav_bytes, volume
        with self.lock:
            self.events.append(("play", sound_type))
            self.play_started.set()
        if self.play_blocker is not None:
            self.play_blocker.wait(timeout=2.0)
        if self.raise_on_play is not None:
            raise self.raise_on_play

    def stop(self) -> None:
        with self.lock:
            self.events.append(("stop", None))
        if self.play_blocker is not None:
            self.play_blocker.set()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.events.append(("close", None))

    def play_sounds(self) -> list[AlertSoundType]:
        with self.lock:
            return [stype for kind, stype in self.events if kind == "play" and stype is not None]

    def stop_count(self) -> int:
        with self.lock:
            return sum(1 for kind, _ in self.events if kind == "stop")


class _MockSpeechAnnouncer:
    """Deterministic stub implementing ``SpeechAnnouncer`` protocol for hook verification."""

    def __init__(self, *, available: bool = True, raise_on_announce: bool = False) -> None:
        self.available = available
        self.raise_on_announce = raise_on_announce
        self.requests: list[SpeechAnnouncementRequest] = []
        self.stop_calls = 0
        self.shutdown_calls = 0

    def is_available(self) -> bool:
        return self.available

    def announce(self, request: SpeechAnnouncementRequest) -> bool:
        if self.raise_on_announce:
            raise RuntimeError("TTS failure")
        self.requests.append(request)
        return True

    def stop(self) -> None:
        self.stop_calls += 1

    def shutdown(self) -> None:
        self.shutdown_calls += 1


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
    def __init__(
        self,
        schedule: list[tuple[int, str]],
        *,
        step_delay_s: float = 0.005,
        disconnect_after: int | None = None,
        loop_tail_forever: bool = False,
    ) -> None:
        self.schedule = list(schedule)
        self.step_delay_s = step_delay_s
        self.disconnect_after = disconnect_after
        self.loop_tail_forever = loop_tail_forever
        self.idx = 0
        self.opened = False
        self.closed = False
        self.last_ts_sent = 0
        self.frame_timestamps_wall: list[float] = []

    def open(self) -> None:
        self.opened = True

    def read(self) -> VideoFrame | None:
        if not self.opened:
            return None
        if self.disconnect_after is not None and self.idx >= self.disconnect_after:
            return None
        if self.idx >= len(self.schedule):
            if not self.loop_tail_forever:
                return None
            ts_ms = self.last_ts_sent + 200
            tag = self.schedule[-1][1]
        else:
            ts_ms, tag = self.schedule[self.idx]

        self.last_ts_sent = ts_ms
        time.sleep(self.step_delay_s)
        self.frame_timestamps_wall.append(time.perf_counter())

        bgr = np.full((240, 320, 3), 32, dtype=np.uint8)
        bgr[0, 0, 0] = {"OPEN": 1, "CLOSED": 2, "MISSING": 3}[tag]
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
        tag_id = int(rgb_frame[0, 0, 2])
        if tag_id == 3:
            return FaceLandmarkerOutput(timestamp_ms=timestamp_ms, face_detected=False, num_faces=0, faces=[])
        landmarks = self._closed_lm if tag_id == 2 else self._open_lm
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=landmarks, blendshapes={})],
        )

    def close(self) -> None:
        return None


def _fast_temporal_config() -> TemporalConfig:
    """Fast-time TemporalConfig for deterministic integration simulation without long waits."""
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


def _baseline(ear: float = 0.40) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-12-06T00:00:00+00:00",
        sample_count=40,
        duration_seconds=5.0,
        ear=ear,
        mar=0.01,
        pitch=-5.0,
        yaw=0.0,
        roll=0.0,
    )


def _build_service(
    tmp_path: Path,
    schedule: list[tuple[int, str]],
    *,
    audio_cfg: AudioConfig,
    audio_backend: _MockAudioBackend,
    disconnect_after: int | None = None,
    loop_tail_forever: bool = False,
    step_delay_s: float = 0.015,
    speech_announcer: Any = None,
    ml_dir: Path | None = None,
) -> tuple[MonitoringService, list[_ScriptedVideo]]:
    calib_path = tmp_path / "calib.json"
    save_calibration(_baseline(), calib_path)

    cfg = SleepWatchConfig(temporal=_fast_temporal_config(), audio=audio_cfg)
    videos: list[_ScriptedVideo] = []

    def v_factory(_idx: int) -> _ScriptedVideo:
        v = _ScriptedVideo(
            schedule,
            step_delay_s=step_delay_s,
            disconnect_after=disconnect_after,
            loop_tail_forever=loop_tail_forever,
        )
        videos.append(v)
        return v

    svc = MonitoringService(
        config=cfg,
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=calib_path,
        ml_models_dir=ml_dir or (tmp_path / "no_ml"),
        video_factory=v_factory,
        landmarker_factory=lambda _cfg: _ScriptedLandmarker(),
        audio_backend=audio_backend,
        speech_announcer=speech_announcer,
    )
    return svc, videos


def _wait_for_condition(predicate: Any, timeout_s: float = 4.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_monitoring_integration_escalation_downgrade_recovery_and_unknown_silencing(
    tmp_path: Path,
) -> None:
    # Build realistic continuous schedule exercising every RuleClassifier -> Audio transition:
    # 0..800ms OPEN (ALERT) -> 1000..1600ms CLOSED (>=600ms, high PERCLOS -> HIGHLY_DROWSY = WARNING)
    # -> 1800..2200ms CLOSED (>=1000ms -> POSSIBLE_SLEEP = CRITICAL)
    # -> 2400..2800ms OPEN (still high PERCLOS in 4s window -> HIGHLY_DROWSY = downgrade WARNING)
    # -> 3000..7000ms OPEN (window clears PERCLOS <15% -> ALERT = SILENT)
    # -> 7200..7400ms CLOSED (>=600ms + reopened? keep short HIGHLY_DROWSY/CRITICAL? Use long CLOSED -> UNKNOWN dropout!)
    schedule: list[tuple[int, str]] = (
        [(t, "OPEN") for t in range(0, 1_000, 200)]
        + [(1_000, "CLOSED"), (1_200, "CLOSED"), (1_400, "CLOSED"), (1_600, "OPEN"), (1_800, "CLOSED")]
        + [(t, "CLOSED") for t in range(2_000, 3_200, 200)]
        + [(t, "OPEN") for t in range(3_200, 8_600, 200)]
        + [(t, "CLOSED") for t in range(8_600, 9_800, 200)]
        + [(t, "MISSING") for t in range(9_800, 11_000, 200)]
    )
    # Inspect exact schedule progression carefully using fast AudioConfig
    audio_cfg = AudioConfig(
        audio_enabled=True,
        warning_cooldown_ms=500,
        critical_cooldown_ms=300,
        critical_repeat_interval_ms=0,
    )
    backend = _MockAudioBackend()
    svc, _videos = _build_service(
        tmp_path,
        schedule,
        audio_cfg=audio_cfg,
        audio_backend=backend,
        step_delay_s=0.015,
    )
    try:
        svc.start(camera_index=0)
        assert _wait_for_condition(lambda: not svc.is_streaming_active(), timeout_s=6.0)
        svc.stop()

        sounds = backend.play_sounds()
        # Verify ordered WARNING -> CRITICAL escalation -> WARNING downgrade sequence occurred
        first_warn = sounds.index(AlertSoundType.WARNING)
        first_crit = sounds.index(AlertSoundType.CRITICAL)
        assert first_warn < first_crit
        assert AlertSoundType.WARNING in sounds[first_crit + 1 :]

        # Ending on MISSING -> UNKNOWN must silence cleanly
        audio_st = svc.get_audio_status()
        assert audio_st["alert_state"] == AlertState.SILENT.value
        assert audio_st["detection_state"] == AlertnessState.UNKNOWN.value
        assert audio_st["camera_connected"] is False
    finally:
        svc.shutdown()
        assert svc.alert_manager.engine.get_status().worker_alive is False


def test_monitoring_integration_phase_specific_warning_critical_and_recovery(tmp_path: Path) -> None:
    backend = _MockAudioBackend()
    audio_cfg = AudioConfig(
        audio_enabled=True,
        warning_cooldown_ms=200,
        critical_cooldown_ms=200,
        critical_repeat_interval_ms=600,
    )

    # 1. Closed >=1000ms drives POSSIBLE_SLEEP (CRITICAL) -> then 4.5s OPEN drops PERCLOS to ALERT (SILENT)
    schedule = (
        [(t, "OPEN") for t in range(0, 1_000, 200)]
        + [(t, "CLOSED") for t in range(1_000, 3_000, 200)]
        + [(t, "OPEN") for t in range(3_000, 8_000, 200)]
    )
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=audio_cfg,
        audio_backend=backend,
        step_delay_s=0.015,
    )
    try:
        svc.start()
        assert _wait_for_condition(lambda: not svc.is_streaming_active(), timeout_s=6.0)
        svc.stop()

        sounds = backend.play_sounds()
        assert sounds.count(AlertSoundType.CRITICAL) >= 1
        assert backend.stop_count() >= 1
        assert svc.get_audio_status()["alert_state"] == AlertState.SILENT.value
    finally:
        svc.shutdown()


def test_monitoring_camera_disconnect_and_stop_silence_active_alarm(tmp_path: Path) -> None:
    # Disconnect mid-POSSIBLE_SLEEP (frame index 12) while CRITICAL alarm is active
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 4_000, 200)]
    backend = _MockAudioBackend()
    audio_cfg = AudioConfig(
        audio_enabled=True,
        warning_cooldown_ms=100,
        critical_cooldown_ms=100,
        critical_repeat_interval_ms=0,
    )
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=audio_cfg,
        audio_backend=backend,
        disconnect_after=12,
        step_delay_s=0.02,
    )
    try:
        svc.start()
        assert _wait_for_condition(lambda: svc.get_state_snapshot()["status"] == "ERROR", timeout_s=5.0)
        svc.stop()

        audio_st = svc.get_audio_status()
        assert audio_st["alert_state"] == AlertState.SILENT.value
        assert audio_st["camera_connected"] is False
        assert backend.play_sounds()[-1] in {AlertSoundType.WARNING, AlertSoundType.CRITICAL}
        assert backend.stop_count() >= 1
    finally:
        svc.shutdown()


def test_monitoring_stop_restart_reuses_audio_engine_and_clean_shutdown(tmp_path: Path) -> None:
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 2_800, 200)]
    backend = _MockAudioBackend()
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=AudioConfig(audio_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0, critical_repeat_interval_ms=0),
        audio_backend=backend,
        loop_tail_forever=True,
        step_delay_s=0.015,
    )
    try:
        mgr_id = id(svc.alert_manager)
        eng_id = id(svc.alert_manager.engine)

        # Session 1 -> wait until CRITICAL activates, then stop cleanly
        svc.start()
        assert _wait_for_condition(
            lambda: svc.get_audio_status()["alert_state"] == AlertState.CRITICAL.value,
            timeout_s=4.0,
        )
        svc.stop()
        assert svc.get_audio_status()["alert_state"] == AlertState.SILENT.value

        # Session 2 -> restart must reuse exact same AlertStateManager & AudioEngine instances
        svc.start()
        assert id(svc.alert_manager) == mgr_id
        assert id(svc.alert_manager.engine) == eng_id
        assert _wait_for_condition(
            lambda: svc.get_audio_status()["alert_state"] == AlertState.CRITICAL.value,
            timeout_s=4.0,
        )
        svc.stop()
        assert svc.get_audio_status()["alert_state"] == AlertState.SILENT.value
    finally:
        svc.shutdown()

    assert backend.closed is True
    assert svc.get_audio_status()["worker_alive"] is False
    assert [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()] == []


def test_monitoring_audio_disabled_by_default_spawns_no_threads_or_playback(tmp_path: Path) -> None:
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 2_600, 200)]
    backend = _MockAudioBackend()
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=AudioConfig(),  # audio_enabled=False default
        audio_backend=backend,
        step_delay_s=0.005,
    )
    try:
        assert svc.config.audio.audio_enabled is False
        svc.start()
        assert _wait_for_condition(lambda: not svc.is_streaming_active(), timeout_s=4.0)
        svc.stop()
        assert backend.play_sounds() == []
        assert svc.get_audio_status()["worker_alive"] is False
        assert [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()] == []
    finally:
        svc.shutdown()


def test_monitoring_backend_failure_and_slow_play_isolated_from_frame_loop(tmp_path: Path) -> None:
    # 1. Slow/blocking backend play_wav does not block MonitoringService frame loop
    blocker = threading.Event()
    slow_backend = _MockAudioBackend(play_blocker=blocker)
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 3_600, 200)]
    svc_slow, vids_slow = _build_service(
        tmp_path / "slow",
        schedule,
        audio_cfg=AudioConfig(audio_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0),
        audio_backend=slow_backend,
        step_delay_s=0.005,
    )
    try:
        svc_slow.start()
        assert slow_backend.play_started.wait(timeout=3.0)
        # Even while play_wav stays blocked on `blocker`, video capture finishes remaining frames rapidly!
        assert _wait_for_condition(lambda: not svc_slow.is_streaming_active(), timeout_s=3.0)
        assert vids_slow[0].idx == len(schedule)
    finally:
        blocker.set()
        svc_slow.shutdown()

    # 2. Backend RuntimeError degrades gracefully without crashing monitoring
    err_backend = _MockAudioBackend(raise_on_play=RuntimeError("Mock speaker failure"))
    svc_err, _ = _build_service(
        tmp_path / "err",
        schedule,
        audio_cfg=AudioConfig(audio_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0),
        audio_backend=err_backend,
        step_delay_s=0.005,
    )
    try:
        svc_err.start()
        assert _wait_for_condition(lambda: not svc_err.is_streaming_active(), timeout_s=4.0)
        summary = svc_err.stop()
        assert summary is not None and summary["stop_reason"] == "camera_disconnected_or_stream_ended"
        assert svc_err.get_state_snapshot()["last_error"] == "Camera stream ended or disconnected."
        assert svc_err.alert_manager.engine.wait_idle(timeout_sec=1.0)
        assert svc_err.get_audio_status()["degraded"] is True
        assert "Mock speaker failure" in (svc_err.get_audio_status()["audio_error"] or "")
    finally:
        svc_err.shutdown()


def test_ml_predictions_never_trigger_audio_alerts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ml_dir = tmp_path / "models" / "ml"
    dummy = DummyClassifier(strategy="constant", constant="HIGHLY_DROWSY")
    x_stub = pd.DataFrame([{name: 0.25 for name in CORE_TEMPORAL_FEATURE_NAMES} for _ in range(3)])
    dummy.fit(x_stub, ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"])
    save_model_bundle(
        ModelArtifactBundle(
            model_name="stub_ml_drowsy",
            estimator=dummy,
            feature_schema_version="1.0",
            feature_names=CORE_TEMPORAL_FEATURE_NAMES,
            label_mapping={"target_classes": ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"]},
            model_metadata={"model_type": "DummyClassifier"},
            training_dataset_info={"dataset_version": "stub"},
            evaluation_metrics={"macro_f1": 0.5},
        ),
        models_dir=ml_dir,
    )

    # Constant POSSIBLE_SLEEP prediction from ML even while user is ALERT cleanly
    ml_calls: list[int] = []

    def _fake_predict(*_args: Any, **_kwargs: Any) -> MLPredictionResult:
        ml_calls.append(1)
        return MLPredictionResult(
            model_name="stub_ml_drowsy",
            predicted_label="POSSIBLE_SLEEP",
            probabilities={"ALERT": 0.0, "SLIGHTLY_DROWSY": 0.0, "HIGHLY_DROWSY": 1.0},
            max_probability=1.0,
            sufficient_data=True,
            reason="forced_stub",
            feature_schema_version="1.0",
        )

    monkeypatch.setattr(MLPredictor, "predict_from_window", _fake_predict)

    backend = _MockAudioBackend()
    schedule = [(t, "OPEN") for t in range(0, 3_000, 200)]  # RuleClassifier -> ALERT
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=AudioConfig(audio_enabled=True, warning_cooldown_ms=0, critical_cooldown_ms=0),
        audio_backend=backend,
        step_delay_s=0.01,
        ml_dir=ml_dir,
    )
    try:
        # Enable advisory ML explicitly while keeping RuleClassifier ALERT
        assert svc.get_settings_snapshot()["ml_enabled"] is False
        svc.update_settings(ml_enabled=True, ml_model_name="stub_ml_drowsy")
        svc.start()
        assert _wait_for_condition(lambda: not svc.is_streaming_active(), timeout_s=4.0)
        summary = svc.stop()
        assert summary is not None
        assert len(ml_calls) >= 1
        assert summary["state_durations_ms"].get(AlertnessState.ALERT.value, 0) > 0
        # ML predicting CRITICAL/HIGHLY_DROWSY MUST NEVER trigger audio alerts
        assert backend.play_sounds() == []
        assert svc.get_audio_status()["alert_state"] == AlertState.SILENT.value
    finally:
        svc.shutdown()


def test_speech_interface_honest_placeholder_and_optional_hook(tmp_path: Path) -> None:
    placeholder = UnavailableSpeechAnnouncer()
    assert placeholder.is_available() is False
    assert "No offline text-to-speech" in DEFAULT_SPEECH_UNAVAILABLE_REASON

    mock_tts = _MockSpeechAnnouncer(available=True)
    backend = _MockAudioBackend()
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 2_800, 200)]
    svc, _ = _build_service(
        tmp_path,
        schedule,
        audio_cfg=AudioConfig(
            audio_enabled=True,
            speech_enabled=True,
            warning_cooldown_ms=0,
            critical_cooldown_ms=0,
            critical_repeat_interval_ms=0,
        ),
        audio_backend=backend,
        loop_tail_forever=True,
        step_delay_s=0.015,
        speech_announcer=mock_tts,
    )
    try:
        assert svc.get_audio_status()["speech_available"] is True
        svc.start()
        assert _wait_for_condition(lambda: len(mock_tts.requests) >= 1, timeout_s=4.0)
        svc.stop()
        assert len(mock_tts.requests) >= 1
        assert any(req.alert_level in {"WARNING", "CRITICAL"} for req in mock_tts.requests)
        assert mock_tts.stop_calls >= 1
    finally:
        svc.shutdown()
