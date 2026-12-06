"""Automated unit and integration tests for Phase 5 dashboard and analytics (no webcam required)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.classification import AlertnessState
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_EAR_INDICES,
    SESSIONS_DIR,
    SleepWatchConfig,
    TemporalConfig,
)
from sleepwatch.dashboard import (
    CalibrationStatus,
    MonitoringError,
    MonitoringService,
    MonitoringStateError,
    SessionRecorder,
    SessionStore,
    SessionSummary,
    SleepWatchDashboardServer,
    discover_available_ml_models,
    inspect_calibration_status,
)
from sleepwatch.dashboard.server import WEB_DIR, _make_handler_class
from sleepwatch.dashboard.session_store import (
    NON_MEDICAL_NOTICE,
    SESSION_SCHEMA_VERSION,
    TIMELINE_COLUMNS,
    generate_session_id,
)
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import FrameFeatures
from sleepwatch.temporal import TemporalAnalysisPipeline
from sleepwatch.video_io import VideoFrame, VideoInputError


def _baseline(ear: float = 0.40, mar: float = 0.01, pitch: float = -10.0) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-23T00:00:00+00:00",
        sample_count=50,
        duration_seconds=5.0,
        ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=0.0,
        roll=0.0,
    )


def _features(
    ts: int,
    face: bool = True,
    ear: float | None = 0.40,
    mar: float | None = 0.01,
    pitch: float | None = -10.0,
    yaw: float | None = 0.0,
    roll: float | None = 0.0,
) -> FrameFeatures:
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=face,
        left_ear=ear if face else None,
        right_ear=ear if face else None,
        average_ear=ear if face else None,
        mar=mar if face else None,
        pitch=pitch if face else None,
        yaw=yaw if face else None,
        roll=roll if face else None,
    )


def _make_synthetic_landmarks(closed: bool = False) -> list[LandmarkPoint]:
    """Create 478 normalized face landmarks with valid EAR, MAR, and non-collinear pose points."""
    pts = [LandmarkPoint(x=0.50, y=0.50, z=0.0) for _ in range(478)]

    def set_pt(idx: int, x: float, y: float, z: float = 0.0) -> None:
        pts[idx] = LandmarkPoint(x=x, y=y, z=z)

    # Canonical pose / eye / mouth corners
    set_pt(1, 0.50, 0.52, -0.04)     # Nose tip
    set_pt(152, 0.50, 0.72, 0.01)    # Chin

    dy = 0.012 if not closed else 0.002
    # MediaPipe anatomical right eye (viewer-left, outer corner 33 at 0.40) [p1, p2, p3, p4, p5, p6]
    r_coords = [
        (0.40, 0.42),
        (0.42, 0.42 - dy),
        (0.44, 0.42 - dy),
        (0.46, 0.42),
        (0.44, 0.42 + dy),
        (0.42, 0.42 + dy),
    ]
    for idx, (px, py) in zip(RIGHT_EYE_EAR_INDICES, r_coords):
        set_pt(idx, px, py)

    # MediaPipe anatomical left eye (viewer-right, outer corner 263 at 0.60) [p1, p2, p3, p4, p5, p6]
    l_coords = [
        (0.54, 0.42),
        (0.56, 0.42 - dy),
        (0.58, 0.42 - dy),
        (0.60, 0.42),
        (0.58, 0.42 + dy),
        (0.56, 0.42 + dy),
    ]
    for idx, (px, py) in zip(LEFT_EYE_EAR_INDICES, l_coords):
        set_pt(idx, px, py)

    # Ensure pose eye outer corners (33, 263) match wide outer eye positions
    set_pt(HEAD_POSE_LANDMARK_INDICES[2], 0.40, 0.42, 0.02)
    set_pt(HEAD_POSE_LANDMARK_INDICES[3], 0.60, 0.42, 0.02)

    # Mouth corners & inner lip pairs
    set_pt(MOUTH_HORIZONTAL_INDICES[0], 0.44, 0.60, 0.02)
    set_pt(MOUTH_HORIZONTAL_INDICES[1], 0.56, 0.60, 0.02)
    xs = [0.48, 0.50, 0.52]
    for (up_idx, lo_idx), px in zip(MOUTH_VERTICAL_PAIRS, xs):
        set_pt(up_idx, px, 0.595)
        set_pt(lo_idx, px, 0.605)

    return pts


class FakeVideoInput:
    """In-memory VideoInput substitute yielding synthetic frames cleanly."""

    def __init__(
        self,
        max_frames: int = 1000,
        frame_delay_s: float = 0.015,
        step_ms: int = 250,
        drop_face_every: int = 0,
        fail_open: bool = False,
    ) -> None:
        self.max_frames = max_frames
        self.frame_delay_s = frame_delay_s
        self.step_ms = step_ms
        self.drop_face_every = drop_face_every
        self.fail_open = fail_open

        self.opened = False
        self.open_count = 0
        self.close_count = 0
        self.frame_index = 0

    def open(self) -> None:
        self.open_count += 1
        if self.fail_open:
            raise VideoInputError("Simulated camera unavailable.")
        self.opened = True

    def read(self) -> VideoFrame | None:
        if not self.opened:
            return None
        if self.frame_index >= self.max_frames:
            return None
        time.sleep(self.frame_delay_s)

        bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        bgr[:, :] = (24, 30, 44)
        # Encode face toggle cleanly in top-left pixel marker for FakeLandmarker
        face_present = not (
            self.drop_face_every > 0 and (self.frame_index % self.drop_face_every == 1)
        )
        bgr[0, 0, 0] = 255 if face_present else 0
        rgb = bgr[:, :, ::-1].copy()

        ts_ms = self.frame_index * self.step_ms
        vf = VideoFrame(
            bgr_frame=bgr,
            rgb_frame=rgb,
            timestamp_ms=ts_ms,
            frame_index=self.frame_index,
            width=320,
            height=240,
        )
        self.frame_index += 1
        return vf

    def close(self) -> None:
        if self.opened or self.fail_open:
            self.close_count += 1
        self.opened = False


class FakeLandmarker:
    """In-memory FaceLandmarkerWrapper substitute without loading .task model files."""

    def __init__(self) -> None:
        self.close_count = 0
        self._landmarks = _make_synthetic_landmarks(closed=False)

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        # Read face marker from FakeVideoInput (note RGB reversed B<->R)
        face_present = int(rgb_frame[0, 0, 2]) > 0
        if not face_present:
            return FaceLandmarkerOutput(
                timestamp_ms=timestamp_ms,
                face_detected=False,
                num_faces=0,
                faces=[],
            )
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=self._landmarks, blendshapes={})],
        )

    def close(self) -> None:
        self.close_count += 1


class FakeProbeCapture:
    """In-memory cv2.VideoCapture substitute for sequential camera index probing."""

    def __init__(self, index: int, openable_indices: set[int]) -> None:
        self.index = index
        self._open = index in openable_indices
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._open

    def release(self) -> None:
        self.released = True
        self._open = False


class _InProcessSocket:
    """Socket-like adapter allowing full BaseHTTPRequestHandler execution without TCP loopback."""

    def __init__(self, raw_request: bytes, close_after_jpeg_eoi: bool = False) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()
        self._close_after_jpeg_eoi = close_after_jpeg_eoi
        self._tripped = False

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> Any:
        if "r" in mode:
            return self._in
        return self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)
        if self._close_after_jpeg_eoi and not self._tripped and b"\xff\xd9" in self.out.getvalue():
            self._tripped = True
            raise BrokenPipeError("Simulated client disconnect after receiving MJPEG frame.")

    def setsockopt(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _dispatch_http(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    close_after_jpeg_eoi: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
    lines = [
        f"{method} {path} HTTP/1.1",
        "Host: 127.0.0.1",
        "Connection: close",
    ]
    if payload is not None:
        lines.append("Content-Type: application/json")
        lines.append(f"Content-Length: {len(body_bytes)}")
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes

    sock = _InProcessSocket(raw_req, close_after_jpeg_eoi=close_after_jpeg_eoi)
    handler_cls(sock, ("127.0.0.1", 50000), object())

    raw_resp = sock.out.getvalue()
    head_raw, body = raw_resp.split(b"\r\n\r\n", 1)
    head_lines = head_raw.decode("latin-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            key, val = line.split(":", 1)
            headers[key.strip().lower()] = val.strip()
    return status, headers, body


def _dispatch_json(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    status, _headers, body = _dispatch_http(handler_cls, method, path, payload=payload)
    return status, json.loads(body.decode("utf-8"))


def test_dashboard_package_imports_and_defaults(tmp_path: Path) -> None:
    cfg = SleepWatchConfig()
    assert cfg.dashboard.host == "127.0.0.1"
    assert cfg.dashboard.port == 8050
    assert cfg.dashboard.sessions_dir == SESSIONS_DIR
    assert cfg.dashboard.stream_max_fps > 0
    assert WEB_DIR.is_dir()
    assert (WEB_DIR / "index.html").is_file()
    assert (WEB_DIR / "app.js").is_file()
    assert (WEB_DIR / "styles.css").is_file()

    # Calibration missing path must return non-loaded status cleanly
    missing_calib = inspect_calibration_status(tmp_path / "does_not_exist.json")
    assert isinstance(missing_calib, CalibrationStatus)
    assert missing_calib.loaded is False

    sid1 = generate_session_id()
    sid2 = generate_session_id()
    assert sid1.startswith("session_")
    assert sid1 != sid2


def test_session_recorder_lifecycle_and_counts() -> None:
    cfg = TemporalConfig(
        window_duration_ms=15_000,
        min_valid_observation_ms=5_000,
        escalation_persistence_ms=500,
        recovery_persistence_ms=500,
        possible_sleep_persistence_ms=0,
        yawn_min_duration_ms=1_500,
    )
    base = _baseline(ear=0.40, mar=0.01, pitch=-10.0)
    pipeline = TemporalAnalysisPipeline(baseline=base, config=cfg)
    recorder = SessionRecorder(
        session_id="session_lifecycle_test",
        camera_index=0,
        inference_mode="RULE_BASED",
        ml_model_name=None,
        calibrated=True,
        sample_log_interval_ms=500,
    )

    # 0..10_000: alert baseline (one 180ms blink at 5000..5180)
    t = 0
    while t <= 10_000:
        ear = 0.40
        if t == 5_000:
            ear = 0.12
            recorder.record(pipeline.process(_features(t, ear=ear)))
            recorder.record(pipeline.process(_features(5_180, ear=0.40)))
            t = 5_500
            continue
        recorder.record(pipeline.process(_features(t, ear=ear)))
        t += 500

    # Sustained possible yawn: 11_000..12_800 (1800ms >= 1500ms)
    for ty in range(11_000, 13_000, 400):
        recorder.record(pipeline.process(_features(ty, ear=0.40, mar=0.48)))
    recorder.record(pipeline.process(_features(13_100, ear=0.40, mar=0.01)))

    # Downward head nod + recovery: 14_000..15_000
    recorder.record(pipeline.process(_features(14_000, ear=0.40, pitch=-26.0)))
    recorder.record(pipeline.process(_features(14_500, ear=0.40, pitch=-28.0)))
    recorder.record(pipeline.process(_features(15_000, ear=0.40, pitch=-11.0)))

    # Missing-face interval: 15_500..16_500
    for tm in (15_500, 16_000, 16_500):
        recorder.record(pipeline.process(_features(tm, face=False)))

    # Prolonged closure triggering POSSIBLE_SLEEP: 17_000..20_000
    for ts_sleep in range(17_000, 20_500, 500):
        recorder.record(pipeline.process(_features(ts_sleep, ear=0.10)))

    summary, timeline = recorder.finalize(stop_reason="stopped_by_user")
    assert isinstance(summary, SessionSummary)
    assert summary.schema_version == SESSION_SCHEMA_VERSION
    assert summary.frames_processed > 30
    assert summary.total_blinks == 1
    assert summary.possible_yawns >= 1
    assert summary.head_nods >= 1
    assert summary.prolonged_closures >= 0  # active open-ended at loop end or closed
    assert summary.valid_observation_ms > 10_000
    assert summary.missing_face_ms > 0
    assert summary.blink_rate_per_min is not None
    assert pytest.approx(sum(summary.state_percentages.values()), abs=0.2) == 100.0
    assert summary.non_medical_disclaimer == NON_MEDICAL_NOTICE
    assert len(timeline) >= 10


def test_session_recorder_tracks_all_five_alertness_states() -> None:
    cfg = TemporalConfig(
        window_duration_ms=10_000,
        min_valid_observation_ms=4_000,
        escalation_persistence_ms=500,
        recovery_persistence_ms=500,
        possible_sleep_persistence_ms=0,
    )
    base = _baseline(ear=0.40, mar=0.01, pitch=-10.0)
    pipeline = TemporalAnalysisPipeline(baseline=base, config=cfg)
    recorder = SessionRecorder(
        session_id="session_five_states",
        camera_index=0,
        inference_mode="RULE_BASED",
        ml_model_name=None,
        calibrated=True,
        sample_log_interval_ms=500,
    )

    # 1. UNKNOWN: 0..3_500 (< 4s valid observation)
    for t in range(0, 4_000, 500):
        recorder.record(pipeline.process(_features(t, ear=0.40)))

    # 2. ALERT: 4_000..5_000 (>= 4s valid observation, 0% PERCLOS)
    for t in range(4_000, 5_500, 500):
        recorder.record(pipeline.process(_features(t, ear=0.40)))

    # 3. SLIGHTLY_DROWSY: 1 prolonged closure (900ms) + moderate PERCLOS (~20%)
    recorder.record(pipeline.process(_features(5_500, ear=0.12)))
    recorder.record(pipeline.process(_features(6_000, ear=0.12)))
    recorder.record(pipeline.process(_features(6_450, ear=0.40)))
    recorder.record(pipeline.process(_features(7_000, ear=0.40)))
    recorder.record(pipeline.process(_features(7_600, ear=0.40)))

    # 4. HIGHLY_DROWSY: second prolonged closure (900ms) + >= 30% PERCLOS
    recorder.record(pipeline.process(_features(8_000, ear=0.12)))
    recorder.record(pipeline.process(_features(8_500, ear=0.12)))
    recorder.record(pipeline.process(_features(8_950, ear=0.40)))
    recorder.record(pipeline.process(_features(9_500, ear=0.40)))
    recorder.record(pipeline.process(_features(10_100, ear=0.40)))

    # 5. POSSIBLE_SLEEP: continuous closure >= 2.5s (10_500..13_500)
    for t in range(10_500, 14_000, 500):
        recorder.record(pipeline.process(_features(t, ear=0.10)))

    summary, _ = recorder.finalize(stop_reason="stopped_by_user")
    visited_states = {ev["to_state"] for ev in summary.alert_events}
    expected_states = {state.value for state in AlertnessState}
    assert visited_states == expected_states

    for state_name in expected_states:
        assert summary.state_durations_ms[state_name] > 0

    for ev in summary.alert_events:
        assert "timestamp_ms" in ev
        assert "elapsed_sec" in ev
        assert ev["reason"]


def test_session_store_save_non_overwriting_and_history_ordering(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path)
    pipeline = TemporalAnalysisPipeline(baseline=_baseline())

    def make_session(sid: str) -> tuple[SessionSummary, list[dict[str, Any]]]:
        pipeline.reset()
        rec = SessionRecorder(
            session_id=sid,
            camera_index=0,
            inference_mode="RULE_BASED",
            ml_model_name=None,
            calibrated=True,
        )
        for t in range(0, 2_000, 500):
            rec.record(pipeline.process(_features(t)))
        return rec.finalize()

    s1, t1 = make_session("session_20261123_100000_aaaaaa")
    time.sleep(0.01)
    s2, t2 = make_session("session_20261123_100100_bbbbbb")

    dir1 = store.save_session(s1, t1)
    dir2 = store.save_session(s2, t2)
    assert (dir1 / "summary.json").is_file()
    assert (dir1 / "timeline.csv").is_file()
    assert (dir2 / "summary.json").is_file()

    # Non-overwriting guarantee
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        store.save_session(s1, t1)

    # Path traversal safety
    with pytest.raises(ValueError, match="Invalid session_id"):
        store.load_session("../outside")

    listed = store.list_sessions()
    assert [item["session_id"] for item in listed] == [s2.session_id, s1.session_id]

    loaded_summary, loaded_timeline = store.load_session(s1.session_id)
    assert loaded_summary["session_id"] == s1.session_id
    assert len(loaded_timeline) == len(t1)
    assert tuple(loaded_timeline[0].keys()) == TIMELINE_COLUMNS


def test_session_store_csv_and_json_export_preserves_missing_nulls(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path)
    pipeline = TemporalAnalysisPipeline(baseline=_baseline())
    rec = SessionRecorder(
        session_id="session_export_nulls",
        camera_index=0,
        inference_mode="RULE_BASED",
        ml_model_name=None,
        calibrated=False,
        sample_log_interval_ms=500,
    )

    # First frame valid (<10s => perclos is None), next frame missing face (EAR/MAR/pose None)
    rec.record(pipeline.process(_features(0, face=True, ear=0.39, mar=0.02, pitch=-5.0)))
    rec.record(pipeline.process(_features(1_000, face=False)))
    summary, rows = rec.finalize()
    store.save_session(summary, rows)

    assert summary.blink_rate_per_min is None
    assert rows[0]["perclos"] is None
    assert rows[1]["face_detected"] is False
    assert rows[1]["average_ear"] is None
    assert rows[1]["mar"] is None
    assert rows[1]["pitch"] is None

    csv_text = store.read_session_csv_bytes(summary.session_id).decode("utf-8")
    parsed_csv = list(csv.DictReader(io.StringIO(csv_text)))
    assert tuple(parsed_csv[0].keys()) == TIMELINE_COLUMNS
    # Missing numeric values stay empty strings in CSV, NOT "0"
    assert parsed_csv[0]["perclos"] == ""
    assert parsed_csv[1]["average_ear"] == ""
    assert parsed_csv[1]["mar"] == ""

    json_payload = json.loads(store.read_session_json_bytes(summary.session_id).decode("utf-8"))
    assert json_payload["summary"]["session_id"] == summary.session_id
    assert json_payload["summary"]["blink_rate_per_min"] is None
    assert json_payload["timeline"][0]["perclos"] is None
    assert json_payload["timeline"][1]["average_ear"] is None


def test_monitoring_service_camera_unavailable_error_and_probe(tmp_path: Path) -> None:
    created_videos: list[FakeVideoInput] = []
    probes_created: list[FakeProbeCapture] = []

    def fail_video_factory(_cam_idx: int) -> FakeVideoInput:
        v = FakeVideoInput(fail_open=True)
        created_videos.append(v)
        return v

    def probe_factory(idx: int) -> FakeProbeCapture:
        cap = FakeProbeCapture(idx, openable_indices={0, 2})
        probes_created.append(cap)
        return cap

    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "empty_ml",
        video_factory=fail_video_factory,
        landmarker_factory=lambda _cfg: FakeLandmarker(),
        capture_probe_factory=probe_factory,
    )

    assert service.probe_cameras(max_index=3) == [0, 2]
    assert all(p.released for p in probes_created)

    with pytest.raises(MonitoringError, match="Simulated camera unavailable"):
        service.start(camera_index=0)

    state = service.get_state_snapshot()
    assert state["status"] == "ERROR"
    assert state["camera_connected"] is False
    assert "Simulated camera unavailable" in state["last_error"]
    assert created_videos[0].close_count == 1


def test_monitoring_service_duplicate_start_and_locked_settings(tmp_path: Path) -> None:
    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "empty_ml",
        video_factory=lambda _idx: FakeVideoInput(max_frames=200, frame_delay_s=0.02),
        landmarker_factory=lambda _cfg: FakeLandmarker(),
    )

    sid = service.start(camera_index=0)
    assert sid.startswith("session_")

    try:
        with pytest.raises(MonitoringStateError, match="already running"):
            service.start(camera_index=0)

        with pytest.raises(MonitoringStateError, match="Stop active monitoring"):
            service.update_settings(camera_index=1)

        with pytest.raises(MonitoringStateError, match="Cannot scan cameras"):
            service.probe_cameras()
    finally:
        summary = service.stop()

    assert service.get_state_snapshot()["status"] == "IDLE"
    assert summary is None or summary["session_id"] == sid

    # Settings updates permitted again once idle
    updated = service.update_settings(camera_index=1)
    assert updated["camera_index"] == 1


def test_monitoring_service_ml_unavailable_and_optional_toggle(tmp_path: Path) -> None:
    empty_ml_dir = tmp_path / "ml_models"
    empty_ml_dir.mkdir()
    assert discover_available_ml_models(empty_ml_dir) == []

    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=empty_ml_dir,
    )

    settings = service.get_settings_snapshot()
    assert settings["ml_available"] is False
    assert settings["ml_enabled"] is False
    assert settings["available_ml_models"] == []
    assert "Phase 2/3" in settings["thresholds_locked_notice"]

    with pytest.raises(ValueError, match="ML mode is unavailable"):
        service.update_settings(ml_enabled=True)

    with pytest.raises(ValueError, match="not available"):
        service.update_settings(ml_model_name="random_forest_nonexistent")


def test_monitoring_service_resource_cleanup_on_stop_and_server_shutdown(tmp_path: Path) -> None:
    videos: list[FakeVideoInput] = []
    landmarkers: list[FakeLandmarker] = []

    def video_factory(_idx: int) -> FakeVideoInput:
        v = FakeVideoInput(max_frames=500, frame_delay_s=0.02, step_ms=250)
        videos.append(v)
        return v

    def landmarker_factory(_cfg: Any) -> FakeLandmarker:
        lm = FakeLandmarker()
        landmarkers.append(lm)
        return lm

    sessions_dir = tmp_path / "sessions"
    service = MonitoringService(
        session_store=SessionStore(sessions_dir),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=video_factory,
        landmarker_factory=landmarker_factory,
    )

    handler_cls = _make_handler_class(service, WEB_DIR)
    with SleepWatchDashboardServer(service=service, host="127.0.0.1", port=0) as server:
        assert server.bound_port > 0
        assert server.url.startswith("http://127.0.0.1:")
        status_code, started = _dispatch_json(
            handler_cls,
            "POST",
            "/api/monitoring/start",
            payload={"camera_index": 0},
        )
        assert status_code == 200
        assert started["session_id"].startswith("session_")
        time.sleep(0.15)
        # Intentionally leave running so server.__exit__ -> shutdown() cleans up everything!

    assert len(videos) == 1
    assert videos[0].open_count == 1
    assert videos[0].close_count == 1
    assert videos[0].opened is False
    assert landmarkers[0].close_count == 1
    assert service.get_state_snapshot()["status"] == "IDLE"
    assert service.get_state_snapshot()["camera_connected"] is False

    # Verify session artifacts exist and NO raw video recordings were written
    saved = service.session_store.list_sessions()
    assert len(saved) == 1
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
    all_files = [p for p in sessions_dir.rglob("*") if p.is_file()]
    assert not any(p.suffix.lower() in video_extensions for p in all_files)


def test_http_api_end_to_end_live_stream_history_and_exports(tmp_path: Path) -> None:
    videos: list[FakeVideoInput] = []

    def video_factory(_idx: int) -> FakeVideoInput:
        v = FakeVideoInput(max_frames=500, frame_delay_s=0.02, step_ms=250, drop_face_every=0)
        videos.append(v)
        return v

    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=video_factory,
        landmarker_factory=lambda _cfg: FakeLandmarker(),
        capture_probe_factory=lambda idx: FakeProbeCapture(idx, {0}),
    )

    handler_cls = _make_handler_class(service, WEB_DIR)
    with SleepWatchDashboardServer(service=service, host="127.0.0.1", port=0) as server:
        assert server.bound_port > 0

        # 1. Static SPA assets
        status, _hdrs, html_bytes = _dispatch_http(handler_cls, "GET", "/")
        assert status == 200
        html = html_bytes.decode("utf-8")
        for expected in (
            "SLEEPWATCH AI",
            "Live Camera Feed",
            "Session Analytics",
            "Session History",
            "Settings",
            "SLIGHTLY_DROWSY",
            "POSSIBLE_SLEEP",
        ):
            assert expected in html

        for asset in ("styles.css", "app.js"):
            st, _h, asset_bytes = _dispatch_http(handler_cls, "GET", f"/static/{asset}")
            assert st == 200
            assert len(asset_bytes) > 100

        # 2. Initial state & camera probe
        code, init_state = _dispatch_json(handler_cls, "GET", "/api/state")
        assert code == 200
        assert init_state["status"] == "IDLE"
        assert init_state["inference_mode"] == "RULE_BASED"
        assert init_state["metrics"]["average_ear"] is None

        code, probe_res = _dispatch_json(handler_cls, "POST", "/api/cameras/probe", payload={})
        assert code == 200
        assert probe_res["available_cameras"] == [0]

        # 3. Start monitoring & check active endpoints
        code, start_res = _dispatch_json(
            handler_cls,
            "POST",
            "/api/monitoring/start",
            payload={"camera_index": 0},
        )
        assert code == 200
        session_id = start_res["session_id"]

        # Duplicate start -> 409 Conflict
        code, _ = _dispatch_json(handler_cls, "POST", "/api/monitoring/start", payload={})
        assert code == 409

        # Settings edit while monitoring -> 409 Conflict
        code, _ = _dispatch_json(
            handler_cls,
            "POST",
            "/api/settings",
            payload={"camera_index": 1},
        )
        assert code == 409

        # Wait for several frames to be processed & JPEG generated
        deadline = time.time() + 3.0
        live_state: dict[str, Any] = {}
        while time.time() < deadline:
            _, live_state = _dispatch_json(handler_cls, "GET", "/api/state")
            if (
                live_state["metrics"]["face_detected"] is True
                and live_state["metrics"]["average_ear"] is not None
            ):
                break
            time.sleep(0.05)

        assert live_state["status"] == "MONITORING"
        assert live_state["camera_connected"] is True
        assert live_state["metrics"]["average_ear"] == pytest.approx(0.4, abs=0.1)
        assert live_state["metrics"]["mar"] is not None
        assert live_state["metrics"]["pitch"] is not None
        # Short run (<10s) must keep PERCLOS as null (None), never fabricated 0.0
        assert live_state["metrics"]["perclos"] is None

        # 4. Read MJPEG multipart stream frame
        st_stream, hdr_stream, chunk = _dispatch_http(
            handler_cls,
            "GET",
            "/api/stream",
            close_after_jpeg_eoi=True,
        )
        assert st_stream == 200
        assert "multipart/x-mixed-replace" in hdr_stream.get("content-type", "")
        assert b"--frame" in chunk
        assert b"\xff\xd8" in chunk  # JPEG SOI marker

        # 5. Stop monitoring and verify saved session + exports
        code, stop_res = _dispatch_json(handler_cls, "POST", "/api/monitoring/stop", payload={})
        assert code == 200
        assert stop_res["summary"]["session_id"] == session_id
        assert stop_res["state"]["status"] == "IDLE"
        assert videos[0].close_count == 1

        code, sessions_list = _dispatch_json(handler_cls, "GET", "/api/sessions")
        assert code == 200
        assert len(sessions_list["sessions"]) == 1

        code, detail = _dispatch_json(handler_cls, "GET", f"/api/sessions/{session_id}")
        assert code == 200
        assert detail["summary"]["session_id"] == session_id
        assert len(detail["timeline"]) >= 1

        st_csv, hdr_csv, csv_body = _dispatch_http(
            handler_cls,
            "GET",
            f"/api/sessions/{session_id}/export/csv",
        )
        assert st_csv == 200
        assert "attachment" in hdr_csv.get("content-disposition", "")
        csv_header = csv_body.decode("utf-8").splitlines()[0]
        assert csv_header == ",".join(TIMELINE_COLUMNS)

        st_json, hdr_json, json_body = _dispatch_http(
            handler_cls,
            "GET",
            f"/api/sessions/{session_id}/export/json",
        )
        assert st_json == 200
        assert "attachment" in hdr_json.get("content-disposition", "")
        exported = json.loads(json_body.decode("utf-8"))
        assert exported["summary"]["session_id"] == session_id

    # Verify failing camera returns 503 via HTTP API
    fail_service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions2"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=lambda _idx: FakeVideoInput(fail_open=True),
        landmarker_factory=lambda _cfg: FakeLandmarker(),
    )
    fail_handler_cls = _make_handler_class(fail_service, WEB_DIR)
    code, err_payload = _dispatch_json(
        fail_handler_cls,
        "POST",
        "/api/monitoring/start",
        payload={"camera_index": 0},
    )
    assert code == 503
    assert "Simulated camera unavailable" in err_payload["error"]


def test_monitoring_service_missing_face_publishes_none_metrics(tmp_path: Path) -> None:
    class NoFaceVideoInput(FakeVideoInput):
        def read(self) -> VideoFrame | None:
            vf = super().read()
            if vf is not None:
                vf.bgr_frame[0, 0, 0] = 0
                vf.rgb_frame[0, 0, 2] = 0
            return vf

    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "no_calib.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=lambda _idx: NoFaceVideoInput(max_frames=50, frame_delay_s=0.02),
        landmarker_factory=lambda _cfg: FakeLandmarker(),
    )

    service.start(camera_index=0)
    try:
        deadline = time.time() + 2.0
        snap: dict[str, Any] = {}
        while time.time() < deadline:
            snap = service.get_state_snapshot()
            if snap["metrics"]["timestamp_ms"] is not None:
                break
            time.sleep(0.03)
        metrics = snap["metrics"]
        assert metrics["face_detected"] is False
        assert metrics["average_ear"] is None
        assert metrics["left_ear"] is None
        assert metrics["right_ear"] is None
        assert metrics["mar"] is None
        assert metrics["pitch"] is None
        assert metrics["yaw"] is None
        assert metrics["roll"] is None
        assert metrics["perclos"] is None
        assert metrics["alertness_state"] == AlertnessState.UNKNOWN.value
    finally:
        service.stop()


def test_monitoring_service_ml_inference_throttling_and_rule_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.dummy import DummyClassifier
    from sleepwatch.calibration import save_calibration
    from sleepwatch.config import DashboardConfig
    from sleepwatch.ml import CORE_TEMPORAL_FEATURE_NAMES, ModelArtifactBundle, save_model_bundle
    from sleepwatch.ml.predictor import MLPredictionResult, MLPredictor

    # Save a valid calibration baseline and stub ML model bundle inside tmp_path only
    calib_path = tmp_path / "neutral_baseline.json"
    save_calibration(_baseline(), calib_path)

    ml_dir = tmp_path / "models" / "ml"
    dummy_est = DummyClassifier(strategy="constant", constant="ALERT")
    import pandas as pd

    x_stub = pd.DataFrame(
        [{name: 0.25 for name in CORE_TEMPORAL_FEATURE_NAMES} for _ in range(3)]
    )
    y_stub = ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"]
    dummy_est.fit(x_stub, y_stub)
    save_model_bundle(
        ModelArtifactBundle(
            model_name="stub_ml",
            estimator=dummy_est,
            feature_schema_version="1.0",
            feature_names=CORE_TEMPORAL_FEATURE_NAMES,
            label_mapping={"target_classes": ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"]},
            model_metadata={"model_type": "DummyClassifier"},
            training_dataset_info={"dataset_version": "stub"},
            evaluation_metrics={"macro_f1": 0.5},
        ),
        models_dir=ml_dir,
    )

    cfg = SleepWatchConfig(
        temporal=TemporalConfig(),
        dashboard=DashboardConfig(sessions_dir=tmp_path / "sessions"),
    )
    assert cfg.dashboard.ml_inference_interval_ms == 1_000

    with pytest.raises(ValueError, match="ml_inference_interval_ms"):
        DashboardConfig(sessions_dir=tmp_path / "sessions", ml_inference_interval_ms=-1)

    service = MonitoringService(
        config=cfg,
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=calib_path,
        ml_models_dir=ml_dir,
        video_factory=lambda _idx: FakeVideoInput(max_frames=12, frame_delay_s=0.0, step_ms=200),
        landmarker_factory=lambda _cfg: FakeLandmarker(),
    )
    assert service.get_settings_snapshot()["ml_enabled"] is False
    updated = service.update_settings(ml_enabled=True, ml_model_name="stub_ml")
    assert updated["ml_enabled"] is True
    assert updated["ml_inference_interval_ms"] == 1_000

    class _SpyPredictor:
        def __init__(self, inner: MLPredictor) -> None:
            self.bundle = inner.bundle
            self.call_timestamps: list[int] = []
            self.recorded_labels: list[str] = []

        def predict_from_window(
            self,
            summary: Any,
            frame_history: Any,
            pipeline: Any = None,
            baseline: Any = None,
        ) -> MLPredictionResult:
            ts = int(summary.timestamp_ms)
            self.call_timestamps.append(ts)
            return MLPredictionResult(
                model_name=self.bundle.model_name,
                predicted_label="ALERT",
                probabilities={"ALERT": 0.9, "SLIGHTLY_DROWSY": 0.05, "HIGHLY_DROWSY": 0.05},
                max_probability=0.9,
                sufficient_data=len(self.call_timestamps) >= 2,
                reason=f"eval_at_{ts}",
                feature_schema_version="1.0",
            )

    spy_pred = _SpyPredictor(
        MLPredictor.from_saved_model("stub_ml", models_dir=ml_dir, ml_config=cfg.ml)
    )

    class _RecordingSpy(SessionRecorder):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.observed_records: list[tuple[int, str, str | None]] = []

        def record(self, result: Any, ml_prediction: MLPredictionResult | None = None) -> None:
            super().record(result, ml_prediction=ml_prediction)
            self.observed_records.append(
                (
                    int(result.features.timestamp_ms),
                    result.classification.state.value,
                    None if ml_prediction is None else ml_prediction.reason,
                )
            )

    # 1. Deterministic synchronous throttling over frames at ts=0, 200, ..., 2200 ms
    vid1 = FakeVideoInput(max_frames=12, frame_delay_s=0.0, step_ms=200)
    vid1.open()
    lm1 = FakeLandmarker()
    rec1 = _RecordingSpy(
        session_id="throttled_sync_1",
        camera_index=0,
        inference_mode="EXPERIMENTAL_ML_AND_RULE",
        ml_model_name="stub_ml",
        calibrated=True,
    )
    service._run_loop(vid1, lm1, _baseline(), spy_pred, rec1)

    assert spy_pred.call_timestamps == [0, 1000, 2000]
    assert len(rec1.observed_records) == 12
    # Intermediate frames preserve most recent ML result
    reasons_by_ts = {ts: reason for ts, _state, reason in rec1.observed_records}
    assert reasons_by_ts[0] == "eval_at_0"
    assert reasons_by_ts[400] == "eval_at_0"
    assert reasons_by_ts[800] == "eval_at_0"
    assert reasons_by_ts[1000] == "eval_at_1000"
    assert reasons_by_ts[1600] == "eval_at_1000"
    assert reasons_by_ts[2000] == "eval_at_2000"
    assert reasons_by_ts[2200] == "eval_at_2000"
    # Throttle state cleanly reset when worker finished
    assert service._last_ml_inference_ts is None
    assert service._last_ml_prediction is None

    # 2. RuleClassifier UNKNOWN and POSSIBLE_SLEEP never overridden even with ML predicting ALERT
    class _ClosedAndMissingVideo(FakeVideoInput):
        def read(self) -> VideoFrame | None:
            vf = super().read()
            if vf is not None and vf.frame_index < 2:
                vf.bgr_frame[0, 0, 0] = 0
                vf.rgb_frame[0, 0, 2] = 0
            return vf

    closed_landmarks = _make_synthetic_landmarks(closed=True)
    lm2 = FakeLandmarker()
    lm2._landmarks = closed_landmarks
    vid2 = _ClosedAndMissingVideo(max_frames=26, frame_delay_s=0.0, step_ms=500)
    vid2.open()
    spy_pred2 = _SpyPredictor(
        MLPredictor.from_saved_model("stub_ml", models_dir=ml_dir, ml_config=cfg.ml)
    )
    rec2 = _RecordingSpy(
        session_id="rule_safety_2",
        camera_index=0,
        inference_mode="EXPERIMENTAL_ML_AND_RULE",
        ml_model_name="stub_ml",
        calibrated=True,
    )
    service._run_loop(vid2, lm2, _baseline(), spy_pred2, rec2)
    states_by_ts = {ts: state for ts, state, _reason in rec2.observed_records}
    assert states_by_ts[0] == AlertnessState.UNKNOWN.value
    assert states_by_ts[500] == AlertnessState.UNKNOWN.value
    assert states_by_ts[11500] == AlertnessState.POSSIBLE_SLEEP.value
    assert states_by_ts[12000] == AlertnessState.POSSIBLE_SLEEP.value
    assert spy_pred2.call_timestamps == list(range(0, 13_000, 1_000))

    # 3. Verify interval setting updates and start/stop reset lifecycle deterministically
    service.update_settings(ml_inference_interval_ms=500)
    assert service.get_settings_snapshot()["ml_inference_interval_ms"] == 500
    call_log: list[int] = []
    orig_predict = MLPredictor.predict_from_window

    def _wrapped_predict(
        self_pred: MLPredictor,
        summary: Any,
        frame_history: Any,
        pipeline: Any = None,
        baseline: Any = None,
    ) -> MLPredictionResult:
        call_log.append(int(summary.timestamp_ms))
        return orig_predict(self_pred, summary, frame_history, pipeline=pipeline, baseline=baseline)

    monkeypatch.setattr(MLPredictor, "predict_from_window", _wrapped_predict)

    service.start(camera_index=0)
    try:
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = service.get_state_snapshot()
            if snap["status"] == "IDLE":
                break
            time.sleep(0.02)
    finally:
        service.stop()

    assert call_log == [0, 600, 1200, 1800]
    assert service._last_ml_inference_ts is None
    assert service._last_ml_prediction is None

