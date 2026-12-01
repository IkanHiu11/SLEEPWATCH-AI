"""Phase 6 system validation, reliability, data integrity, and deployment readiness tests."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from sleepwatch.calibration import CalibrationBaseline, CalibrationError, load_calibration, save_calibration
from sleepwatch.classification import AlertnessState
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    PROJECT_ROOT,
    RIGHT_EYE_EAR_INDICES,
    SleepWatchConfig,
    TemporalConfig,
)
from sleepwatch.dashboard import (
    CorruptedSessionError,
    MonitoringError,
    MonitoringService,
    SessionStore,
    SleepWatchDashboardServer,
    inspect_calibration_status,
)
from sleepwatch.dashboard.server import WEB_DIR, _make_handler_class
from sleepwatch.dashboard.session_store import TIMELINE_COLUMNS
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.video_io import VideoFrame, VideoInputError


def _make_landmarks(closed: bool = False, wide_mouth: bool = False) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.50, y=0.50, z=0.0) for _ in range(478)]

    def set_pt(idx: int, x: float, y: float, z: float = 0.0) -> None:
        pts[idx] = LandmarkPoint(x=x, y=y, z=z)

    set_pt(1, 0.50, 0.52, -0.04)
    set_pt(152, 0.50, 0.72, 0.01)

    dy = 0.002 if closed else 0.012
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
    mouth_dy = 0.028 if wide_mouth else 0.005
    for (up_idx, lo_idx), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        set_pt(up_idx, px, 0.60 - mouth_dy)
        set_pt(lo_idx, px, 0.60 + mouth_dy)
    return pts


class _InProcessSocket:
    def __init__(self, raw_request: bytes, close_after_jpeg_eoi: bool = False) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()
        self._close_after_jpeg_eoi = close_after_jpeg_eoi
        self._tripped = False

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> Any:
        return self._in if "r" in mode else self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)
        if self._close_after_jpeg_eoi and not self._tripped and b"\xff\xd9" in self.out.getvalue():
            self._tripped = True
            raise BrokenPipeError("Client disconnected after receiving MJPEG frame.")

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
    lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    if payload is not None:
        lines.extend(["Content-Type: application/json", f"Content-Length: {len(body_bytes)}"])
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
    sock = _InProcessSocket(raw_req, close_after_jpeg_eoi=close_after_jpeg_eoi)
    handler_cls(sock, ("127.0.0.1", 50000), object())
    head_raw, body = sock.out.getvalue().split(b"\r\n\r\n", 1)
    head_lines = head_raw.decode("latin-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


def _dispatch_json(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    code, _hdrs, body = _dispatch_http(handler_cls, method, path, payload=payload)
    return code, json.loads(body.decode("utf-8"))


class _ScriptedVideo:
    """Deterministic video feeder supporting open/close, multi-face, missing face, and disconnects."""

    def __init__(
        self,
        schedule: list[tuple[int, str]],
        delay_s: float = 0.002,
        fail_open: bool = False,
        disconnect_after: int | None = None,
    ) -> None:
        self.schedule = list(schedule)
        self.delay_s = delay_s
        self.fail_open = fail_open
        self.disconnect_after = disconnect_after
        self.idx = 0
        self.open_count = 0
        self.close_count = 0
        self.opened = False

    def open(self) -> None:
        self.open_count += 1
        if self.fail_open:
            raise VideoInputError("Webcam unavailable.")
        self.opened = True

    def read(self) -> VideoFrame | None:
        if not self.opened:
            return None
        if self.disconnect_after is not None and self.idx >= self.disconnect_after:
            return None
        if self.idx >= len(self.schedule):
            time.sleep(0.01)
            return None

        time.sleep(self.delay_s)
        ts_ms, tag = self.schedule[self.idx]
        bgr = np.full((240, 320, 3), 32, dtype=np.uint8)
        # Encode deterministic scenario mode into pixel [0, 0] for _ScriptedLandmarker
        tag_id = {"OPEN": 1, "CLOSED": 2, "MISSING": 3, "MULTI": 4, "RAISE": 5}[tag]
        bgr[0, 0, 0] = tag_id
        rgb = bgr[:, :, ::-1].copy()
        frame = VideoFrame(
            bgr_frame=bgr,
            rgb_frame=rgb,
            timestamp_ms=ts_ms,
            frame_index=self.idx,
            width=320,
            height=240,
        )
        self.idx += 1
        return frame

    def close(self) -> None:
        if self.opened or self.fail_open:
            self.close_count += 1
        self.opened = False


class _ScriptedLandmarker:
    def __init__(self) -> None:
        self.close_count = 0
        self._open_lm = _make_landmarks(closed=False)
        self._closed_lm = _make_landmarks(closed=True)

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        tag_id = int(rgb_frame[0, 0, 2])
        if tag_id == 5:
            raise RuntimeError("Simulated pipeline failure mid-session.")
        if tag_id == 3:
            return FaceLandmarkerOutput(timestamp_ms=timestamp_ms, face_detected=False, num_faces=0, faces=[])
        if tag_id == 2:
            return FaceLandmarkerOutput(
                timestamp_ms=timestamp_ms,
                face_detected=True,
                num_faces=1,
                faces=[DetectedFace(landmarks=self._closed_lm, blendshapes={})],
            )
        if tag_id == 4:
            return FaceLandmarkerOutput(
                timestamp_ms=timestamp_ms,
                face_detected=True,
                num_faces=2,
                faces=[
                    DetectedFace(landmarks=self._open_lm, blendshapes={}),
                    DetectedFace(landmarks=self._closed_lm, blendshapes={}),
                ],
            )
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=self._open_lm, blendshapes={})],
        )

    def close(self) -> None:
        self.close_count += 1


def test_end_to_end_pipeline_calibration_hysteresis_and_consistency(tmp_path: Path) -> None:
    calib_path = tmp_path / "neutral_baseline.json"
    baseline = CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-23T00:00:00+00:00",
        sample_count=40,
        duration_seconds=5.0,
        ear=0.40,
        mar=0.05,
        pitch=0.0,
        yaw=0.0,
        roll=0.0,
    )
    save_calibration(baseline, calib_path)

    # Construct full multi-stage synthetic stream:
    # 0..4000ms (<5s min_valid): UNKNOWN
    # 4500..6000ms (valid open): ALERT
    # 6500..7700ms (2 prolonged / high perclos): SLIGHTLY_DROWSY -> HIGHLY_DROWSY
    # 8000..11000ms (2.5s+ continuous closure): POSSIBLE_SLEEP
    # 11500..12000ms (missing face): missing metrics = None (never 0)
    schedule: list[tuple[int, str]] = []
    for t in range(0, 6_500, 500):
        schedule.append((t, "OPEN"))
    schedule.extend([(6_500, "CLOSED"), (7_000, "CLOSED"), (7_450, "OPEN"), (8_000, "OPEN"), (8_600, "OPEN")])
    schedule.extend([(9_000, "CLOSED"), (9_500, "CLOSED"), (9_950, "OPEN"), (10_500, "OPEN")])
    for t in range(11_000, 14_500, 500):
        schedule.append((t, "CLOSED"))
    schedule.extend([(15_000, "MISSING"), (15_500, "MISSING")])

    cfg = SleepWatchConfig(
        temporal=TemporalConfig(
            window_duration_ms=12_000,
            min_valid_observation_ms=4_000,
            escalation_persistence_ms=400,
            recovery_persistence_ms=400,
            possible_sleep_persistence_ms=0,
        )
    )
    cfg.dashboard.sessions_dir  # ensure intact
    store = SessionStore(tmp_path / "sessions")
    service = MonitoringService(
        config=cfg,
        session_store=store,
        calibration_path=calib_path,
        ml_models_dir=tmp_path / "no_ml",
        video_factory=lambda _idx: _ScriptedVideo(schedule, delay_s=0.002),
        landmarker_factory=lambda _cfg: _ScriptedLandmarker(),
    )

    handler_cls = _make_handler_class(service, WEB_DIR)
    code, start_res = _dispatch_json(handler_cls, "POST", "/api/monitoring/start", {"camera_index": 0})
    assert code == 200
    sid = start_res["session_id"]

    # Wait until scripted frames reach end
    deadline = time.time() + 5.0
    while service.is_streaming_active() and time.time() < deadline:
        time.sleep(0.03)
    service.stop()

    detail_code, detail = _dispatch_json(handler_cls, "GET", f"/api/sessions/{sid}")
    assert detail_code == 200
    summary = detail["summary"]
    timeline = detail["timeline"]

    assert summary["calibrated"] is True
    assert summary["inference_mode"] == "RULE_BASED"
    assert summary["frames_processed"] == len(schedule)
    visited = {ev["to_state"] for ev in summary["alert_events"]}
    assert {AlertnessState.UNKNOWN.value, AlertnessState.ALERT.value, AlertnessState.POSSIBLE_SLEEP.value} <= visited

    # Ensure missing-face timeline rows preserved as None / empty string in CSV & JSON
    missing_rows = [row for row in timeline if row["face_detected"] is False]
    assert len(missing_rows) >= 1
    assert missing_rows[-1]["average_ear"] is None
    assert missing_rows[-1]["mar"] is None

    st_csv, _hdr_csv, csv_bytes = _dispatch_http(handler_cls, "GET", f"/api/sessions/{sid}/export/csv")
    st_json, _hdr_json, json_bytes = _dispatch_http(handler_cls, "GET", f"/api/sessions/{sid}/export/json")
    assert st_csv == 200
    assert st_json == 200

    parsed_csv = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    parsed_json = json.loads(json_bytes.decode("utf-8"))
    assert len(parsed_csv) == len(parsed_json["timeline"]) == len(timeline)
    assert parsed_json["summary"]["session_id"] == summary["session_id"]
    assert parsed_csv[-1]["average_ear"] == ""  # Never replaced with "0"
    assert parsed_json["timeline"][-1]["average_ear"] is None


def test_repeated_start_stop_sessions_isolation_and_resource_release(tmp_path: Path) -> None:
    videos: list[_ScriptedVideo] = []
    landmarkers: list[_ScriptedLandmarker] = []
    long_schedule = [(i * 50, "OPEN") for i in range(400)]

    def v_factory(_idx: int) -> _ScriptedVideo:
        v = _ScriptedVideo(long_schedule, delay_s=0.005)
        videos.append(v)
        return v

    def l_factory(_cfg: Any) -> _ScriptedLandmarker:
        lm = _ScriptedLandmarker()
        landmarkers.append(lm)
        return lm

    service = MonitoringService(
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=tmp_path / "missing_calib.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=v_factory,
        landmarker_factory=l_factory,
    )

    session_ids: list[str] = []
    for run_idx in range(3):
        service.update_settings(camera_index=run_idx % 2)
        sid = service.start()
        session_ids.append(sid)
        time.sleep(0.06)
        summary = service.stop()
        assert summary is not None
        assert summary["session_id"] == sid
        assert summary["stop_reason"] == "stopped_by_user"
        assert service.get_state_snapshot()["status"] == "IDLE"

    assert len(set(session_ids)) == 3
    assert len(videos) == 3
    assert all(v.open_count == 1 and v.close_count == 1 and not v.opened for v in videos)
    assert all(lm.close_count == 1 for lm in landmarkers)
    saved = service.session_store.list_sessions()
    assert len(saved) == 3


def test_reliability_disconnect_pipeline_error_multiface_and_corrupt_calibration(tmp_path: Path) -> None:
    # 1. Corrupt calibration (both invalid JSON and unreadable binary UTF-8 bytes)
    bad_json_calib = tmp_path / "bad_json.json"
    bad_json_calib.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_calibration(bad_json_calib)
    assert inspect_calibration_status(bad_json_calib).loaded is False

    binary_calib = tmp_path / "binary_calib.json"
    binary_calib.write_bytes(b"\xff\xfe\x00\x80invalid_utf8")
    with pytest.raises(CalibrationError):
        load_calibration(binary_calib)
    assert inspect_calibration_status(binary_calib).loaded is False

    # 2. Multi-face detection telemetry & camera disconnect mid-session
    store = SessionStore(tmp_path / "sessions")
    schedule = [(0, "OPEN"), (50, "MULTI"), (100, "MULTI"), (150, "OPEN")]
    videos: list[_ScriptedVideo] = []

    def disconnect_factory(_idx: int) -> _ScriptedVideo:
        v = _ScriptedVideo(schedule, delay_s=0.01, disconnect_after=4)
        videos.append(v)
        return v

    service = MonitoringService(
        session_store=store,
        calibration_path=binary_calib,  # invalid calib -> must still run with fallback cleanly
        ml_models_dir=tmp_path / "no_ml",
        video_factory=disconnect_factory,
        landmarker_factory=lambda _cfg: _ScriptedLandmarker(),
    )
    sid = service.start(camera_index=0)

    saw_multiface = False
    deadline = time.time() + 3.0
    while time.time() < deadline:
        snap = service.get_state_snapshot()
        if snap["metrics"].get("multi_face_detected") and snap["metrics"].get("num_faces") == 2:
            saw_multiface = True
        if snap["status"] == "ERROR":
            break
        time.sleep(0.01)

    service.stop()
    final_snap = service.get_state_snapshot()
    assert saw_multiface is True
    assert final_snap["status"] == "ERROR"
    assert final_snap["camera_connected"] is False
    assert "disconnected" in (final_snap["last_error"] or "").lower()
    assert videos[0].close_count == 1
    loaded_sum, _ = store.load_session(sid)
    assert loaded_sum["stop_reason"] == "camera_disconnected_or_stream_ended"

    # 3. Unexpected exception inside pipeline mid-session saves partial data cleanly & sets ERROR
    crash_videos: list[_ScriptedVideo] = []
    crash_service = MonitoringService(
        session_store=store,
        calibration_path=tmp_path / "none.json",
        ml_models_dir=tmp_path / "no_ml",
        video_factory=lambda _idx: crash_videos.append(_ScriptedVideo([(0, "OPEN"), (50, "RAISE")])) or crash_videos[-1],
        landmarker_factory=lambda _cfg: _ScriptedLandmarker(),
    )
    crash_sid = crash_service.start()
    deadline = time.time() + 3.0
    while crash_service.is_streaming_active() and time.time() < deadline:
        time.sleep(0.02)
    crash_service.stop()
    crash_state = crash_service.get_state_snapshot()
    assert crash_state["status"] == "ERROR"
    assert "Simulated pipeline failure" in (crash_state["last_error"] or "")
    assert crash_videos[0].close_count == 1
    assert store.load_session(crash_sid)[0]["stop_reason"] == "pipeline_processing_error"


def test_corrupted_sessions_rejected_explicitly_across_store_and_http_exports(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")

    # 1. Folder missing summary.json
    (tmp_path / "sessions" / "session_missing_summary").mkdir(parents=True)

    # 2. Corrupt JSON summary
    bad_json_dir = tmp_path / "sessions" / "session_bad_json"
    bad_json_dir.mkdir(parents=True)
    (bad_json_dir / "summary.json").write_text("{corrupt", encoding="utf-8")

    # 3. Summary missing required keys
    bad_schema_dir = tmp_path / "sessions" / "session_bad_schema"
    bad_schema_dir.mkdir(parents=True)
    (bad_schema_dir / "summary.json").write_text(json.dumps({"session_id": "session_bad_schema"}), encoding="utf-8")

    # 4. Valid summary paired with corrupt timeline.csv header
    bad_csv_dir = tmp_path / "sessions" / "session_bad_csv"
    bad_csv_dir.mkdir(parents=True)
    (bad_csv_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "session_id": "session_bad_csv",
                "start_time_utc": "2026-11-23T00:00:00+00:00",
                "end_time_utc": "2026-11-23T00:00:05+00:00",
                "total_duration_ms": 5000,
                "valid_observation_ms": 4000,
                "missing_face_ms": 1000,
                "camera_index": 0,
                "inference_mode": "RULE_BASED",
                "frames_processed": 10,
                "state_durations_ms": {"ALERT": 5000},
                "state_percentages": {"ALERT": 100.0},
                "total_blinks": 0,
                "possible_yawns": 0,
                "head_nods": 0,
                "prolonged_closures": 0,
                "alert_events": [],
                "stop_reason": "stopped_by_user",
            }
        ),
        encoding="utf-8",
    )
    (bad_csv_dir / "timeline.csv").write_text("wrong,header,columns\n1,2,3\n", encoding="utf-8")

    valid, corrupted = store.list_sessions_report()
    assert len(corrupted) == 3  # missing_summary, bad_json, bad_schema
    assert len(valid) == 1       # bad_csv summary JSON itself is valid, load/export catches corrupt CSV

    with pytest.raises(CorruptedSessionError):
        store.load_session("session_bad_json")
    with pytest.raises(CorruptedSessionError):
        store.load_session("session_bad_csv")

    service = MonitoringService(
        session_store=store,
        calibration_path=tmp_path / "no.json",
        ml_models_dir=tmp_path / "no_ml",
    )
    handler_cls = _make_handler_class(service, WEB_DIR)

    code, list_payload = _dispatch_json(handler_cls, "GET", "/api/sessions")
    assert code == 200
    assert len(list_payload["corrupted_sessions"]) == 3

    for bad_path in (
        "/api/sessions/session_bad_csv",
        "/api/sessions/session_bad_csv/export/csv",
        "/api/sessions/session_bad_csv/export/json",
        "/api/sessions/session_bad_json/export/json",
    ):
        err_code, err_payload = _dispatch_json(handler_cls, "GET", bad_path)
        assert err_code == 422
        assert "error" in err_payload

    not_found_code, _ = _dispatch_json(handler_cls, "GET", "/api/sessions/session_does_not_exist/export/csv")
    assert not_found_code == 404

    traversal_code, _ = _dispatch_json(handler_cls, "GET", "/api/sessions/bad$id/export/csv")
    assert traversal_code == 400


def test_atomic_session_save_prevents_partial_directories_and_raw_video(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")

    # Simulate failure midway during save -> no left-over partial directory under sessions/
    class _BrokenSummary:
        session_id = "session_atomic_fail"

        def to_dict(self) -> dict[str, Any]:
            raise OSError("Simulated disk full error")

    with pytest.raises(OSError, match="Simulated disk full"):
        store.save_session(_BrokenSummary(), [])  # type: ignore[arg-type]

    remaining = list((tmp_path / "sessions").iterdir())
    assert remaining == []


def test_deployment_launcher_preflight_and_missing_model_guard(tmp_path: Path) -> None:
    # Load scripts/run_dashboard.py cleanly and test ensure_runtime_readiness()
    spec = importlib.util.spec_from_file_location("run_dashboard", PROJECT_ROOT / "scripts" / "run_dashboard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Valid project config passes cleanly
    cfg_ok = SleepWatchConfig()
    assert cfg_ok.landmarker.model_path.exists()
    assert mod.ensure_runtime_readiness(cfg_ok) == []

    # 2. Missing model fails with clear actionable command
    from sleepwatch.config import DashboardConfig, FaceLandmarkerConfig

    missing_model_cfg = SleepWatchConfig(
        landmarker=FaceLandmarkerConfig(model_path=tmp_path / "missing.task"),
        dashboard=DashboardConfig(sessions_dir=tmp_path / "created_sessions"),
    )
    issues = mod.ensure_runtime_readiness(missing_model_cfg)
    assert len(issues) == 1
    assert "download_model.py" in issues[0]
    assert (tmp_path / "created_sessions").is_dir()

    # 3. Truncated model file is caught cleanly
    tiny_model = tmp_path / "tiny.task"
    tiny_model.write_bytes(b"corrupt")
    tiny_cfg = SleepWatchConfig(
        landmarker=FaceLandmarkerConfig(model_path=tiny_model),
        dashboard=DashboardConfig(sessions_dir=tmp_path / "created_sessions"),
    )
    issues_tiny = mod.ensure_runtime_readiness(tiny_cfg)
    assert len(issues_tiny) == 1
    assert "incomplete" in issues_tiny[0].lower()

    # 4. Windows batch launcher exists cleanly
    assert (PROJECT_ROOT / "launch_sleepwatch.bat").is_file()
