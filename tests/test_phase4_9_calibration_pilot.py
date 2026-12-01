"""Automated synthetic and headless tests for Phase 4.1.9 calibration pilot infrastructure."""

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

from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    CalibrationQualityConfig,
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_CALIBRATION_PATH,
    FaceLandmarkerConfig,
)
from sleepwatch.dashboard import inspect_calibration_status
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import FrameFeatures
from sleepwatch.video_io import VideoFrame

from scripts.calibration_pilot import (
    CaptureCondition,
    CaptureStatus,
    DuplicateIdentifierError,
    InvalidIdentifierError,
    MEASUREMENT_CSV_COLUMNS,
    PilotAcquisitionError,
    PilotAcquisitionService,
    PilotCaptureConfig,
    PilotPrivacyConfig,
    PilotStage,
    PilotStorage,
    analyze_pilot_corpus,
    analyze_pilot_recording,
    run_stream_pilot_capture,
    validate_camera_setup_id,
    validate_participant_id,
    validate_recording_id,
    validate_session_id,
)
from scripts.calibration_pilot.capture import SyntheticFrameSample
from scripts.calibration_pilot.server import PILOT_WEB_DIR, PilotAcquisitionServer, _make_pilot_handler_class

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_features(
    ts: int,
    *,
    face: bool = True,
    ear: float | None = 0.29,
    left_ear: float | None = None,
    right_ear: float | None = None,
    mar: float | None = 0.015,
    pitch: float | None = -12.0,
    yaw: float | None = 1.5,
    roll: float | None = -0.5,
) -> FrameFeatures:
    l_ear = left_ear if left_ear is not None else ear
    r_ear = right_ear if right_ear is not None else ear
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=face,
        left_ear=l_ear if face else None,
        right_ear=r_ear if face else None,
        average_ear=ear if face else None,
        mar=mar if face else None,
        pitch=pitch if face else None,
        yaw=yaw if face else None,
        roll=roll if face else None,
    )


def _make_synthetic_landmarks(closed: bool = False) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    eye_dy = 0.01 if closed else 0.045
    pts[33] = LandmarkPoint(x=0.35, y=0.40, z=0.0)
    pts[133] = LandmarkPoint(x=0.45, y=0.40, z=0.0)
    pts[160] = LandmarkPoint(x=0.38, y=0.40 - eye_dy, z=0.0)
    pts[158] = LandmarkPoint(x=0.42, y=0.40 - eye_dy, z=0.0)
    pts[153] = LandmarkPoint(x=0.42, y=0.40 + eye_dy, z=0.0)
    pts[144] = LandmarkPoint(x=0.38, y=0.40 + eye_dy, z=0.0)
    pts[362] = LandmarkPoint(x=0.55, y=0.40, z=0.0)
    pts[263] = LandmarkPoint(x=0.65, y=0.40, z=0.0)
    pts[385] = LandmarkPoint(x=0.58, y=0.40 - eye_dy, z=0.0)
    pts[387] = LandmarkPoint(x=0.62, y=0.40 - eye_dy, z=0.0)
    pts[373] = LandmarkPoint(x=0.62, y=0.40 + eye_dy, z=0.0)
    pts[380] = LandmarkPoint(x=0.58, y=0.40 + eye_dy, z=0.0)
    pts[61] = LandmarkPoint(x=0.43, y=0.62, z=0.0)
    pts[291] = LandmarkPoint(x=0.57, y=0.62, z=0.0)
    pts[13] = LandmarkPoint(x=0.50, y=0.618, z=0.0)
    pts[14] = LandmarkPoint(x=0.50, y=0.622, z=0.0)
    pts[82] = LandmarkPoint(x=0.47, y=0.618, z=0.0)
    pts[87] = LandmarkPoint(x=0.47, y=0.622, z=0.0)
    pts[312] = LandmarkPoint(x=0.53, y=0.618, z=0.0)
    pts[317] = LandmarkPoint(x=0.53, y=0.622, z=0.0)
    pts[1] = LandmarkPoint(x=0.50, y=0.50, z=-0.05)
    pts[152] = LandmarkPoint(x=0.50, y=0.72, z=0.02)
    return pts


class _FakeVideo:
    def __init__(
        self,
        *,
        fail_open: bool = False,
        fail_after_reads: int | None = None,
        disconnect_after_reads: int | None = None,
        total_frames: int = 200,
        step_ms: int = 40,
    ) -> None:
        self.fail_open = fail_open
        self.fail_after_reads = fail_after_reads
        self.disconnect_after_reads = disconnect_after_reads
        self.total_frames = total_frames
        self.step_ms = step_ms
        self.opened = False
        self.closed = False
        self.reads = 0

    @property
    def fps(self) -> float:
        return 1000.0 / self.step_ms

    def open(self) -> None:
        if self.fail_open:
            raise RuntimeError("Simulated webcam unavailable.")
        self.opened = True

    def read(self) -> VideoFrame | None:
        if self.fail_after_reads is not None and self.reads >= self.fail_after_reads:
            raise RuntimeError("Simulated camera USB drop.")
        if self.disconnect_after_reads is not None and self.reads >= self.disconnect_after_reads:
            return None
        if self.reads >= self.total_frames:
            return None
        ts = self.reads * self.step_ms
        idx = self.reads
        self.reads += 1
        bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        rgb = bgr[:, :, ::-1].copy()
        time.sleep(0.002)
        return VideoFrame(bgr_frame=bgr, rgb_frame=rgb, timestamp_ms=ts, frame_index=idx, width=160, height=120)

    def close(self) -> None:
        self.closed = True


class _FakeLandmarker:
    def __init__(self, landmarks: list[LandmarkPoint] | None = None) -> None:
        self.landmarks = landmarks or _make_synthetic_landmarks()
        self.closed = False

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=self.landmarks, blendshapes={})],
        )

    def close(self) -> None:
        self.closed = True


class _InProcessSocket:
    """In-process socket adapter allowing full HTTP handler testing without TCP loopback."""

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
            raise BrokenPipeError("Simulated client disconnect after MJPEG frame.")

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
    headers = {
        line.split(":", 1)[0].strip().lower(): line.split(":", 1)[1].strip()
        for line in head_lines[1:]
        if ":" in line
    }
    return status, headers, body


def _dispatch_json(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    status, _hdrs, body = _dispatch_http(handler_cls, method, path, payload=payload)
    return status, json.loads(body.decode("utf-8"))


def test_anonymous_id_validation_and_duplicate_guard(tmp_path: Path) -> None:
    """Reject PII/unsafe IDs and block duplicate (participant, session, recording) collisions."""
    assert validate_participant_id("P001") == "P001"
    assert validate_session_id("S001") == "S001"
    assert validate_recording_id("R001") == "R001"
    assert validate_camera_setup_id("CAM_LAPTOP_01") == "CAM_LAPTOP_01"

    for bad_pid in ("alice", "user@example.com", "20241234", "P 001", "../P001", "john_student"):
        with pytest.raises(InvalidIdentifierError):
            validate_participant_id(bad_pid)

    with pytest.raises(InvalidIdentifierError):
        validate_camera_setup_id("bad@cam")

    storage = PilotStorage(tmp_path / "pilot")
    assert storage.next_participant_id() == "P001"
    assert storage.next_session_id("P001") == "S001"
    assert storage.next_recording_id("P001", "S001") == "R001"

    cfg = PilotCaptureConfig(participant_id="P001", session_id="S001", recording_id="R001", target_duration_sec=2.0)
    samples = [_make_features(i * 100) for i in range(25)]
    run_stream_pilot_capture(samples, config=cfg, pilot_dir=storage.root_dir)

    assert storage.next_participant_id() == "P002"
    assert storage.next_recording_id("P001", "S001") == "R002"
    assert storage.next_session_id("P001") == "S002"

    # Attempting to reuse P001/S001/R001 must raise DuplicateIdentifierError
    with pytest.raises(DuplicateIdentifierError):
        run_stream_pilot_capture(samples, config=cfg, pilot_dir=storage.root_dir)


def test_privacy_defaults_consent_guard_and_raw_video_deletion(tmp_path: Path) -> None:
    """Raw video defaults OFF, rejects opt-in without consent, never embeds PII in paths, and supports deletion."""
    default_priv = PilotPrivacyConfig()
    assert default_priv.record_raw_video is False
    assert default_priv.consent_confirmed is False
    assert default_priv.local_only is True
    assert default_priv.cloud_upload is False

    with pytest.raises(ValueError, match="consent"):
        PilotPrivacyConfig(record_raw_video=True, consent_confirmed=False)

    with pytest.raises(ValueError, match="cloud_upload"):
        PilotPrivacyConfig(cloud_upload=True)

    pilot_dir = tmp_path / "pilot_privacy"
    fake_video = _FakeVideo(total_frames=25, step_ms=50)
    fake_landmarker = _FakeLandmarker()

    svc = PilotAcquisitionService(
        pilot_dir=pilot_dir,
        landmarker_config=FaceLandmarkerConfig(model_path=Path(__file__)),
        video_factory=lambda s, w, h: fake_video,
        landmarker_factory=lambda cfg: fake_landmarker,
    )
    cfg = PilotCaptureConfig(
        participant_id="P007",
        session_id="S001",
        recording_id="R001",
        target_duration_sec=0.8,
        frame_width=160,
        frame_height=120,
        privacy=PilotPrivacyConfig(record_raw_video=True, consent_confirmed=True),
    )
    svc.start_capture(cfg)
    deadline = time.time() + 5.0
    while svc.is_streaming_active() and time.time() < deadline:
        time.sleep(0.02)

    rec_dir = svc.storage.recording_dir("P007", "S001", "R001")
    meta = svc.storage.load_recording_metadata("P007", "S001", "R001")
    assert meta["privacy"]["raw_video_recording_enabled"] is True
    assert meta["privacy"]["consent_confirmed"] is True
    raw_fname = meta["privacy"]["raw_video_filename"]
    assert raw_fname == "raw_capture.avi"
    assert (rec_dir / raw_fname).is_file()
    # Ensure no filename in tree leaks PII
    for item in pilot_dir.rglob("*"):
        assert "@" not in item.name

    # Delete raw video while preserving CSV measurements & JSON reports
    del_res = svc.storage.delete_raw_video("P007", "S001", "R001")
    assert del_res["deleted_file"] is True
    assert not (rec_dir / raw_fname).exists()
    assert (rec_dir / "measurements.csv").is_file()
    updated_meta = svc.storage.load_recording_metadata("P007", "S001", "R001")
    assert updated_meta["privacy"]["raw_video_filename"] is None
    assert updated_meta["privacy"]["raw_video_deleted_utc"] is not None


def test_timestamp_anomalies_frame_gaps_and_missing_measurements_logged_without_silent_repair(tmp_path: Path) -> None:
    """Detect and log duplicate, backwards, invalid timestamps plus face dropouts without mutating data."""
    pilot_dir = tmp_path / "pilot_ts"
    cfg = PilotCaptureConfig(
        participant_id="P001",
        session_id="S001",
        recording_id="R001",
        target_duration_sec=5.0,
    )

    samples = [
        SyntheticFrameSample(raw_timestamp_ms=0, features=_make_features(0, ear=0.15, left_ear=0.14, right_ear=0.16)),
        SyntheticFrameSample(raw_timestamp_ms=100, features=_make_features(100, ear=0.15, left_ear=0.14, right_ear=0.16)),
        # Duplicate timestamp
        SyntheticFrameSample(raw_timestamp_ms=100, features=_make_features(100, ear=0.30)),
        # Non-monotonic backwards timestamp
        SyntheticFrameSample(raw_timestamp_ms=80, features=_make_features(80, ear=0.30)),
        # Invalid timestamp (bool / negative / None)
        SyntheticFrameSample(raw_timestamp_ms=-10, features=_make_features(200, ear=0.30)),
        SyntheticFrameSample(raw_timestamp_ms=None, features=_make_features(210, ear=0.30)),
        # Continuous 2000ms face missing dropout across multiple frames
        SyntheticFrameSample(raw_timestamp_ms=200, features=_make_features(200, face=False)),
        SyntheticFrameSample(raw_timestamp_ms=1200, features=_make_features(1200, face=False)),
        # Partial landmark missing pose (face_detected=True, pitch=None)
        SyntheticFrameSample(raw_timestamp_ms=2250, features=_make_features(2250, ear=0.16, pitch=None)),
        # Recover cleanly after gap (gap = 2050 ms since last valid face? Wait: 2250->2300 valid measurement)
        SyntheticFrameSample(raw_timestamp_ms=2300, features=_make_features(2300, ear=0.155)),
        SyntheticFrameSample(raw_timestamp_ms=3500, features=_make_features(3500, ear=0.16)),
        SyntheticFrameSample(raw_timestamp_ms=5000, features=_make_features(5000, ear=0.15)),
    ]

    result = run_stream_pilot_capture(samples, config=cfg, pilot_dir=pilot_dir)
    meta = result["metadata"]
    rep = result["quality_report"]

    # Every raw observation row must be preserved in measurements.csv without silent discard
    csv_path = Path(result["recording_dir"]) / "measurements.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert tuple(csv_rows[0].keys()) == MEASUREMENT_CSV_COLUMNS
    assert len(csv_rows) == len(samples)

    anomalies = rep["timestamp_continuity"]["anomaly_counts"]
    assert anomalies["duplicate"] == 1
    assert anomalies["non_monotonic"] == 1
    assert anomalies["invalid"] == 2
    assert anomalies["total"] == 4

    assert meta["total_observations"] == 12
    assert meta["valid_timestamp_count"] == 8
    assert meta["valid_measurement_count"] == 5
    # Verify missing face was preserved as blank/empty rather than coerced to 0.0
    assert csv_rows[6]["face_detected"] == "False"
    assert csv_rows[6]["ear"] == ""
    assert csv_rows[8]["tracking_quality"] == "partial_landmarks"
    assert rep["timestamp_continuity"]["max_continuous_missing_face_ms"] == 2050
    # Narrow-eye subject EAR (~0.15) is flagged exploratory AND saved cleanly even though shadow production NeutralCalibrator rejected it
    assert meta["capture_status"] == CaptureStatus.COMPLETED_WITH_WARNINGS.value
    assert meta["candidate_calibration_reference"]["state"] in {"REJECTED", "INSUFFICIENT_DATA"}
    assert rep["governance"]["threshold_optimization_performed"] is False
    assert rep["governance"]["all_metrics_exploratory_unvalidated"] is True


def test_capture_termination_and_failure_recovery(tmp_path: Path) -> None:
    """Support safe early stopping, device open failure tracking, mid-stream disconnect, and clean retry."""
    pilot_dir = tmp_path / "pilot_fail"

    # 1. Camera open failure records auditable FAILED metadata & leaves service IDLE/ERROR ready for retry
    svc = PilotAcquisitionService(
        pilot_dir=pilot_dir,
        landmarker_config=FaceLandmarkerConfig(model_path=Path(__file__)),
        video_factory=lambda s, w, h: _FakeVideo(fail_open=True),
        landmarker_factory=lambda cfg: _FakeLandmarker(),
    )
    cfg_r1 = PilotCaptureConfig(participant_id="P001", session_id="S001", recording_id="R001", target_duration_sec=5.0)
    with pytest.raises(PilotAcquisitionError, match="unavailable"):
        svc.start_capture(cfg_r1)
    assert svc.storage.recording_exists("P001", "S001", "R001")
    meta_r1 = svc.storage.load_recording_metadata("P001", "S001", "R001")
    assert meta_r1["capture_status"] == CaptureStatus.FAILED.value
    assert "unavailable" in str(meta_r1["capture_failure_reason"])

    # 2. Retry with suggested R002 succeeds, stops early cleanly, and closes hardware wrappers
    fake_vid_2 = _FakeVideo(total_frames=500, step_ms=50)
    fake_lm_2 = _FakeLandmarker()
    svc2 = PilotAcquisitionService(
        pilot_dir=pilot_dir,
        landmarker_config=FaceLandmarkerConfig(model_path=Path(__file__)),
        video_factory=lambda s, w, h: fake_vid_2,
        landmarker_factory=lambda cfg: fake_lm_2,
    )
    next_rid = svc2.storage.next_recording_id("P001", "S001")
    assert next_rid == "R002"
    cfg_r2 = PilotCaptureConfig(participant_id="P001", session_id="S001", recording_id=next_rid, target_duration_sec=10.0)
    svc2.start_capture(cfg_r2)
    deadline = time.time() + 5.0
    while svc2.get_state_snapshot()["total_observations"] < 5 and time.time() < deadline:
        time.sleep(0.01)
    bundle = svc2.stop_capture(abort=False)
    assert bundle is not None
    assert bundle["metadata"]["capture_status"] == CaptureStatus.STOPPED_EARLY.value
    assert bundle["metadata"]["total_observations"] >= 5
    assert fake_vid_2.closed is True
    assert fake_lm_2.closed is True

    # 3. Mid-stream webcam disconnect captures partial telemetry and records FAILED status cleanly
    fake_vid_3 = _FakeVideo(disconnect_after_reads=4, step_ms=50)
    svc3 = PilotAcquisitionService(
        pilot_dir=pilot_dir,
        landmarker_config=FaceLandmarkerConfig(model_path=Path(__file__)),
        video_factory=lambda s, w, h: fake_vid_3,
        landmarker_factory=lambda cfg: _FakeLandmarker(),
    )
    cfg_r3 = PilotCaptureConfig(participant_id="P001", session_id="S001", recording_id="R003", target_duration_sec=5.0)
    svc3.start_capture(cfg_r3)
    deadline = time.time() + 5.0
    while svc3.is_streaming_active() and time.time() < deadline:
        time.sleep(0.01)
    meta_r3 = svc3.storage.load_recording_metadata("P001", "S001", "R003")
    assert meta_r3["capture_status"] == CaptureStatus.FAILED.value
    assert meta_r3["total_observations"] == 4
    assert fake_vid_3.closed is True


def test_repeat_sessions_quality_analysis_and_corpus_independence(tmp_path: Path) -> None:
    """Repeat recordings across same/later sessions never inflate independent participant counts."""
    pilot_dir = tmp_path / "pilot_repeat"

    def _stream(ear_val: float, n: int = 35) -> list[FrameFeatures]:
        rows = []
        for i in range(n):
            # Include one natural blink in middle
            ear = 0.09 if i == 15 else ear_val + ((i % 3) - 1) * 0.004
            rows.append(_make_features(i * 500, ear=ear, mar=0.01 + (i % 2) * 0.002, pitch=-12.0 + (i % 2) * 0.5))
        return rows

    # P001: 2 same-session repeats (different lighting) + 1 later-session different camera setup
    run_stream_pilot_capture(
        _stream(0.32),
        config=PilotCaptureConfig(
            participant_id="P001",
            session_id="S001",
            recording_id="R001",
            camera_setup_id="CAM_LAPTOP_A",
            lighting_condition="even_daylight",
            target_duration_sec=15.0,
        ),
        pilot_dir=pilot_dir,
    )
    run_stream_pilot_capture(
        _stream(0.30),
        config=PilotCaptureConfig(
            participant_id="P001",
            session_id="S001",
            recording_id="R002",
            camera_setup_id="CAM_LAPTOP_A",
            lighting_condition="dim_screen",
            target_duration_sec=15.0,
        ),
        pilot_dir=pilot_dir,
    )
    run_stream_pilot_capture(
        _stream(0.24),
        config=PilotCaptureConfig(
            participant_id="P001",
            session_id="S002",
            recording_id="R001",
            camera_setup_id="CAM_EXT_EYELEVEL",
            camera_position_tag="eye_level",
            glasses_worn="standard",
            target_duration_sec=15.0,
        ),
        pilot_dir=pilot_dir,
    )
    # P002: 1 neutral recording (narrow eyes < 0.18)
    run_stream_pilot_capture(
        _stream(0.16),
        config=PilotCaptureConfig(
            participant_id="P002",
            session_id="S001",
            recording_id="R001",
            camera_setup_id="CAM_LAPTOP_B",
            target_duration_sec=15.0,
        ),
        pilot_dir=pilot_dir,
    )

    summary = analyze_pilot_corpus(pilot_dir, reanalyze_recordings=True)
    counts = summary["counts"]
    assert counts["independent_participant_count"] == 2
    assert counts["total_recordings"] == 4
    assert counts["repeat_recordings_count"] == 2
    assert counts["by_stage"]["stage_a_technical"]["current_independent_participants"] == 2
    assert summary["governance"]["repeat_sessions_treated_as_independent"] is False
    assert summary["governance"]["stage_b_main_pilot_status"] == "PENDING_STAGE_A_REVIEW"

    # Participant summary collapses P001's 3 runs into one participant (median EAR = 0.30 vs P002 = 0.16)
    p_map = {item["participant_id"]: item for item in summary["participants"]}
    assert p_map["P001"]["total_recordings"] == 3
    assert p_map["P001"]["unique_sessions_count"] == 2
    assert p_map["P001"]["unique_camera_setups_count"] == 2
    assert p_map["P002"]["total_recordings"] == 1
    cohort_ear = summary["participant_aggregated_exploratory_distributions"]["participant_median_ear"]
    assert cohort_ear["count"] == 2

    # Standalone single-recording report check
    p1_dir = PilotStorage(pilot_dir).recording_dir("P001", "S001", "R001")
    rec_rep = analyze_pilot_recording(p1_dir)
    assert rec_rep["distributions_exploratory"]["ear"]["iqr"] is not None
    assert rec_rep["distributions_exploratory"]["ear"]["mad"] is not None
    assert rec_rep["distributions_exploratory"]["ear"]["relative_iqr"] is not None
    assert len(rec_rep["temporal_segments"]) >= 3
    assert (pilot_dir / "pilot_manifest.csv").is_file()
    assert (pilot_dir / "pilot_summary.json").is_file()
    assert (pilot_dir / "pilot_summary.md").is_file()


def test_http_ui_server_end_to_end_and_production_isolation(tmp_path: Path) -> None:
    """Exercise local Pilot HTTP UI endpoints and confirm production defaults remain isolated."""
    pilot_dir = tmp_path / "pilot_http"
    fake_vid = _FakeVideo(total_frames=200, step_ms=50)
    svc = PilotAcquisitionService(
        pilot_dir=pilot_dir,
        landmarker_config=FaceLandmarkerConfig(model_path=Path(__file__)),
        video_factory=lambda s, w, h: fake_vid,
        landmarker_factory=lambda cfg: _FakeLandmarker(),
    )
    handler_cls = _make_pilot_handler_class(svc, PILOT_WEB_DIR)
    server = PilotAcquisitionServer(service=svc, host="127.0.0.1", port=0)
    server.start()
    try:
        assert server.port > 0
        # 1. Static SPA assets render clearly with non-medical & Stage A/B notices
        st_html, _, html_bytes = _dispatch_http(handler_cls, "GET", "/")
        assert st_html == 200
        html_text = html_bytes.decode("utf-8")
        assert "Calibration Pilot Acquisition" in html_text
        assert "NOT medically validated" in html_text
        for static_file in ("styles.css", "app.js"):
            st_a, _, a_bytes = _dispatch_http(handler_cls, "GET", f"/static/{static_file}")
            assert st_a == 200 and len(a_bytes) > 100

        # 2. Anonymous ID suggestion
        status, suggest = _dispatch_json(handler_cls, "GET", "/api/suggest_ids")
        assert status == 200
        assert suggest["next_new_participant_id"] == "P001"

        # 3. Reject PII name/email cleanly with 400 Bad Request
        status_bad, bad_body = _dispatch_json(
            handler_cls,
            "POST",
            "/api/start",
            payload={"participant_id": "john@doe.com", "session_id": "S001", "recording_id": "R001"},
        )
        assert status_bad == 400
        assert "privacy" in bad_body["error"].lower() or "invalid" in bad_body["error"].lower()

        # 4. Start legitimate anonymous capture
        status_ok, start_body = _dispatch_json(
            handler_cls,
            "POST",
            "/api/start",
            payload={
                "participant_id": "P001",
                "session_id": "S001",
                "recording_id": "R001",
                "target_duration_sec": 8.0,
            },
        )
        assert status_ok == 200
        assert start_body["unique_recording_key"] == "P001__S001__R001"

        deadline = time.time() + 5.0
        while svc.get_state_snapshot()["total_observations"] < 4 and time.time() < deadline:
            time.sleep(0.01)

        # 5. Live state + MJPEG preview stream
        st_state, live_state = _dispatch_json(handler_cls, "GET", "/api/state")
        assert st_state == 200
        assert live_state["status"] in {"STARTING", "CAPTURING"}
        st_mjpeg, hdr_mjpeg, mjpeg_chunk = _dispatch_http(
            handler_cls, "GET", "/api/stream", close_after_jpeg_eoi=True
        )
        assert st_mjpeg == 200
        assert "multipart/x-mixed-replace" in hdr_mjpeg.get("content-type", "")
        assert b"\xff\xd8" in mjpeg_chunk

        # 6. Safe early stop
        st_stop, stop_body = _dispatch_json(handler_cls, "POST", "/api/stop", payload={"abort": False})
        assert st_stop == 200
        assert stop_body["stopped"] is True

        # 7. Starting same (P001, S001, R001) again returns 409 Conflict
        st_dup, _ = _dispatch_json(
            handler_cls,
            "POST",
            "/api/start",
            payload={"participant_id": "P001", "session_id": "S001", "recording_id": "R001"},
        )
        assert st_dup == 409

        # 8. Corpus inventory & re-analysis endpoint
        st_rec, rec_body = _dispatch_json(handler_cls, "GET", "/api/recordings")
        assert st_rec == 200
        assert rec_body["corpus_summary"]["counts"]["total_recordings"] == 1

        st_ana, ana_body = _dispatch_json(handler_cls, "POST", "/api/analyze", payload={"reanalyze_all": True})
        assert st_ana == 200
        assert ana_body["corpus_summary"]["counts"]["independent_participant_count"] == 1
    finally:
        server.shutdown()

    # Check CLI script readiness & verify production calibration thresholds/files are untouched
    spec_ui = importlib.util.spec_from_file_location(
        "run_pilot_ui", PROJECT_ROOT / "scripts" / "calibration_pilot" / "run_pilot_ui.py"
    )
    assert spec_ui is not None and spec_ui.loader is not None
    mod_ui = importlib.util.module_from_spec(spec_ui)
    spec_ui.loader.exec_module(mod_ui)
    assert callable(mod_ui.ensure_pilot_readiness)

    q_cfg = CalibrationQualityConfig()
    assert q_cfg.min_ear == pytest.approx(0.18)
    assert DEFAULT_CALIBRATION_DURATION_SEC == pytest.approx(6.0)
    assert CALIBRATION_SCHEMA_VERSION == "1.0"
    if DEFAULT_CALIBRATION_PATH.exists():
        prod_status = inspect_calibration_status(DEFAULT_CALIBRATION_PATH)
        assert prod_status.path == str(DEFAULT_CALIBRATION_PATH)


def test_standalone_analyze_cli_and_complete_recording_metadata_schema(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify standalone analyze.py CLI and full metadata field provenance without fabricating corpus data."""
    pilot_dir = tmp_path / "pilot_cli"
    cfg = PilotCaptureConfig(
        participant_id="P010",
        session_id="S001",
        recording_id="R001",
        camera_setup_id="CAM_TEST_DESK",
        camera_position_tag="off_axis",
        lighting_condition="office_overhead",
        glasses_worn="anti_reflective",
        pilot_stage=PilotStage.STAGE_A_TECHNICAL,
        capture_condition=CaptureCondition.NEUTRAL_NATURAL_BLINK,
        target_duration_sec=10.0,
        target_fps_cadence=15.0,
    )
    samples = [_make_features(i * 250, ear=0.25 + (i % 3) * 0.01) for i in range(45)]
    res = run_stream_pilot_capture(
        samples,
        config=cfg,
        pilot_dir=pilot_dir,
        timestamp_source="monotonic_clock_ms",
        reported_fps=30.0,
    )
    meta = res["metadata"]
    for req_key in (
        "participant_id",
        "session_id",
        "recording_id",
        "unique_recording_key",
        "camera_setup_id",
        "target_duration_sec",
        "observed_duration_sec",
        "sampling_cadence_target_fps",
        "application_version",
        "feature_schema_version",
        "calibration_schema_version",
        "timestamp_source",
        "capture_status",
        "privacy",
    ):
        assert req_key in meta
    assert meta["feature_schema_version"] == "2.1"

    spec_ana = importlib.util.spec_from_file_location(
        "pilot_analyze", PROJECT_ROOT / "scripts" / "calibration_pilot" / "analyze.py"
    )
    assert spec_ana is not None and spec_ana.loader is not None
    mod_ana = importlib.util.module_from_spec(spec_ana)
    spec_ana.loader.exec_module(mod_ana)
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze.py",
            "--pilot-dir",
            str(pilot_dir),
            "--participant-id",
            "P010",
            "--session-id",
            "S001",
            "--recording-id",
            "R001",
            "--reanalyze-all",
        ],
    )
    assert mod_ana.main() == 0
    assert (pilot_dir / "pilot_manifest.csv").is_file()
    assert (pilot_dir / "pilot_summary.json").is_file()
    assert (pilot_dir / "pilot_summary.md").is_file()
