"""Automated unit and smoke tests for Phase 1 core modules (no physical webcam required)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from sleepwatch import video_io
from sleepwatch.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FACE_LANDMARKER_MODEL,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_NUM_FACES,
    FaceLandmarkerConfig,
    PROJECT_ROOT,
    SleepWatchConfig,
    VideoConfig,
)
from sleepwatch.face_landmarker import (
    FaceLandmarkerWrapper,
    draw_face_landmarks,
    parse_mediapipe_result,
)
from sleepwatch.video_io import VideoInput, VideoInputError, bgr_to_rgb


class _FakeCapture:
    """In-memory VideoCapture stub for deterministic unit testing."""

    def __init__(self, frames: list[np.ndarray], opened: bool = True, fps: float = 30.0) -> None:
        self._frames = list(frames)
        self._opened = opened
        self._fps = fps
        self._index = 0
        self.released = False
        self.props_set: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props_set[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def release(self) -> None:
        self._opened = False
        self.released = True


def test_config_defaults_and_paths() -> None:
    cfg = SleepWatchConfig()
    assert cfg.project_root == PROJECT_ROOT
    assert cfg.landmarker.model_path == DEFAULT_FACE_LANDMARKER_MODEL
    assert cfg.video.source == DEFAULT_CAMERA_INDEX == 0
    assert cfg.video.frame_width == DEFAULT_FRAME_WIDTH == 640
    assert cfg.video.frame_height == DEFAULT_FRAME_HEIGHT == 480
    assert cfg.landmarker.num_faces == DEFAULT_NUM_FACES == 1
    assert cfg.landmarker.running_mode == "VIDEO"
    assert cfg.landmarker.output_face_blendshapes is True
    assert cfg.landmarker.output_facial_transformation_matrixes is True


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        VideoConfig(source=-1)
    with pytest.raises(ValueError):
        VideoConfig(source=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VideoConfig(frame_width=0, frame_height=480)
    with pytest.raises(ValueError):
        FaceLandmarkerConfig(num_faces=0)
    with pytest.raises(ValueError):
        FaceLandmarkerConfig(running_mode="INVALID")
    with pytest.raises(ValueError):
        FaceLandmarkerConfig(min_face_detection_confidence=1.5)


def test_video_input_does_not_open_on_init_or_read_before_open() -> None:
    called = False

    def factory(_source):
        nonlocal called
        called = True
        return _FakeCapture([])

    reader = VideoInput(source=0, capture_factory=factory)
    assert called is False
    assert reader.is_opened is False

    with pytest.raises(VideoInputError, match="not open"):
        reader.read()


def test_video_input_error_handling_for_missing_file_and_failed_camera(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoInputError, match="Video file not found"):
        VideoInput(source=missing).open()

    failed_cam = VideoInput(source=0, capture_factory=lambda _src: _FakeCapture([], opened=False))
    with pytest.raises(VideoInputError, match="Could not open webcam"):
        failed_cam.open()


def test_video_input_monotonic_webcam_timestamps_without_frame_count_substitution() -> None:
    sample_bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    # Simulate clock ticks: start=10.0, read0=10.000, read1=10.000 (same ms!), read2=10.045
    clock_ticks = iter([10.0, 10.0, 10.0, 10.045])
    fake_cap = _FakeCapture([sample_bgr, sample_bgr, sample_bgr], opened=True)

    with VideoInput(
        source=0,
        width=640,
        height=480,
        clock_fn=lambda: next(clock_ticks),
        capture_factory=lambda _src: fake_cap,
    ) as reader:
        frames = list(reader)

    assert len(frames) == 3
    timestamps = [f.timestamp_ms for f in frames]
    assert timestamps == [0, 1, 45]
    assert all(timestamps[i] < timestamps[i + 1] for i in range(len(timestamps) - 1))
    assert fake_cap.released is True
    assert reader.is_opened is False


def test_video_input_reads_recorded_video_file_and_converts_bgr_to_rgb(tmp_path: Path) -> None:
    video_path = tmp_path / "test_clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (64, 48))
    assert writer.isOpened()

    # Solid blue frame in BGR: B=255, G=0, R=0 -> RGB should have R=0, B=255
    blue_bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    blue_bgr[:, :, 0] = 255
    for _ in range(4):
        writer.write(blue_bgr)
    writer.release()

    with VideoInput(source=video_path) as reader:
        frames = list(reader)
        assert reader.read() is None  # graceful end-of-video

    assert len(frames) == 4
    assert reader.is_opened is False
    timestamps = [f.timestamp_ms for f in frames]
    assert all(timestamps[i] < timestamps[i + 1] for i in range(len(timestamps) - 1))
    # Verify BGR -> RGB swap occurred on channel 0 vs channel 2
    first = frames[0]
    assert int(first.bgr_frame[10, 10, 0]) > 200
    assert int(first.rgb_frame[10, 10, 2]) > 200
    assert int(first.rgb_frame[10, 10, 0]) < 50


def test_bgr_to_rgb_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        bgr_to_rgb(np.zeros((10, 10), dtype=np.uint8))


def test_parse_mediapipe_result_handles_empty_and_populated_results() -> None:
    @dataclass
    class _RawLandmark:
        x: float
        y: float
        z: float

    @dataclass
    class _RawCategory:
        category_name: str
        score: float

    @dataclass
    class _RawResult:
        face_landmarks: list
        face_blendshapes: list
        facial_transformation_matrixes: list

    empty_out = parse_mediapipe_result(_RawResult([], [], []), timestamp_ms=100)
    assert empty_out.face_detected is False
    assert empty_out.num_faces == 0
    assert empty_out.primary_face is None

    matrix = np.eye(4, dtype=np.float64)
    populated = _RawResult(
        face_landmarks=[[_RawLandmark(0.5, 0.5, -0.1)]],
        face_blendshapes=[[_RawCategory("eyeBlinkLeft", 0.42), _RawCategory("jawOpen", 0.05)]],
        facial_transformation_matrixes=[matrix],
    )
    out = parse_mediapipe_result(populated, timestamp_ms=250)
    assert out.face_detected is True
    assert out.num_faces == 1
    assert out.primary_face is not None
    assert len(out.primary_face.landmarks) == 1
    assert out.primary_face.blendshapes["eyeBlinkLeft"] == pytest.approx(0.42)
    assert out.primary_face.blendshapes["jawOpen"] == pytest.approx(0.05)
    assert np.allclose(out.primary_face.transformation_matrix, matrix)


def test_face_landmarker_missing_model_error(tmp_path: Path) -> None:
    cfg = FaceLandmarkerConfig(model_path=tmp_path / "missing.task")
    with pytest.raises(FileNotFoundError, match="download_model.py"):
        FaceLandmarkerWrapper(cfg)


def test_face_landmarker_real_model_empty_frame_and_cleanup() -> None:
    if not DEFAULT_FACE_LANDMARKER_MODEL.exists():
        pytest.skip("face_landmarker.task not downloaded yet.")

    blank_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    with FaceLandmarkerWrapper(FaceLandmarkerConfig(running_mode="VIDEO")) as landmarker:
        result = landmarker.detect_video(blank_rgb, timestamp_ms=0)
        assert result.face_detected is False
        assert result.num_faces == 0
        assert result.faces == []

        # Non-monotonic timestamp must fail clearly
        with pytest.raises(ValueError, match="strictly increase"):
            landmarker.detect_video(blank_rgb, timestamp_ms=0)

        # Drawing on empty detection returns a clean copy of the image
        blank_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        annotated = draw_face_landmarks(blank_bgr, result)
        assert annotated.shape == blank_bgr.shape
        assert annotated is not blank_bgr

    assert landmarker.is_closed is True
    with pytest.raises(RuntimeError, match="closed"):
        landmarker.detect_video(blank_rgb, timestamp_ms=50)


def test_draw_face_landmarks_with_478_points() -> None:
    from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint

    points = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    detection = FaceLandmarkerOutput(
        timestamp_ms=0,
        face_detected=True,
        num_faces=1,
        faces=[DetectedFace(landmarks=points, blendshapes={}, transformation_matrix=None)],
    )
    blank_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    annotated = draw_face_landmarks(blank_bgr, detection)
    assert annotated.shape == blank_bgr.shape
    assert np.any(annotated > 0)

