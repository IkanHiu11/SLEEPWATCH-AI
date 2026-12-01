"""Video and webcam input utilities built on OpenCV VideoCapture."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from sleepwatch.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
)


class VideoInputError(RuntimeError):
    """Raised when a webcam or video file cannot be opened or read safely."""


@dataclass(frozen=True)
class VideoFrame:
    """Single captured frame with BGR/RGB arrays and a monotonic timestamp."""

    bgr_frame: np.ndarray
    rgb_frame: np.ndarray
    timestamp_ms: int
    frame_index: int
    width: int
    height: int


def bgr_to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to an RGB image for MediaPipe."""
    if bgr_frame is None or not isinstance(bgr_frame, np.ndarray):
        raise ValueError("bgr_frame must be a valid NumPy ndarray.")
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError(f"Expected a 3-channel BGR frame, got shape {bgr_frame.shape}.")
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


class VideoInput:
    """Reusable reader for webcams and recorded video files.

    Opening the camera or video file happens only when ``open()`` or a
    ``with VideoInput(...)`` context block is entered—never on module import.
    """

    def __init__(
        self,
        source: int | str | Path = DEFAULT_CAMERA_INDEX,
        width: int = DEFAULT_FRAME_WIDTH,
        height: int = DEFAULT_FRAME_HEIGHT,
        clock_fn: Callable[[], float] | None = None,
        capture_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        if isinstance(source, bool):
            raise ValueError("source cannot be a boolean; use an integer camera index or file path.")
        if isinstance(source, int):
            if source < 0:
                raise ValueError(f"Camera index must be >= 0, got {source}.")
            self.source: int | Path = source
            self._is_webcam = True
        else:
            self.source = Path(source)
            self._is_webcam = False

        if width <= 0 or height <= 0:
            raise ValueError(f"width and height must be positive, got {width}x{height}.")

        self.requested_width = width
        self.requested_height = height
        self._clock_fn = clock_fn or time.monotonic
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._cap: Any = None
        self._start_time_s: float = 0.0
        self._last_timestamp_ms: int = -1
        self._frame_index: int = 0
        self._source_fps: float = 0.0

    @property
    def is_webcam(self) -> bool:
        """Return True if reading from a live camera device index."""
        return self._is_webcam

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying VideoCapture is currently open."""
        return self._cap is not None and bool(self._cap.isOpened())

    @property
    def fps(self) -> float:
        """Return the reported stream FPS (0.0 if unavailable or not opened)."""
        if not self.is_opened:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def open(self) -> VideoInput:
        """Open the webcam or recorded video file."""
        if self.is_opened:
            return self

        if not self._is_webcam:
            video_path = Path(self.source)
            if not video_path.exists():
                raise VideoInputError(f"Video file not found: {video_path}")
            target: Any = str(video_path)
        else:
            target = self.source

        cap = self._capture_factory(target)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            if self._is_webcam:
                raise VideoInputError(
                    f"Could not open webcam at camera index {self.source}. "
                    "Check that the camera is connected and not in use by another app."
                )
            raise VideoInputError(f"Could not open video file: {self.source}")

        if self._is_webcam:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)

        self._cap = cap
        self._start_time_s = float(self._clock_fn())
        self._last_timestamp_ms = -1
        self._frame_index = 0
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._source_fps = reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else 0.0
        return self

    def _next_timestamp_ms(self) -> int:
        """Compute a strictly monotonically increasing timestamp in milliseconds."""
        if self._is_webcam:
            elapsed_ms = max(0, int(round((float(self._clock_fn()) - self._start_time_s) * 1000.0)))
            timestamp_ms = max(elapsed_ms, self._last_timestamp_ms + 1)
        else:
            pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            rounded_pos = int(round(pos_ms)) if math.isfinite(pos_ms) else -1
            if rounded_pos > self._last_timestamp_ms and (self._frame_index == 0 or rounded_pos > 0):
                timestamp_ms = rounded_pos
            elif self._last_timestamp_ms < 0:
                timestamp_ms = 0
            elif self._source_fps > 0:
                step_ms = max(1, int(round(1000.0 / self._source_fps)))
                timestamp_ms = self._last_timestamp_ms + step_ms
            else:
                timestamp_ms = self._last_timestamp_ms + 1

        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def read(self) -> VideoFrame | None:
        """Read the next frame and return a VideoFrame, or None at end-of-video."""
        if not self.is_opened:
            raise VideoInputError(
                "VideoInput is not open. Call open() or use 'with VideoInput(...) as video:' first."
            )

        ret, bgr_frame = self._cap.read()
        if not ret or bgr_frame is None:
            return None

        timestamp_ms = self._next_timestamp_ms()
        rgb_frame = bgr_to_rgb(bgr_frame)
        height, width = bgr_frame.shape[:2]

        frame = VideoFrame(
            bgr_frame=bgr_frame,
            rgb_frame=rgb_frame,
            timestamp_ms=timestamp_ms,
            frame_index=self._frame_index,
            width=width,
            height=height,
        )
        self._frame_index += 1
        return frame

    def frames(self) -> Iterator[VideoFrame]:
        """Yield VideoFrame objects until the stream ends."""
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def __iter__(self) -> Iterator[VideoFrame]:
        return self.frames()

    def close(self) -> None:
        """Release the underlying VideoCapture safely."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoInput:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
