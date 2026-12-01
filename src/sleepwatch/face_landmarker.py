"""MediaPipe Tasks FaceLandmarker wrapper and landmark visualization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from sleepwatch.config import FaceLandmarkerConfig


@dataclass(frozen=True)
class LandmarkPoint:
    """Single normalized 3D facial landmark compatible with MediaPipe drawing utils."""

    x: float
    y: float
    z: float
    visibility: float | None = None
    presence: float | None = None


@dataclass(frozen=True)
class DetectedFace:
    """Landmarks, raw expression blendshapes, and optional 4x4 pose matrix for one face.

    Note: ``blendshapes`` are raw facial movement scores (0.0 to 1.0) produced by
    MediaPipe and must NOT be interpreted directly as drowsiness probabilities.
    """

    landmarks: list[LandmarkPoint]
    blendshapes: dict[str, float]
    transformation_matrix: np.ndarray | None = None


@dataclass(frozen=True)
class FaceLandmarkerOutput:
    """Structured output for one processed frame."""

    timestamp_ms: int
    face_detected: bool
    num_faces: int
    faces: list[DetectedFace]

    @property
    def primary_face(self) -> DetectedFace | None:
        """Return the first detected face, or None if no face was detected."""
        return self.faces[0] if self.faces else None


def parse_mediapipe_result(raw_result: Any, timestamp_ms: int) -> FaceLandmarkerOutput:
    """Convert a MediaPipe FaceLandmarkerResult into a clean FaceLandmarkerOutput."""
    raw_faces = getattr(raw_result, "face_landmarks", None) or []
    raw_blendshapes = getattr(raw_result, "face_blendshapes", None) or []
    raw_matrices = getattr(raw_result, "facial_transformation_matrixes", None) or []

    faces: list[DetectedFace] = []
    for idx, landmark_list in enumerate(raw_faces):
        points = [
            LandmarkPoint(
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=getattr(lm, "visibility", None),
                presence=getattr(lm, "presence", None),
            )
            for lm in landmark_list
        ]

        blendshape_scores: dict[str, float] = {}
        if idx < len(raw_blendshapes) and raw_blendshapes[idx]:
            for category in raw_blendshapes[idx]:
                name = getattr(category, "category_name", "")
                if name:
                    blendshape_scores[name] = float(category.score)

        matrix: np.ndarray | None = None
        if idx < len(raw_matrices) and raw_matrices[idx] is not None:
            matrix = np.asarray(raw_matrices[idx], dtype=np.float64).copy()

        faces.append(
            DetectedFace(
                landmarks=points,
                blendshapes=blendshape_scores,
                transformation_matrix=matrix,
            )
        )

    return FaceLandmarkerOutput(
        timestamp_ms=timestamp_ms,
        face_detected=len(faces) > 0,
        num_faces=len(faces),
        faces=faces,
    )


class FaceLandmarkerWrapper:
    """Clean, resource-managed wrapper around MediaPipe's FaceLandmarker Tasks API."""

    def __init__(
        self,
        config: FaceLandmarkerConfig | None = None,
        landmarker_factory: Callable[[vision.FaceLandmarkerOptions], Any] | None = None,
    ) -> None:
        self.config = config or FaceLandmarkerConfig()
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe Face Landmarker model not found at {model_path}. "
                "Run `python scripts/download_model.py` first."
            )

        running_mode = vision.RunningMode[self.config.running_mode]
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_faces=self.config.num_faces,
            min_face_detection_confidence=self.config.min_face_detection_confidence,
            min_face_presence_confidence=self.config.min_face_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=self.config.output_face_blendshapes,
            output_facial_transformation_matrixes=self.config.output_facial_transformation_matrixes,
        )

        factory = landmarker_factory or vision.FaceLandmarker.create_from_options
        self._landmarker: Any = factory(options)
        self._last_timestamp_ms: int = -1
        self._closed: bool = False

    @property
    def is_closed(self) -> bool:
        """Return True if close() has already been called."""
        return self._closed

    @staticmethod
    def _validate_rgb_frame(rgb_frame: np.ndarray) -> np.ndarray:
        if rgb_frame is None or not isinstance(rgb_frame, np.ndarray):
            raise ValueError("rgb_frame must be a valid NumPy ndarray.")
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError(f"Expected a 3-channel RGB frame, got shape {rgb_frame.shape}.")
        if rgb_frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB frame, got dtype {rgb_frame.dtype}.")
        return np.ascontiguousarray(rgb_frame)

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        """Run FaceLandmarker in VIDEO mode on a single RGB frame."""
        if self._closed or self._landmarker is None:
            raise RuntimeError("FaceLandmarkerWrapper has been closed.")
        if self.config.running_mode != "VIDEO":
            raise RuntimeError(
                f"detect_video() requires running_mode='VIDEO', got {self.config.running_mode!r}."
            )
        if timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {timestamp_ms}.")
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError(
                f"timestamp_ms must strictly increase for VIDEO mode "
                f"(got {timestamp_ms}, previous was {self._last_timestamp_ms})."
            )

        contiguous_rgb = self._validate_rgb_frame(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        raw_result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))
        self._last_timestamp_ms = int(timestamp_ms)
        return parse_mediapipe_result(raw_result, timestamp_ms=int(timestamp_ms))

    def detect_image(self, rgb_frame: np.ndarray) -> FaceLandmarkerOutput:
        """Run FaceLandmarker in IMAGE mode on a single RGB frame."""
        if self._closed or self._landmarker is None:
            raise RuntimeError("FaceLandmarkerWrapper has been closed.")
        if self.config.running_mode != "IMAGE":
            raise RuntimeError(
                f"detect_image() requires running_mode='IMAGE', got {self.config.running_mode!r}."
            )

        contiguous_rgb = self._validate_rgb_frame(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        raw_result = self._landmarker.detect(mp_image)
        return parse_mediapipe_result(raw_result, timestamp_ms=0)

    def close(self) -> None:
        """Release the underlying MediaPipe FaceLandmarker cleanly."""
        if not self._closed and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
            self._closed = True

    def __enter__(self) -> FaceLandmarkerWrapper:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def draw_face_landmarks(
    bgr_frame: np.ndarray,
    detection: FaceLandmarkerOutput,
    draw_tesselation: bool = True,
    draw_contours: bool = True,
    draw_irises: bool = True,
) -> np.ndarray:
    """Return a copy of ``bgr_frame`` annotated with MediaPipe face mesh overlays."""
    annotated = bgr_frame.copy()
    if not detection.face_detected:
        return annotated

    connections_cls = vision.FaceLandmarksConnections
    draw_fn = vision.drawing_utils.draw_landmarks
    styles = vision.drawing_styles

    for face in detection.faces:
        if draw_tesselation:
            draw_fn(
                image=annotated,
                landmark_list=face.landmarks,
                connections=connections_cls.FACE_LANDMARKS_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=styles.get_default_face_mesh_tesselation_style(),
                is_drawing_landmarks=False,
            )
        if draw_contours:
            draw_fn(
                image=annotated,
                landmark_list=face.landmarks,
                connections=connections_cls.FACE_LANDMARKS_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=styles.get_default_face_mesh_contours_style(),
                is_drawing_landmarks=False,
            )
        if draw_irises:
            iris_style = styles.get_default_face_mesh_iris_connections_style()
            draw_fn(
                image=annotated,
                landmark_list=face.landmarks,
                connections=connections_cls.FACE_LANDMARKS_LEFT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=iris_style,
                is_drawing_landmarks=False,
            )
            draw_fn(
                image=annotated,
                landmark_list=face.landmarks,
                connections=connections_cls.FACE_LANDMARKS_RIGHT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=iris_style,
                is_drawing_landmarks=False,
            )

    return annotated
