"""Per-frame feature integration combining EAR, MAR, and Head Pose."""

from __future__ import annotations

from dataclasses import dataclass

from sleepwatch.face_landmarker import FaceLandmarkerOutput
from sleepwatch.features.eye_features import calculate_eye_features
from sleepwatch.features.head_pose import estimate_head_pose
from sleepwatch.features.mouth_features import calculate_mouth_features


@dataclass(frozen=True)
class FrameFeatures:
    """Structured geometric measurements extracted from one video frame.

    Any missing or invalid measurement is stored as ``None`` rather than a placeholder
    number so downstream calibration and temporal stages never confuse lost tracking
    with closed eyes or a dropped head.
    """

    timestamp_ms: int
    face_detected: bool
    left_ear: float | None
    right_ear: float | None
    average_ear: float | None
    mar: float | None
    pitch: float | None
    yaw: float | None
    roll: float | None

    @property
    def is_complete(self) -> bool:
        """Return True only when a face was detected and all metrics are valid."""
        return (
            self.face_detected
            and self.left_ear is not None
            and self.right_ear is not None
            and self.average_ear is not None
            and self.mar is not None
            and self.pitch is not None
            and self.yaw is not None
            and self.roll is not None
        )


class FeatureExtractor:
    """Stateless geometric feature extractor independent of webcam/video I/O."""

    def extract(
        self,
        detection: FaceLandmarkerOutput,
        frame_width: int,
        frame_height: int,
    ) -> FrameFeatures:
        """Extract EAR, MAR, and head pose from a FaceLandmarkerOutput."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(
                f"frame_width and frame_height must be positive, got {frame_width}x{frame_height}."
            )

        primary_face = detection.primary_face
        if not detection.face_detected or primary_face is None:
            return FrameFeatures(
                timestamp_ms=detection.timestamp_ms,
                face_detected=False,
                left_ear=None,
                right_ear=None,
                average_ear=None,
                mar=None,
                pitch=None,
                yaw=None,
                roll=None,
            )

        landmarks = primary_face.landmarks
        eye_res = calculate_eye_features(landmarks)
        mouth_res = calculate_mouth_features(landmarks)
        pose_res = estimate_head_pose(landmarks, frame_width=frame_width, frame_height=frame_height)

        return FrameFeatures(
            timestamp_ms=detection.timestamp_ms,
            face_detected=True,
            left_ear=eye_res.left_ear,
            right_ear=eye_res.right_ear,
            average_ear=eye_res.average_ear,
            mar=mouth_res.mar,
            pitch=pose_res.pitch if pose_res.valid else None,
            yaw=pose_res.yaw if pose_res.valid else None,
            roll=pose_res.roll if pose_res.valid else None,
        )
