"""3D-to-2D geometric head pose estimation (pitch, yaw, roll) via OpenCV solvePnP."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from sleepwatch.config import HEAD_POSE_LANDMARK_INDICES

# Canonical 3D face model points aligned with OpenCV camera coordinates at neutral pose:
#   +X = image right, +Y = image down, +Z = deeper into the scene (away from camera)
# Landmark order matches HEAD_POSE_LANDMARK_INDICES = (1, 152, 33, 263, 61, 291):
#   1   : Nose tip
#   152 : Chin
#   33  : Image-left eye outer corner
#   263 : Image-right eye outer corner
#   61  : Image-left mouth corner
#   291 : Image-right mouth corner
CANONICAL_3D_FACE_MODEL = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, 330.0, 65.0),
        (-225.0, -170.0, 135.0),
        (225.0, -170.0, 135.0),
        (-150.0, 150.0, 125.0),
        (150.0, 150.0, 125.0),
    ],
    dtype=np.float64,
)

MIN_LANDMARK_SPREAD_PX = 1.0


@dataclass(frozen=True)
class HeadPoseResult:
    """Estimated Euler head rotation angles in degrees and validity metadata.

    Coordinate convention & angle signs (relative to camera at neutral pose ~0 deg):
    - **pitch**: negative (< 0) when nodding / looking down; positive (> 0) when looking up.
    - **yaw**: positive (> 0) when nose turns toward image-left; negative (< 0) toward image-right.
    - **roll**: positive (> 0) for clockwise head tilt in the image; negative (< 0) counter-clockwise.
    """

    pitch: float | None
    yaw: float | None
    roll: float | None
    valid: bool
    reason: str | None = None


def _rotation_matrix_to_euler_degrees(rotation_matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix into (pitch, yaw, roll) Euler angles in degrees."""
    sy = math.sqrt(
        float(rotation_matrix[0, 0]) ** 2 + float(rotation_matrix[1, 0]) ** 2
    )
    singular = sy < 1e-6

    if not singular:
        pitch_rad = math.atan2(float(rotation_matrix[2, 1]), float(rotation_matrix[2, 2]))
        yaw_rad = math.atan2(-float(rotation_matrix[2, 0]), sy)
        roll_rad = math.atan2(float(rotation_matrix[1, 0]), float(rotation_matrix[0, 0]))
    else:
        pitch_rad = math.atan2(-float(rotation_matrix[1, 2]), float(rotation_matrix[1, 1]))
        yaw_rad = math.atan2(-float(rotation_matrix[2, 0]), sy)
        roll_rad = 0.0

    return (
        math.degrees(pitch_rad),
        math.degrees(yaw_rad),
        math.degrees(roll_rad),
    )


def estimate_head_pose(
    landmarks: Sequence[Any],
    frame_width: int,
    frame_height: int,
    landmark_indices: Sequence[int] = HEAD_POSE_LANDMARK_INDICES,
) -> HeadPoseResult:
    """Estimate head pose (pitch, yaw, roll in degrees) using OpenCV ``solvePnP``.

    Converts normalized MediaPipe landmarks into pixel coordinates using ``frame_width``
    and ``frame_height`` and solves the perspective-n-point problem against
    ``CANONICAL_3D_FACE_MODEL`` using an approximate pinhole camera matrix.

    Returns ``HeadPoseResult(..., valid=False)`` with ``None`` angles whenever landmarks
    are missing, degenerate, behind the camera (``tz <= 0``), or ``solvePnP`` fails.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"frame_width and frame_height must be positive, got {frame_width}x{frame_height}."
        )
    if len(landmark_indices) != len(CANONICAL_3D_FACE_MODEL):
        raise ValueError(
            f"Expected {len(CANONICAL_3D_FACE_MODEL)} landmark indices, got {len(landmark_indices)}."
        )
    if not landmarks:
        return HeadPoseResult(pitch=None, yaw=None, roll=None, valid=False, reason="no_landmarks")

    pixel_points: list[tuple[float, float]] = []
    for idx in landmark_indices:
        if idx < 0 or idx >= len(landmarks):
            return HeadPoseResult(
                pitch=None, yaw=None, roll=None, valid=False, reason="insufficient_landmarks"
            )
        lm = landmarks[idx]
        try:
            nx = float(lm.x)
            ny = float(lm.y)
        except AttributeError:
            return HeadPoseResult(
                pitch=None, yaw=None, roll=None, valid=False, reason="invalid_landmark_object"
            )
        if not (math.isfinite(nx) and math.isfinite(ny)):
            return HeadPoseResult(
                pitch=None, yaw=None, roll=None, valid=False, reason="non_finite_landmark"
            )
        pixel_points.append((nx * float(frame_width), ny * float(frame_height)))

    image_points = np.array(pixel_points, dtype=np.float64)
    if (
        float(np.ptp(image_points[:, 0])) < MIN_LANDMARK_SPREAD_PX
        or float(np.ptp(image_points[:, 1])) < MIN_LANDMARK_SPREAD_PX
    ):
        return HeadPoseResult(
            pitch=None, yaw=None, roll=None, valid=False, reason="degenerate_points"
        )

    focal_length = float(frame_width)
    center_x = float(frame_width) / 2.0
    center_y = float(frame_height) / 2.0
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center_x],
            [0.0, focal_length, center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            CANONICAL_3D_FACE_MODEL,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return HeadPoseResult(
            pitch=None, yaw=None, roll=None, valid=False, reason="solve_pnp_error"
        )

    if (
        not success
        or rotation_vector is None
        or translation_vector is None
        or not np.all(np.isfinite(rotation_vector))
        or not np.all(np.isfinite(translation_vector))
    ):
        return HeadPoseResult(
            pitch=None, yaw=None, roll=None, valid=False, reason="solve_pnp_failed"
        )

    # Reject solutions placed behind the camera (z <= 0)
    if float(translation_vector[2, 0]) <= 0.0:
        return HeadPoseResult(
            pitch=None, yaw=None, roll=None, valid=False, reason="behind_camera"
        )

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    pitch, yaw, roll = _rotation_matrix_to_euler_degrees(rotation_matrix)

    if not (math.isfinite(pitch) and math.isfinite(yaw) and math.isfinite(roll)):
        return HeadPoseResult(
            pitch=None, yaw=None, roll=None, valid=False, reason="non_finite_angles"
        )

    return HeadPoseResult(pitch=pitch, yaw=yaw, roll=roll, valid=True, reason=None)
