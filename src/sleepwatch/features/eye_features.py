"""Geometric Eye Aspect Ratio (EAR) calculation from facial landmarks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from sleepwatch.config import LEFT_EYE_EAR_INDICES, RIGHT_EYE_EAR_INDICES

MIN_HORIZONTAL_DISTANCE = 1e-6


@dataclass(frozen=True)
class EyeFeatures:
    """Left, right, and average geometric EAR measurements for a single frame."""

    left_ear: float | None
    right_ear: float | None
    average_ear: float | None
    valid: bool


def _get_xy(landmarks: Sequence[Any], index: int) -> tuple[float, float] | None:
    """Return finite (x, y) coordinates for ``index`` or None if unavailable/invalid."""
    if index < 0 or index >= len(landmarks):
        return None
    point = landmarks[index]
    try:
        x = float(point.x)
        y = float(point.y)
    except AttributeError:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _euclidean_distance_2d(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Compute 2D Euclidean distance between two (x, y) points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_ear(
    landmarks: Sequence[Any],
    eye_indices: Sequence[int] = RIGHT_EYE_EAR_INDICES,
) -> float | None:
    """Calculate the 6-point Eye Aspect Ratio (EAR) for a single eye.

    Formula:
        EAR = (distance(p2, p6) + distance(p3, p5)) / (2 * distance(p1, p4))

    where ``eye_indices`` orders points as ``[p1, p2, p3, p4, p5, p6]``:
    - ``p1``, ``p4``: horizontal eye corners
    - ``p2``, ``p3``: upper eyelid points
    - ``p6``, ``p5``: matching lower eyelid points

    Interpretation:
    - **High EAR** (typically ~0.25–0.40, varying by person): the eye is open because
      the vertical eyelid separation is large relative to eye width.
    - **Low EAR** (typically ~0.00–0.15): the eyelids are closing or closed (blink or
      prolonged closure). Exact values depend on individual eye shape, so calibration
      is used instead of one universal threshold.

    Note:
        This computes pure geometric EAR from MediaPipe landmarks and never substitutes
        MediaPipe blendshape scores. Returns ``None`` if landmarks are missing/invalid
        or if the horizontal eye width is effectively zero.
    """
    if len(eye_indices) != 6:
        raise ValueError(f"eye_indices must contain exactly 6 landmark indices, got {len(eye_indices)}.")
    if not landmarks:
        return None

    coords: list[tuple[float, float]] = []
    for idx in eye_indices:
        pt = _get_xy(landmarks, idx)
        if pt is None:
            return None
        coords.append(pt)

    p1, p2, p3, p4, p5, p6 = coords
    horizontal = _euclidean_distance_2d(p1, p4)
    if horizontal <= MIN_HORIZONTAL_DISTANCE:
        return None

    vertical_1 = _euclidean_distance_2d(p2, p6)
    vertical_2 = _euclidean_distance_2d(p3, p5)
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear if math.isfinite(ear) else None


def calculate_eye_features(
    landmarks: Sequence[Any],
    right_eye_indices: Sequence[int] = RIGHT_EYE_EAR_INDICES,
    left_eye_indices: Sequence[int] = LEFT_EYE_EAR_INDICES,
) -> EyeFeatures:
    """Calculate left EAR, right EAR, and average EAR from facial landmarks."""
    left_ear = calculate_ear(landmarks, eye_indices=left_eye_indices)
    right_ear = calculate_ear(landmarks, eye_indices=right_eye_indices)

    if left_ear is not None and right_ear is not None:
        avg_ear: float | None = (left_ear + right_ear) / 2.0
        valid = True
    else:
        avg_ear = None
        valid = False

    return EyeFeatures(
        left_ear=left_ear,
        right_ear=right_ear,
        average_ear=avg_ear,
        valid=valid,
    )
