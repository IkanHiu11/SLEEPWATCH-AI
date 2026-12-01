"""Geometric Mouth Aspect Ratio (MAR) calculation from facial landmarks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from sleepwatch.config import MOUTH_HORIZONTAL_INDICES, MOUTH_VERTICAL_PAIRS

MIN_MOUTH_WIDTH = 1e-6


@dataclass(frozen=True)
class MouthFeatures:
    """Geometric MAR measurement for a single frame."""

    mar: float | None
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


def calculate_mar(
    landmarks: Sequence[Any],
    horizontal_indices: tuple[int, int] = MOUTH_HORIZONTAL_INDICES,
    vertical_pairs: Sequence[tuple[int, int]] = MOUTH_VERTICAL_PAIRS,
) -> float | None:
    """Calculate the Mouth Aspect Ratio (MAR) from MediaPipe lip landmarks.

    In MediaPipe's canonical face mesh, landmarks ``82`` and ``312`` are both on the
    upper inner lip (left-center and right-center of landmark ``13``), while ``87`` and
    ``317`` are their matching points directly across on the lower inner lip (on each side
    of landmark ``14``). Pairing ``(82, 87)``, ``(13, 14)``, and ``(312, 317)`` gives
    true vertical mouth opening distances across the inner lip contour:

        MAR = mean(distance(upper_i, lower_i)) / distance(corner_left, corner_right)

    where corners default to ``(61, 291)``.

    Note:
        MAR is strictly a geometric mouth-opening ratio. It does NOT classify yawning vs.
        talking yet; temporal separation of talking and yawning belongs to Phase 3.
        Returns ``None`` if landmarks are invalid or mouth width is zero.
    """
    if len(horizontal_indices) != 2:
        raise ValueError(f"horizontal_indices must contain 2 indices, got {len(horizontal_indices)}.")
    if not vertical_pairs:
        raise ValueError("vertical_pairs must contain at least one (upper, lower) landmark pair.")
    if not landmarks:
        return None

    left_corner = _get_xy(landmarks, horizontal_indices[0])
    right_corner = _get_xy(landmarks, horizontal_indices[1])
    if left_corner is None or right_corner is None:
        return None

    mouth_width = _euclidean_distance_2d(left_corner, right_corner)
    if mouth_width <= MIN_MOUTH_WIDTH:
        return None

    vertical_distances: list[float] = []
    for upper_idx, lower_idx in vertical_pairs:
        upper_pt = _get_xy(landmarks, upper_idx)
        lower_pt = _get_xy(landmarks, lower_idx)
        if upper_pt is None or lower_pt is None:
            return None
        vertical_distances.append(_euclidean_distance_2d(upper_pt, lower_pt))

    mar = (sum(vertical_distances) / len(vertical_distances)) / mouth_width
    return mar if math.isfinite(mar) else None


def calculate_mouth_features(
    landmarks: Sequence[Any],
    horizontal_indices: tuple[int, int] = MOUTH_HORIZONTAL_INDICES,
    vertical_pairs: Sequence[tuple[int, int]] = MOUTH_VERTICAL_PAIRS,
) -> MouthFeatures:
    """Calculate structured MouthFeatures (MAR and validity flag) from landmarks."""
    mar = calculate_mar(
        landmarks,
        horizontal_indices=horizontal_indices,
        vertical_pairs=vertical_pairs,
    )
    return MouthFeatures(mar=mar, valid=(mar is not None))
