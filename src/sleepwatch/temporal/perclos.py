"""Time-based PERCLOS (Percentage of Eyelid Closure) calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sleepwatch.temporal.temporal_tracker import TrackedSample


@dataclass(frozen=True)
class PerclosResult:
    """PERCLOS result over a rolling time window."""

    window_duration_ms: int
    perclos_percent: float | None
    closed_eye_ms: int
    valid_observation_ms: int
    sufficient_data: bool


def calculate_perclos(
    samples: Sequence[TrackedSample],
    ear_close_threshold: float,
    window_duration_ms: int = 30_000,
    min_valid_observation_ms: int = 10_000,
    max_frame_gap_ms: int = 1_000,
    current_timestamp_ms: int | None = None,
) -> PerclosResult:
    """Calculate time-based PERCLOS over ``window_duration_ms``.

    Definition:
        PERCLOS = (Time eyes are closed / Total valid observation time) * 100%

    Rules:
    - Uses elapsed milliseconds between consecutive valid samples, not frame counts.
    - Excludes intervals where either endpoint has no detected face or invalid EAR,
      or where the gap between samples exceeds ``max_frame_gap_ms``.
    - An included interval ``(t_{i-1}, t_i]`` counts as eye closure when
      ``curr.average_ear < ear_close_threshold``.
    - Returns ``perclos_percent=None`` when ``valid_observation_ms`` is below
      ``min_valid_observation_ms`` to prevent misleading values.
    """
    if ear_close_threshold <= 0.0:
        raise ValueError(f"ear_close_threshold must be > 0, got {ear_close_threshold}.")
    if window_duration_ms <= 0:
        raise ValueError(f"window_duration_ms must be > 0, got {window_duration_ms}.")
    if min_valid_observation_ms <= 0:
        raise ValueError(f"min_valid_observation_ms must be > 0, got {min_valid_observation_ms}.")
    if max_frame_gap_ms <= 0:
        raise ValueError(f"max_frame_gap_ms must be > 0, got {max_frame_gap_ms}.")

    if not samples:
        return PerclosResult(
            window_duration_ms=int(window_duration_ms),
            perclos_percent=None,
            closed_eye_ms=0,
            valid_observation_ms=0,
            sufficient_data=False,
        )

    now_ms = int(current_timestamp_ms) if current_timestamp_ms is not None else samples[-1].timestamp_ms
    window_start_ms = now_ms - int(window_duration_ms)

    valid_ms = 0
    closed_ms = 0

    for idx in range(1, len(samples)):
        prev = samples[idx - 1]
        curr = samples[idx]
        raw_dt = curr.timestamp_ms - prev.timestamp_ms
        if raw_dt <= 0 or raw_dt > max_frame_gap_ms:
            continue

        # Exclude periods where face tracking or EAR measurement was missing/invalid
        if (
            not prev.face_detected
            or not curr.face_detected
            or prev.average_ear is None
            or curr.average_ear is None
        ):
            continue

        seg_start = max(prev.timestamp_ms, window_start_ms)
        seg_end = min(curr.timestamp_ms, now_ms)
        dt = seg_end - seg_start
        if dt <= 0:
            continue

        valid_ms += dt
        if curr.average_ear < ear_close_threshold:
            closed_ms += dt

    sufficient = valid_ms >= min_valid_observation_ms and valid_ms > 0
    perclos_pct = (closed_ms / float(valid_ms) * 100.0) if sufficient else None

    return PerclosResult(
        window_duration_ms=int(window_duration_ms),
        perclos_percent=perclos_pct,
        closed_eye_ms=closed_ms,
        valid_observation_ms=valid_ms,
        sufficient_data=sufficient,
    )
