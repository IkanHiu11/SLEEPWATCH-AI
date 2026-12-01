"""Time-based rolling history tracker for Phase 2 FrameFeatures."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

from sleepwatch.features.feature_extractor import FrameFeatures


def _clean_finite(value: float | None) -> float | None:
    """Return float(value) if non-None and finite, otherwise None."""
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


@dataclass(frozen=True)
class TrackedSample:
    """Sanitized frame record stored in the rolling temporal buffer."""

    timestamp_ms: int
    face_detected: bool
    average_ear: float | None
    mar: float | None
    pitch: float | None
    yaw: float | None
    roll: float | None

    @classmethod
    def from_frame_features(cls, features: FrameFeatures) -> TrackedSample:
        """Convert FrameFeatures into a sanitized TrackedSample."""
        if not features.face_detected:
            return cls(
                timestamp_ms=int(features.timestamp_ms),
                face_detected=False,
                average_ear=None,
                mar=None,
                pitch=None,
                yaw=None,
                roll=None,
            )

        ear = _clean_finite(features.average_ear)
        if ear is not None and ear <= 0.0:
            ear = None

        mar = _clean_finite(features.mar)
        if mar is not None and mar < 0.0:
            mar = None

        pitch = _clean_finite(features.pitch)
        yaw = _clean_finite(features.yaw)
        roll = _clean_finite(features.roll)
        if pitch is None or yaw is None or roll is None:
            pitch = yaw = roll = None

        return cls(
            timestamp_ms=int(features.timestamp_ms),
            face_detected=True,
            average_ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
        )


@dataclass(frozen=True)
class ObservationStats:
    """Time-based observation and missing-face statistics over a rolling window."""

    window_duration_ms: int
    valid_observation_ms: int
    missing_face_ms: int
    total_accounted_ms: int
    missing_face_percentage: float
    last_face_timestamp_ms: int | None
    time_since_last_face_ms: int | None


class TemporalTracker:
    """Maintains a bounded, timestamp-pruned rolling history of TrackedSample objects."""

    def __init__(
        self,
        max_history_ms: int = 60_000,
        max_frame_gap_ms: int = 1_000,
        max_samples: int = 3_600,
    ) -> None:
        if max_history_ms <= 0:
            raise ValueError(f"max_history_ms must be > 0, got {max_history_ms}.")
        if max_frame_gap_ms <= 0:
            raise ValueError(f"max_frame_gap_ms must be > 0, got {max_frame_gap_ms}.")
        if max_samples < 2:
            raise ValueError(f"max_samples must be >= 2, got {max_samples}.")

        self.max_history_ms = int(max_history_ms)
        self.max_frame_gap_ms = int(max_frame_gap_ms)
        self._samples: deque[TrackedSample] = deque(maxlen=int(max_samples))
        self._last_timestamp_ms: int | None = None
        self._last_face_timestamp_ms: int | None = None

    @property
    def sample_count(self) -> int:
        """Return number of samples currently retained in the rolling buffer."""
        return len(self._samples)

    @property
    def latest_timestamp_ms(self) -> int | None:
        """Return the latest recorded timestamp in milliseconds, or None if empty."""
        return self._last_timestamp_ms

    @property
    def last_face_timestamp_ms(self) -> int | None:
        """Return the most recent timestamp when a face was detected."""
        return self._last_face_timestamp_ms

    def reset(self) -> None:
        """Clear all retained samples and timestamp tracking."""
        self._samples.clear()
        self._last_timestamp_ms = None
        self._last_face_timestamp_ms = None

    def add(self, features: FrameFeatures) -> TrackedSample:
        """Sanitize, append, and time-prune one FrameFeatures observation."""
        ts = int(features.timestamp_ms)
        if ts < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {ts}.")
        if self._last_timestamp_ms is not None and ts <= self._last_timestamp_ms:
            raise ValueError(
                f"timestamp_ms must strictly increase (got {ts}, previous was {self._last_timestamp_ms})."
            )

        sample = TrackedSample.from_frame_features(features)
        self._samples.append(sample)
        self._last_timestamp_ms = ts
        if sample.face_detected:
            self._last_face_timestamp_ms = ts

        self._prune_older_than(ts - self.max_history_ms)
        return sample

    def _prune_older_than(self, cutoff_ms: int) -> None:
        """Discard stale samples older than ``cutoff_ms``, keeping at most one boundary anchor."""
        while len(self._samples) > 1 and self._samples[1].timestamp_ms < cutoff_ms:
            self._samples.popleft()
        if self._samples and self._samples[0].timestamp_ms < cutoff_ms - self.max_frame_gap_ms:
            self._samples.popleft()

    def get_window_samples(
        self,
        window_ms: int,
        current_timestamp_ms: int | None = None,
    ) -> list[TrackedSample]:
        """Return samples inside ``[now - window_ms, now]`` (with optional prior anchor)."""
        if window_ms <= 0:
            raise ValueError(f"window_ms must be > 0, got {window_ms}.")
        if not self._samples:
            return []

        now_ms = int(current_timestamp_ms) if current_timestamp_ms is not None else self._samples[-1].timestamp_ms
        cutoff_ms = now_ms - int(window_ms)
        return [
            s for s in self._samples
            if cutoff_ms - self.max_frame_gap_ms <= s.timestamp_ms <= now_ms
        ]

    def compute_observation_stats(
        self,
        window_ms: int,
        current_timestamp_ms: int | None = None,
        samples: Sequence[TrackedSample] | None = None,
    ) -> ObservationStats:
        """Calculate valid observation duration vs. missing-face time using elapsed ms."""
        now_ms = (
            int(current_timestamp_ms)
            if current_timestamp_ms is not None
            else (self._last_timestamp_ms if self._last_timestamp_ms is not None else 0)
        )
        window_start = now_ms - int(window_ms)
        window_samples = (
            samples
            if samples is not None
            else self.get_window_samples(window_ms, current_timestamp_ms=now_ms)
        )

        valid_ms = 0
        missing_ms = 0

        for idx in range(1, len(window_samples)):
            prev = window_samples[idx - 1]
            curr = window_samples[idx]
            raw_dt = curr.timestamp_ms - prev.timestamp_ms
            if raw_dt <= 0 or raw_dt > self.max_frame_gap_ms:
                continue

            seg_start = max(prev.timestamp_ms, window_start)
            seg_end = min(curr.timestamp_ms, now_ms)
            dt = seg_end - seg_start
            if dt <= 0:
                continue

            if prev.face_detected and curr.face_detected:
                valid_ms += dt
            else:
                missing_ms += dt

        total_ms = valid_ms + missing_ms
        missing_pct = (missing_ms / float(total_ms) * 100.0) if total_ms > 0 else 100.0

        time_since_face = (
            max(0, now_ms - self._last_face_timestamp_ms)
            if self._last_face_timestamp_ms is not None
            else None
        )

        return ObservationStats(
            window_duration_ms=int(window_ms),
            valid_observation_ms=valid_ms,
            missing_face_ms=missing_ms,
            total_accounted_ms=total_ms,
            missing_face_percentage=missing_pct,
            last_face_timestamp_ms=self._last_face_timestamp_ms,
            time_since_last_face_ms=time_since_face,
        )
