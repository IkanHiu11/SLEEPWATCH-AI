"""Temporal head-nod detection relative to calibrated neutral head pitch."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import TemporalConfig
from sleepwatch.temporal.temporal_tracker import TrackedSample


@dataclass(frozen=True)
class HeadNodEvent:
    """Completed downward head-nod cycle (drop below neutral followed by recovery)."""

    start_timestamp_ms: int
    end_timestamp_ms: int
    duration_ms: int
    min_pitch_delta_deg: float


@dataclass(frozen=True)
class HeadNodDetectorState:
    """Instantaneous head-nod tracking state for one frame."""

    timestamp_ms: int
    pitch_delta_deg: float | None
    is_head_down: bool
    active_down_duration_ms: int
    pose_reliable: bool
    new_head_nod: HeadNodEvent | None


class HeadNodDetector:
    """Detects head nods using downward pitch drops relative to neutral calibration.

    Pitch sign convention (verified in Phase 2):
        Negative pitch change (``pitch - baseline.pitch < 0``) corresponds to nodding
        or tilting the head downward.
    """

    def __init__(
        self,
        baseline: CalibrationBaseline | None = None,
        config: TemporalConfig | None = None,
        neutral_pitch_deg: float | None = None,
        neutral_yaw_deg: float | None = None,
    ) -> None:
        self.config = config or TemporalConfig()
        if neutral_pitch_deg is not None:
            self.neutral_pitch_deg = float(neutral_pitch_deg)
        elif baseline is not None:
            self.neutral_pitch_deg = float(baseline.pitch)
        else:
            self.neutral_pitch_deg = 0.0

        if neutral_yaw_deg is not None:
            self.neutral_yaw_deg = float(neutral_yaw_deg)
        elif baseline is not None:
            self.neutral_yaw_deg = float(baseline.yaw)
        else:
            self.neutral_yaw_deg = 0.0

        self._down_start_ms: int | None = None
        self._min_pitch_delta_deg: float = 0.0
        self._cooldown_until_ms: int = -1
        self._last_valid_timestamp_ms: int | None = None
        self._events: deque[HeadNodEvent] = deque()

    def reset(self) -> None:
        """Reset head-nod state and recorded nod history."""
        self._down_start_ms = None
        self._min_pitch_delta_deg = 0.0
        self._cooldown_until_ms = -1
        self._last_valid_timestamp_ms = None
        self._events.clear()

    def _clear_active_drop(self) -> None:
        self._down_start_ms = None
        self._min_pitch_delta_deg = 0.0

    def _prune_events(self, now_ms: int) -> None:
        cutoff = now_ms - self.config.max_history_ms
        while self._events and self._events[0].end_timestamp_ms < cutoff:
            self._events.popleft()

    def update(self, sample: TrackedSample) -> HeadNodDetectorState:
        """Update head-nod detector with one sanitized TrackedSample."""
        ts = sample.timestamp_ms
        new_nod: HeadNodEvent | None = None

        if (
            self._last_valid_timestamp_ms is not None
            and (ts - self._last_valid_timestamp_ms) > self.config.max_frame_gap_ms
        ):
            self._clear_active_drop()

        # Ignore missing faces, invalid pose, or extreme sideways yaw
        if (
            not sample.face_detected
            or sample.pitch is None
            or sample.yaw is None
            or sample.roll is None
            or abs(sample.yaw - self.neutral_yaw_deg) > self.config.max_reliable_yaw_deg
        ):
            self._clear_active_drop()
            self._prune_events(ts)
            return HeadNodDetectorState(
                timestamp_ms=ts,
                pitch_delta_deg=None,
                is_head_down=False,
                active_down_duration_ms=0,
                pose_reliable=False,
                new_head_nod=None,
            )

        self._last_valid_timestamp_ms = ts
        pitch_delta = sample.pitch - self.neutral_pitch_deg
        down_thresh = -self.config.head_nod_pitch_drop_deg
        recovery_thresh = -self.config.head_nod_recovery_deg

        if self._down_start_ms is None:
            if ts >= self._cooldown_until_ms and pitch_delta <= down_thresh:
                self._down_start_ms = ts
                self._min_pitch_delta_deg = pitch_delta
        else:
            if pitch_delta >= recovery_thresh:
                duration_ms = ts - self._down_start_ms
                if (
                    self.config.head_nod_min_duration_ms
                    <= duration_ms
                    <= self.config.head_nod_max_duration_ms
                ):
                    new_nod = HeadNodEvent(
                        start_timestamp_ms=self._down_start_ms,
                        end_timestamp_ms=ts,
                        duration_ms=duration_ms,
                        min_pitch_delta_deg=self._min_pitch_delta_deg,
                    )
                    self._events.append(new_nod)
                    self._cooldown_until_ms = ts + self.config.head_nod_cooldown_ms
                self._clear_active_drop()
            else:
                self._min_pitch_delta_deg = min(self._min_pitch_delta_deg, pitch_delta)

        active_down_ms = max(0, ts - self._down_start_ms) if self._down_start_ms is not None else 0
        self._prune_events(ts)

        return HeadNodDetectorState(
            timestamp_ms=ts,
            pitch_delta_deg=pitch_delta,
            is_head_down=self._down_start_ms is not None,
            active_down_duration_ms=active_down_ms,
            pose_reliable=True,
            new_head_nod=new_nod,
        )

    def get_head_nods_in_window(self, window_ms: int, now_ms: int) -> list[HeadNodEvent]:
        """Return completed head-nod events whose end falls inside ``(now_ms - window_ms, now_ms]``."""
        cutoff = now_ms - int(window_ms)
        return [e for e in self._events if cutoff < e.end_timestamp_ms <= now_ms]
