"""Temporal possible-yawn detection based on sustained MAR elevation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import TemporalConfig
from sleepwatch.temporal.temporal_tracker import TrackedSample


@dataclass
class PossibleYawnEvent:
    """A sustained wide mouth-opening event flagged as a possible yawn.

    Note: Talking, singing, or laughing can occasionally produce elevated MAR, so
    this represents a *possible* yawn rather than a confirmed yawn.
    """

    start_timestamp_ms: int
    end_timestamp_ms: int
    duration_ms: int
    peak_mar: float
    trigger_timestamp_ms: int | None = None


@dataclass(frozen=True)
class YawnDetectorState:
    """Current mouth-opening / possible-yawn status for one frame."""

    timestamp_ms: int
    mar_threshold: float
    mouth_open_above_threshold: bool
    active_open_duration_ms: int
    in_cooldown: bool
    new_possible_yawn: PossibleYawnEvent | None


class YawnDetector:
    """Detects possible yawning events from sustained MAR above threshold."""

    def __init__(
        self,
        baseline: CalibrationBaseline | None = None,
        config: TemporalConfig | None = None,
        mar_threshold: float | None = None,
    ) -> None:
        self.config = config or TemporalConfig()
        if mar_threshold is not None:
            if mar_threshold <= 0.0:
                raise ValueError("mar_threshold must be > 0.")
            self.mar_threshold = float(mar_threshold)
        elif baseline is not None:
            self.mar_threshold = baseline.mar + self.config.yawn_mar_delta_threshold
        else:
            self.mar_threshold = self.config.default_mar_yawn_threshold

        self.mar_close_threshold = self.mar_threshold * self.config.yawn_reopen_ratio

        self._open_start_ms: int | None = None
        self._peak_mar: float = 0.0
        self._active_event: PossibleYawnEvent | None = None
        self._cooldown_until_ms: int = -1
        self._last_valid_timestamp_ms: int | None = None
        self._events: deque[PossibleYawnEvent] = deque()

    def reset(self) -> None:
        """Clear detector state and recorded possible-yawn events."""
        self._open_start_ms = None
        self._peak_mar = 0.0
        self._active_event = None
        self._cooldown_until_ms = -1
        self._last_valid_timestamp_ms = None
        self._events.clear()

    def _reset_candidate(self) -> None:
        self._open_start_ms = None
        self._peak_mar = 0.0
        self._active_event = None

    def _prune_events(self, now_ms: int) -> None:
        cutoff = now_ms - self.config.max_history_ms
        while self._events and self._events[0].end_timestamp_ms < cutoff:
            self._events.popleft()

    def update(self, sample: TrackedSample) -> YawnDetectorState:
        """Update possible-yawn state using one sanitized TrackedSample."""
        ts = sample.timestamp_ms
        new_event: PossibleYawnEvent | None = None

        if (
            self._last_valid_timestamp_ms is not None
            and (ts - self._last_valid_timestamp_ms) > self.config.max_frame_gap_ms
        ):
            self._reset_candidate()

        if not sample.face_detected or sample.mar is None:
            if self._active_event is not None:
                self._cooldown_until_ms = ts + self.config.yawn_cooldown_ms
            self._reset_candidate()
            self._prune_events(ts)
            return YawnDetectorState(
                timestamp_ms=ts,
                mar_threshold=self.mar_threshold,
                mouth_open_above_threshold=False,
                active_open_duration_ms=0,
                in_cooldown=ts < self._cooldown_until_ms,
                new_possible_yawn=None,
            )

        mar = sample.mar
        self._last_valid_timestamp_ms = ts
        in_cooldown = ts < self._cooldown_until_ms

        if self._open_start_ms is None:
            if not in_cooldown and mar >= self.mar_threshold:
                self._open_start_ms = ts
                self._peak_mar = mar
                self._active_event = None
        else:
            if mar < self.mar_close_threshold:
                if self._active_event is not None:
                    self._active_event.end_timestamp_ms = ts
                    self._active_event.duration_ms = ts - self._active_event.start_timestamp_ms
                    self._active_event.peak_mar = max(self._active_event.peak_mar, self._peak_mar)
                    self._cooldown_until_ms = ts + self.config.yawn_cooldown_ms
                self._reset_candidate()
            else:
                self._peak_mar = max(self._peak_mar, mar)
                duration_ms = ts - self._open_start_ms
                if self._active_event is not None:
                    self._active_event.end_timestamp_ms = ts
                    self._active_event.duration_ms = duration_ms
                    self._active_event.peak_mar = max(self._active_event.peak_mar, self._peak_mar)
                elif duration_ms >= self.config.yawn_min_duration_ms:
                    event = PossibleYawnEvent(
                        start_timestamp_ms=self._open_start_ms,
                        end_timestamp_ms=ts,
                        duration_ms=duration_ms,
                        peak_mar=self._peak_mar,
                        trigger_timestamp_ms=ts,
                    )
                    self._active_event = event
                    self._events.append(event)
                    new_event = event

        active_ms = max(0, ts - self._open_start_ms) if self._open_start_ms is not None else 0
        self._prune_events(ts)

        return YawnDetectorState(
            timestamp_ms=ts,
            mar_threshold=self.mar_threshold,
            mouth_open_above_threshold=self._open_start_ms is not None,
            active_open_duration_ms=active_ms,
            in_cooldown=ts < self._cooldown_until_ms,
            new_possible_yawn=new_event,
        )

    def get_possible_yawns_in_window(
        self, window_ms: int, now_ms: int
    ) -> list[PossibleYawnEvent]:
        """Return possible yawn events attributed exclusively to ``(now_ms - window_ms, now_ms]``."""
        cutoff = now_ms - int(window_ms)
        return [
            e
            for e in self._events
            if cutoff
            < (e.trigger_timestamp_ms if e.trigger_timestamp_ms is not None else e.end_timestamp_ms)
            <= now_ms
        ]
