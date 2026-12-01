"""Timestamp-based blink and prolonged eye-closure detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import TemporalConfig
from sleepwatch.temporal.temporal_tracker import TrackedSample


@dataclass(frozen=True)
class BlinkEvent:
    """Completed normal blink event measured in milliseconds."""

    start_timestamp_ms: int
    end_timestamp_ms: int
    duration_ms: int
    min_ear: float


@dataclass(frozen=True)
class ProlongedClosureEvent:
    """Completed prolonged eye-closure episode (longer than a normal blink)."""

    start_timestamp_ms: int
    end_timestamp_ms: int
    duration_ms: int
    min_ear: float


@dataclass(frozen=True)
class BlinkDetectorState:
    """Instantaneous eye-closure and blink status returned after updating one frame."""

    timestamp_ms: int
    ear_close_threshold: float
    ear_reopen_threshold: float
    eyes_closed: bool
    active_closure_duration_ms: int
    is_prolonged_closure: bool
    new_blink: BlinkEvent | None
    new_prolonged_closure: ProlongedClosureEvent | None


class BlinkDetector:
    """Detects normal blinks and prolonged eye closures from EAR over time.

    Uses personalized EAR thresholds derived from ``CalibrationBaseline`` when
    available, falls back cleanly when uncalibrated, and safely aborts any
    open-ended closure on missing-face or stale-gap interruptions so missing faces
    are never mistaken for closed eyes.
    """

    def __init__(
        self,
        baseline: CalibrationBaseline | None = None,
        config: TemporalConfig | None = None,
        ear_close_threshold: float | None = None,
    ) -> None:
        self.config = config or TemporalConfig()
        if ear_close_threshold is not None:
            if ear_close_threshold <= 0.0:
                raise ValueError("ear_close_threshold must be > 0.")
            self.ear_close_threshold = float(ear_close_threshold)
            self.ear_reopen_threshold = float(
                ear_close_threshold * (self.config.ear_reopen_ratio / self.config.ear_close_ratio)
            )
        elif baseline is not None:
            self.ear_close_threshold = baseline.ear * self.config.ear_close_ratio
            self.ear_reopen_threshold = baseline.ear * self.config.ear_reopen_ratio
        else:
            self.ear_close_threshold = self.config.default_ear_close_threshold
            self.ear_reopen_threshold = float(
                self.ear_close_threshold
                * (self.config.ear_reopen_ratio / self.config.ear_close_ratio)
            )

        self._eyes_closed: bool = False
        self._closure_start_ms: int | None = None
        self._min_ear: float = float("inf")
        self._last_valid_timestamp_ms: int | None = None
        self._last_blink_end_ms: int | None = None

        self._blinks: deque[BlinkEvent] = deque()
        self._prolonged_closures: deque[ProlongedClosureEvent] = deque()

    def reset(self) -> None:
        """Reset detector state and event history."""
        self._eyes_closed = False
        self._closure_start_ms = None
        self._min_ear = float("inf")
        self._last_valid_timestamp_ms = None
        self._last_blink_end_ms = None
        self._blinks.clear()
        self._prolonged_closures.clear()

    def _abort_active_closure(self) -> None:
        self._eyes_closed = False
        self._closure_start_ms = None
        self._min_ear = float("inf")

    def _prune_events(self, now_ms: int) -> None:
        cutoff = now_ms - self.config.max_history_ms
        while self._blinks and self._blinks[0].end_timestamp_ms < cutoff:
            self._blinks.popleft()
        while self._prolonged_closures and self._prolonged_closures[0].end_timestamp_ms < cutoff:
            self._prolonged_closures.popleft()

    def update(self, sample: TrackedSample) -> BlinkDetectorState:
        """Update blink/closure state with one sanitized TrackedSample."""
        ts = sample.timestamp_ms
        new_blink: BlinkEvent | None = None
        new_prolonged: ProlongedClosureEvent | None = None

        # Check stale time gap first
        if (
            self._last_valid_timestamp_ms is not None
            and (ts - self._last_valid_timestamp_ms) > self.config.max_frame_gap_ms
        ):
            self._abort_active_closure()

        # Missing face or invalid EAR must never count as closed eyes
        if not sample.face_detected or sample.average_ear is None:
            self._abort_active_closure()
            self._prune_events(ts)
            return BlinkDetectorState(
                timestamp_ms=ts,
                ear_close_threshold=self.ear_close_threshold,
                ear_reopen_threshold=self.ear_reopen_threshold,
                eyes_closed=False,
                active_closure_duration_ms=0,
                is_prolonged_closure=False,
                new_blink=None,
                new_prolonged_closure=None,
            )

        ear = sample.average_ear
        self._last_valid_timestamp_ms = ts

        if not self._eyes_closed:
            if ear < self.ear_close_threshold:
                self._eyes_closed = True
                self._closure_start_ms = ts
                self._min_ear = ear
        else:
            assert self._closure_start_ms is not None
            if ear >= self.ear_reopen_threshold:
                duration_ms = ts - self._closure_start_ms
                if duration_ms >= self.config.prolonged_closure_duration_ms:
                    new_prolonged = ProlongedClosureEvent(
                        start_timestamp_ms=self._closure_start_ms,
                        end_timestamp_ms=ts,
                        duration_ms=duration_ms,
                        min_ear=self._min_ear,
                    )
                    self._prolonged_closures.append(new_prolonged)
                elif (
                    self.config.min_blink_duration_ms
                    <= duration_ms
                    <= self.config.max_blink_duration_ms
                ):
                    can_count = (
                        self._last_blink_end_ms is None
                        or (self._closure_start_ms - self._last_blink_end_ms)
                        >= self.config.min_inter_blink_ms
                    )
                    if can_count:
                        new_blink = BlinkEvent(
                            start_timestamp_ms=self._closure_start_ms,
                            end_timestamp_ms=ts,
                            duration_ms=duration_ms,
                            min_ear=self._min_ear,
                        )
                        self._blinks.append(new_blink)
                        self._last_blink_end_ms = ts

                self._abort_active_closure()
            else:
                self._min_ear = min(self._min_ear, ear)

        active_ms = (
            max(0, ts - self._closure_start_ms)
            if self._eyes_closed and self._closure_start_ms is not None
            else 0
        )
        is_prolonged = active_ms >= self.config.prolonged_closure_duration_ms
        self._prune_events(ts)

        return BlinkDetectorState(
            timestamp_ms=ts,
            ear_close_threshold=self.ear_close_threshold,
            ear_reopen_threshold=self.ear_reopen_threshold,
            eyes_closed=self._eyes_closed,
            active_closure_duration_ms=active_ms,
            is_prolonged_closure=is_prolonged,
            new_blink=new_blink,
            new_prolonged_closure=new_prolonged,
        )

    def get_blinks_in_window(self, window_ms: int, now_ms: int) -> list[BlinkEvent]:
        """Return completed blinks whose end timestamp falls inside ``(now_ms - window_ms, now_ms]``."""
        cutoff = now_ms - int(window_ms)
        return [b for b in self._blinks if cutoff < b.end_timestamp_ms <= now_ms]

    def get_prolonged_closures_in_window(
        self, window_ms: int, now_ms: int
    ) -> list[ProlongedClosureEvent]:
        """Return completed prolonged eye-closure episodes ending inside ``(now_ms - window_ms, now_ms]``."""
        cutoff = now_ms - int(window_ms)
        return [p for p in self._prolonged_closures if cutoff < p.end_timestamp_ms <= now_ms]
