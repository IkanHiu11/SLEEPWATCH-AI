"""Rolling-window aggregation of temporal facial features and events."""

from __future__ import annotations

from dataclasses import dataclass

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import TemporalConfig
from sleepwatch.temporal.blink_detector import BlinkDetector, BlinkDetectorState
from sleepwatch.temporal.head_nod_detector import HeadNodDetector, HeadNodDetectorState
from sleepwatch.temporal.perclos import PerclosResult, calculate_perclos
from sleepwatch.temporal.temporal_tracker import ObservationStats, TemporalTracker
from sleepwatch.temporal.yawn_detector import YawnDetector, YawnDetectorState


def clip_interval_to_window(
    start_ms: int,
    end_ms: int,
    cutoff_ms: int,
    now_ms: int,
) -> int:
    """Return milliseconds of ``[start_ms, end_ms]`` overlapping ``[cutoff_ms, now_ms]``."""
    return max(0, min(int(end_ms), int(now_ms)) - max(int(start_ms), int(cutoff_ms)))


@dataclass(frozen=True)
class WindowSummary:
    """Aggregated temporal measurements and event counts over one rolling window.

    Note: ``mean_pitch_deviation_deg`` is signed relative to baseline pitch, whereas
    ``mean_abs_yaw_deviation_deg`` and ``mean_abs_roll_deviation_deg`` are unsigned
    absolute magnitudes (distinct from ML schema signed ``relative_yaw_deg`` /
    ``relative_roll_deg`` computed by ``build_feature_vector``).
    """

    timestamp_ms: int
    window_duration_ms: int
    average_ear: float | None
    average_mar: float | None
    perclos: float | None
    blink_count: int
    blink_rate_per_min: float | None
    average_blink_duration_ms: float | None
    prolonged_closure_count: int
    active_closure_duration_ms: int
    possible_yawn_count: int
    head_nod_count: int
    active_head_down_ms: int
    mean_pitch_deviation_deg: float | None
    mean_abs_yaw_deviation_deg: float | None
    mean_abs_roll_deviation_deg: float | None
    valid_observation_ms: int
    missing_face_ms: int
    missing_face_percentage: float
    time_since_last_face_ms: int | None


class WindowAnalyzer:
    """Aggregates rolling-window metrics from temporal trackers and event detectors.

    Completely independent of webcam capture so it works identically on live
    webcam streams, recorded meeting videos, and synthetic unit-test streams.
    """

    def __init__(
        self,
        baseline: CalibrationBaseline | None = None,
        config: TemporalConfig | None = None,
    ) -> None:
        self.baseline = baseline
        self.config = config or TemporalConfig()

    def analyze(
        self,
        timestamp_ms: int,
        tracker: TemporalTracker,
        blink_detector: BlinkDetector,
        blink_state: BlinkDetectorState,
        yawn_detector: YawnDetector,
        head_nod_detector: HeadNodDetector,
        head_nod_state: HeadNodDetectorState,
        window_ms: int | None = None,
    ) -> WindowSummary:
        """Compute a WindowSummary for ``[timestamp_ms - window_ms, timestamp_ms]``."""
        target_window_ms = int(window_ms if window_ms is not None else self.config.window_duration_ms)
        if target_window_ms <= 0:
            raise ValueError(f"window_ms must be > 0, got {target_window_ms}.")

        window_samples = tracker.get_window_samples(
            window_ms=target_window_ms,
            current_timestamp_ms=timestamp_ms,
        )
        obs_stats: ObservationStats = tracker.compute_observation_stats(
            window_ms=target_window_ms,
            current_timestamp_ms=timestamp_ms,
            samples=window_samples,
        )

        # Single-pass aggregation of inner-window EAR, MAR, and pose deviations
        cutoff_ms = timestamp_ms - target_window_ms
        base_pitch = self.baseline.pitch if self.baseline is not None else 0.0
        base_yaw = self.baseline.yaw if self.baseline is not None else 0.0
        base_roll = self.baseline.roll if self.baseline is not None else 0.0

        ear_sum = 0.0
        ear_count = 0
        mar_sum = 0.0
        mar_count = 0
        pitch_sum = 0.0
        pitch_count = 0
        yaw_sum = 0.0
        yaw_count = 0
        roll_sum = 0.0
        roll_count = 0

        for s in window_samples:
            if not s.face_detected or s.timestamp_ms <= cutoff_ms or s.timestamp_ms > timestamp_ms:
                continue
            if s.average_ear is not None:
                ear_sum += s.average_ear
                ear_count += 1
            if s.mar is not None:
                mar_sum += s.mar
                mar_count += 1
            if s.pitch is not None:
                pitch_sum += s.pitch - base_pitch
                pitch_count += 1
            if s.yaw is not None:
                yaw_sum += abs(s.yaw - base_yaw)
                yaw_count += 1
            if s.roll is not None:
                roll_sum += abs(s.roll - base_roll)
                roll_count += 1

        avg_ear = (ear_sum / ear_count) if ear_count else None
        avg_mar = (mar_sum / mar_count) if mar_count else None
        mean_pitch_dev = (pitch_sum / pitch_count) if pitch_count else None
        mean_abs_yaw_dev = (yaw_sum / yaw_count) if yaw_count else None
        mean_abs_roll_dev = (roll_sum / roll_count) if roll_count else None

        perclos_res: PerclosResult = calculate_perclos(
            samples=window_samples,
            ear_close_threshold=blink_detector.ear_close_threshold,
            window_duration_ms=target_window_ms,
            min_valid_observation_ms=self.config.min_valid_observation_ms,
            max_frame_gap_ms=self.config.max_frame_gap_ms,
            current_timestamp_ms=timestamp_ms,
        )

        blinks = blink_detector.get_blinks_in_window(target_window_ms, timestamp_ms)
        prolonged = blink_detector.get_prolonged_closures_in_window(target_window_ms, timestamp_ms)
        yawns = yawn_detector.get_possible_yawns_in_window(target_window_ms, timestamp_ms)
        nods = head_nod_detector.get_head_nods_in_window(target_window_ms, timestamp_ms)

        blink_count = len(blinks)
        avg_blink_ms = (
            (sum(b.duration_ms for b in blinks) / float(blink_count)) if blinks else None
        )
        blink_rate = (
            (blink_count / (obs_stats.valid_observation_ms / 60_000.0))
            if obs_stats.valid_observation_ms >= self.config.min_valid_observation_ms
            else None
        )

        # Clip ongoing closure and head-down durations strictly to [cutoff_ms, timestamp_ms]
        # while leaving detector internal start timestamps intact for event continuity.
        if blink_state.eyes_closed and blink_state.active_closure_duration_ms > 0:
            closure_end_ms = blink_state.timestamp_ms
            closure_start_ms = closure_end_ms - blink_state.active_closure_duration_ms
            window_active_closure_ms = clip_interval_to_window(
                closure_start_ms, closure_end_ms, cutoff_ms, timestamp_ms
            )
        else:
            window_active_closure_ms = 0

        if head_nod_state.is_head_down and head_nod_state.active_down_duration_ms > 0:
            down_end_ms = head_nod_state.timestamp_ms
            down_start_ms = down_end_ms - head_nod_state.active_down_duration_ms
            window_active_head_down_ms = clip_interval_to_window(
                down_start_ms, down_end_ms, cutoff_ms, timestamp_ms
            )
        else:
            window_active_head_down_ms = 0

        return WindowSummary(
            timestamp_ms=timestamp_ms,
            window_duration_ms=target_window_ms,
            average_ear=avg_ear,
            average_mar=avg_mar,
            perclos=perclos_res.perclos_percent,
            blink_count=blink_count,
            blink_rate_per_min=blink_rate,
            average_blink_duration_ms=avg_blink_ms,
            prolonged_closure_count=len(prolonged),
            active_closure_duration_ms=window_active_closure_ms,
            possible_yawn_count=len(yawns),
            head_nod_count=len(nods),
            active_head_down_ms=window_active_head_down_ms,
            mean_pitch_deviation_deg=mean_pitch_dev,
            mean_abs_yaw_deviation_deg=mean_abs_yaw_dev,
            mean_abs_roll_deviation_deg=mean_abs_roll_dev,
            valid_observation_ms=obs_stats.valid_observation_ms,
            missing_face_ms=obs_stats.missing_face_ms,
            missing_face_percentage=obs_stats.missing_face_percentage,
            time_since_last_face_ms=obs_stats.time_since_last_face_ms,
        )
