"""Personalized neutral-face calibration with state tracking, quality gates, and outlier rejection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    CalibrationQualityConfig,
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_CALIBRATION_MIN_DURATION_SEC,
    DEFAULT_CALIBRATION_MIN_SAMPLES,
)
from sleepwatch.features.feature_extractor import FrameFeatures


class CalibrationError(RuntimeError):
    """Raised when calibration cannot complete or calibration JSON fails validation."""


class CalibrationState(str, Enum):
    """Lifecycle and validation status of personal baseline calibration."""

    NOT_STARTED = "NOT_STARTED"
    COLLECTING = "COLLECTING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class SampleValidationResult:
    """Outcome of checking whether one frame is suitable for neutral calibration."""

    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class CalibrationBaseline:
    """Validated neutral-face baseline measurements for one user session or profile."""

    version: str
    calibrated_at_utc: str
    sample_count: int
    duration_seconds: float
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    rejected_count: int = 0
    calibration_source: str = "dedicated_calibration"
    quality_status: str = CalibrationState.ACCEPTED.value
    confidence: float | None = None
    outlier_rejected_count: int = 0
    percentiles: dict[str, dict[str, float]] | None = None

    def __post_init__(self) -> None:
        _validate_baseline_fields(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline values and metadata to a JSON-safe dictionary."""
        payload: dict[str, Any] = {
            "version": self.version,
            "calibrated_at_utc": self.calibrated_at_utc,
            "sample_count": int(self.sample_count),
            "rejected_count": int(self.rejected_count),
            "duration_seconds": float(self.duration_seconds),
            "baseline": {
                "ear": float(self.ear),
                "mar": float(self.mar),
                "pitch": float(self.pitch),
                "yaw": float(self.yaw),
                "roll": float(self.roll),
            },
            "calibration_source": self.calibration_source,
            "quality_status": self.quality_status,
            "outlier_rejected_count": int(self.outlier_rejected_count),
        }
        if self.confidence is not None:
            payload["confidence"] = float(self.confidence)
        if self.percentiles is not None:
            payload["percentiles"] = self.percentiles
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationBaseline:
        """Validate and construct a CalibrationBaseline from a parsed JSON dictionary."""
        if not isinstance(payload, dict):
            raise CalibrationError("Calibration JSON root must be an object.")

        required_top = {"version", "calibrated_at_utc", "sample_count", "duration_seconds", "baseline"}
        missing_top = required_top - set(payload.keys())
        if missing_top:
            raise CalibrationError(
                f"Calibration JSON is missing required fields: {sorted(missing_top)}."
            )

        baseline_block = payload["baseline"]
        if not isinstance(baseline_block, dict):
            raise CalibrationError("Calibration JSON 'baseline' field must be an object.")

        required_metrics = {"ear", "mar", "pitch", "yaw", "roll"}
        missing_metrics = required_metrics - set(baseline_block.keys())
        if missing_metrics:
            raise CalibrationError(
                f"Calibration 'baseline' is missing required metrics: {sorted(missing_metrics)}."
            )

        if isinstance(payload["sample_count"], bool):
            raise CalibrationError("Calibration 'sample_count' cannot be a boolean.")
        raw_rejected = payload.get("rejected_count", 0)
        if isinstance(raw_rejected, bool):
            raise CalibrationError("Calibration 'rejected_count' cannot be a boolean.")
        raw_outlier_rejected = payload.get("outlier_rejected_count", 0)
        if isinstance(raw_outlier_rejected, bool):
            raise CalibrationError("Calibration 'outlier_rejected_count' cannot be a boolean.")

        try:
            version = str(payload["version"]).strip()
            calibrated_at = str(payload["calibrated_at_utc"]).strip()
            sample_count = int(payload["sample_count"])
            rejected_count = int(raw_rejected)
            outlier_rejected_count = int(raw_outlier_rejected)
            duration_seconds = float(payload["duration_seconds"])
            ear = float(baseline_block["ear"])
            mar = float(baseline_block["mar"])
            pitch = float(baseline_block["pitch"])
            yaw = float(baseline_block["yaw"])
            roll = float(baseline_block["roll"])
            calibration_source = str(payload.get("calibration_source", "dedicated_calibration")).strip()
            quality_status = str(payload.get("quality_status", CalibrationState.ACCEPTED.value)).strip()
            raw_conf = payload.get("confidence")
            confidence = None if raw_conf is None else float(raw_conf)
            raw_pct = payload.get("percentiles")
            percentiles = (
                {
                    str(metric): {str(stat): float(val) for stat, val in stats.items()}
                    for metric, stats in raw_pct.items()
                }
                if isinstance(raw_pct, dict)
                else None
            )
        except (TypeError, ValueError, AttributeError) as exc:
            raise CalibrationError(f"Calibration JSON contains invalid field types: {exc}") from exc

        return cls(
            version=version,
            calibrated_at_utc=calibrated_at,
            sample_count=sample_count,
            duration_seconds=duration_seconds,
            ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            rejected_count=rejected_count,
            calibration_source=calibration_source,
            quality_status=quality_status,
            confidence=confidence,
            outlier_rejected_count=outlier_rejected_count,
            percentiles=percentiles,
        )


@dataclass(frozen=True)
class CalibrationResult:
    """Structured outcome returned by evaluating a calibration collection interval."""

    state: CalibrationState
    baseline: CalibrationBaseline | None
    calibration_source: str
    reason: str
    accepted_count: int
    rejected_count: int
    outlier_rejected_count: int
    total_evaluated_count: int
    face_detected_count: int
    duration_seconds: float
    acceptance_ratio: float
    confidence: float
    rejection_counts: dict[str, int]
    quality_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "calibration_source": self.calibration_source,
            "reason": self.reason,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "outlier_rejected_count": self.outlier_rejected_count,
            "total_evaluated_count": self.total_evaluated_count,
            "face_detected_count": self.face_detected_count,
            "duration_seconds": self.duration_seconds,
            "acceptance_ratio": self.acceptance_ratio,
            "confidence": self.confidence,
            "rejection_counts": self.rejection_counts,
            "quality_metrics": self.quality_metrics,
            "baseline": self.baseline.to_dict() if self.baseline is not None else None,
        }


@dataclass(frozen=True)
class CalibrationProgress:
    """Multi-dimensional calibration progress distinguishing elapsed time, samples, and quality."""

    state: CalibrationState
    elapsed_seconds: float
    target_duration_sec: float
    min_duration_sec: float
    time_progress_ratio: float
    sample_progress_ratio: float
    overall_progress_ratio: float
    accepted_count: int
    min_samples: int
    rejected_count: int
    total_evaluated_count: int
    acceptance_ratio: float
    meets_min_samples: bool
    meets_min_duration: bool
    meets_target_duration: bool
    can_evaluate: bool
    quality_passed: bool | None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "elapsed_seconds": self.elapsed_seconds,
            "target_duration_sec": self.target_duration_sec,
            "min_duration_sec": self.min_duration_sec,
            "time_progress_ratio": self.time_progress_ratio,
            "sample_progress_ratio": self.sample_progress_ratio,
            "overall_progress_ratio": self.overall_progress_ratio,
            "accepted_count": self.accepted_count,
            "min_samples": self.min_samples,
            "rejected_count": self.rejected_count,
            "total_evaluated_count": self.total_evaluated_count,
            "acceptance_ratio": self.acceptance_ratio,
            "meets_min_samples": self.meets_min_samples,
            "meets_min_duration": self.meets_min_duration,
            "meets_target_duration": self.meets_target_duration,
            "can_evaluate": self.can_evaluate,
            "quality_passed": self.quality_passed,
            "reason": self.reason,
        }


def _validate_baseline_fields(baseline: CalibrationBaseline) -> None:
    """Validate ranges and metadata on a CalibrationBaseline."""
    if not baseline.version:
        raise CalibrationError("Calibration version must be a non-empty string.")
    if baseline.version != CALIBRATION_SCHEMA_VERSION:
        raise CalibrationError(
            f"Unsupported calibration schema version {baseline.version!r}; "
            f"expected {CALIBRATION_SCHEMA_VERSION!r}."
        )
    if not baseline.calibrated_at_utc:
        raise CalibrationError("Calibration timestamp 'calibrated_at_utc' must be non-empty.")
    try:
        datetime.fromisoformat(baseline.calibrated_at_utc)
    except ValueError as exc:
        raise CalibrationError(
            f"Invalid ISO timestamp for 'calibrated_at_utc': {baseline.calibrated_at_utc!r}."
        ) from exc

    if baseline.sample_count < 1:
        raise CalibrationError(f"sample_count must be >= 1, got {baseline.sample_count}.")
    if baseline.rejected_count < 0:
        raise CalibrationError(f"rejected_count must be >= 0, got {baseline.rejected_count}.")
    if baseline.outlier_rejected_count < 0:
        raise CalibrationError(
            f"outlier_rejected_count must be >= 0, got {baseline.outlier_rejected_count}."
        )
    if not math.isfinite(baseline.duration_seconds) or baseline.duration_seconds < 0.0:
        raise CalibrationError(f"duration_seconds must be >= 0, got {baseline.duration_seconds}.")
    if not baseline.calibration_source:
        raise CalibrationError("calibration_source must be a non-empty string.")
    if baseline.quality_status != CalibrationState.ACCEPTED.value:
        raise CalibrationError(
            f"CalibrationBaseline requires quality_status='ACCEPTED', got {baseline.quality_status!r}."
        )
    if baseline.confidence is not None and (
        not math.isfinite(baseline.confidence) or not 0.0 <= baseline.confidence <= 1.0
    ):
        raise CalibrationError(f"confidence must be in [0, 1], got {baseline.confidence}.")

    for name, val in (
        ("ear", baseline.ear),
        ("mar", baseline.mar),
        ("pitch", baseline.pitch),
        ("yaw", baseline.yaw),
        ("roll", baseline.roll),
    ):
        if not math.isfinite(val):
            raise CalibrationError(f"Baseline metric '{name}' must be finite, got {val}.")

    if baseline.ear <= 0.0:
        raise CalibrationError(f"Baseline EAR must be > 0, got {baseline.ear}.")
    if baseline.mar < 0.0:
        raise CalibrationError(f"Baseline MAR must be >= 0, got {baseline.mar}.")
    for angle_name, angle_val in (
        ("pitch", baseline.pitch),
        ("yaw", baseline.yaw),
        ("roll", baseline.roll),
    ):
        if not -180.0 <= angle_val <= 180.0:
            raise CalibrationError(
                f"Baseline '{angle_name}' must be in [-180, 180] degrees, got {angle_val}."
            )


def _compute_metric_summary(values: np.ndarray) -> dict[str, float]:
    """Compute robust quantiles, dispersion (IQR, MAD, std), and median."""
    arr = np.asarray(values, dtype=np.float64)
    p10, p25, p50, p75, p90 = np.percentile(arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    mad = float(np.median(np.abs(arr - p50)))
    return {
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "iqr": float(p75 - p25),
        "mad": mad,
        "scaled_mad": float(1.4826 * mad),
        "std": float(np.std(arr)),
        "mean": float(np.mean(arr)),
    }


def _filter_mad_outliers(
    ear: np.ndarray,
    mar: np.ndarray,
    pitch: np.ndarray,
    yaw: np.ndarray,
    roll: np.ndarray,
    quality: CalibrationQualityConfig,
) -> tuple[np.ndarray, int]:
    """Synchronized row-wise MAD outlier filter across the five calibration metrics."""
    n = len(ear)
    if n < quality.min_samples_for_outlier_filter:
        return np.ones(n, dtype=bool), 0

    mask = np.ones(n, dtype=bool)
    specs = (
        (ear, quality.ear_outlier_min_band),
        (mar, quality.mar_outlier_min_band),
        (pitch, quality.pose_outlier_min_band_deg),
        (yaw, quality.pose_outlier_min_band_deg),
        (roll, quality.pose_outlier_min_band_deg),
    )
    for arr, min_band in specs:
        med = float(np.median(arr))
        scaled_mad = 1.4826 * float(np.median(np.abs(arr - med)))
        half_band = max(float(min_band), float(quality.outlier_mad_multiplier) * scaled_mad)
        mask &= np.abs(arr - med) <= half_band

    outlier_count = int(n - int(np.sum(mask)))
    return mask, outlier_count


def save_calibration(baseline: CalibrationBaseline, path: str | Path) -> Path:
    """Save validated neutral baseline metrics (no frames/images) to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = baseline.to_dict()
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_calibration(path: str | Path) -> CalibrationBaseline:
    """Load and validate a CalibrationBaseline from a JSON file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Calibration file not found: {source}")
    try:
        raw_text = source.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"Calibration file is not valid JSON ({source}): {exc}") from exc
    except (UnicodeDecodeError, OSError) as exc:
        raise CalibrationError(f"Calibration file is unreadable ({source}): {exc}") from exc
    return CalibrationBaseline.from_dict(payload)


class NeutralCalibrator:
    """Collects quality-checked neutral-face samples, trims outliers, and builds baselines."""

    def __init__(
        self,
        target_duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
        min_samples: int = DEFAULT_CALIBRATION_MIN_SAMPLES,
        quality_config: CalibrationQualityConfig | None = None,
        min_duration_sec: float | None = None,
        calibration_source: str = "dedicated_calibration",
    ) -> None:
        if target_duration_sec <= 0.0:
            raise ValueError(f"target_duration_sec must be > 0, got {target_duration_sec}.")
        if min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {min_samples}.")

        resolved_min_dur = (
            min(float(target_duration_sec), DEFAULT_CALIBRATION_MIN_DURATION_SEC)
            if min_duration_sec is None
            else float(min_duration_sec)
        )
        if resolved_min_dur < 0.0 or resolved_min_dur > float(target_duration_sec):
            raise ValueError(
                f"min_duration_sec must be in [0, target_duration_sec={target_duration_sec}], "
                f"got {resolved_min_dur}."
            )
        if not calibration_source or not str(calibration_source).strip():
            raise ValueError("calibration_source cannot be empty.")

        self.target_duration_sec = float(target_duration_sec)
        self.min_duration_sec = resolved_min_dur
        self.min_samples = int(min_samples)
        self.quality = quality_config or CalibrationQualityConfig()
        self.calibration_source = str(calibration_source).strip()

        self._state: CalibrationState = CalibrationState.NOT_STARTED
        self._active: bool = False
        self._start_timestamp_ms: int | None = None
        self._latest_timestamp_ms: int | None = None
        self._last_sample_timestamp_ms: int | None = None
        self._prev_accepted_features: FrameFeatures | None = None
        self._prev_pose_features: FrameFeatures | None = None
        self._ear_samples: list[float] = []
        self._mar_samples: list[float] = []
        self._pitch_samples: list[float] = []
        self._yaw_samples: list[float] = []
        self._roll_samples: list[float] = []
        self._rejected_count: int = 0
        self._outlier_rejected_count: int = 0
        self._face_detected_count: int = 0
        self._last_rejection_reason: str | None = None
        self._rejection_counts: dict[str, int] = {}
        self._last_result: CalibrationResult | None = None

    @property
    def state(self) -> CalibrationState:
        """Return explicit calibration lifecycle / validation state."""
        return self._state

    @property
    def is_active(self) -> bool:
        """Return True while a calibration recording is in progress."""
        return self._active

    @property
    def accepted_count(self) -> int:
        """Return the number of frame-level accepted samples collected so far."""
        return len(self._ear_samples)

    @property
    def valid_sample_count(self) -> int:
        """Alias for ``accepted_count`` kept for Phase 2 compatibility."""
        return self.accepted_count

    @property
    def rejected_count(self) -> int:
        """Return the number of frames rejected during the current calibration."""
        return self._rejected_count

    @property
    def outlier_rejected_count(self) -> int:
        """Return number of candidate frames trimmed as statistical outliers on evaluation."""
        return self._outlier_rejected_count

    @property
    def total_evaluated_count(self) -> int:
        """Return total frames evaluated (accepted + rejected)."""
        return self.accepted_count + self._rejected_count

    @property
    def face_detected_count(self) -> int:
        """Return total frames with face_detected=True evaluated."""
        return self._face_detected_count

    @property
    def last_rejection_reason(self) -> str | None:
        """Return the most recent rejection reason, or None if last frame passed."""
        return self._last_rejection_reason

    @property
    def rejection_counts(self) -> dict[str, int]:
        """Return a copy of rejection counts grouped by reason."""
        return dict(self._rejection_counts)

    @property
    def last_result(self) -> CalibrationResult | None:
        """Return the last structured CalibrationResult from evaluate() / build_baseline()."""
        return self._last_result

    def reset(self) -> None:
        """Clear collected samples, counters, and reset calibration state to NOT_STARTED."""
        self._state = CalibrationState.NOT_STARTED
        self._active = False
        self._start_timestamp_ms = None
        self._latest_timestamp_ms = None
        self._last_sample_timestamp_ms = None
        self._prev_accepted_features = None
        self._prev_pose_features = None
        self._ear_samples.clear()
        self._mar_samples.clear()
        self._pitch_samples.clear()
        self._yaw_samples.clear()
        self._roll_samples.clear()
        self._rejected_count = 0
        self._outlier_rejected_count = 0
        self._face_detected_count = 0
        self._last_rejection_reason = None
        self._rejection_counts.clear()
        self._last_result = None

    def start(self, start_timestamp_ms: int | None = None) -> None:
        """Start (or restart) neutral-face baseline collection."""
        self.reset()
        self._active = True
        self._state = CalibrationState.COLLECTING
        self._start_timestamp_ms = start_timestamp_ms
        self._latest_timestamp_ms = start_timestamp_ms

    def elapsed_seconds(self, current_timestamp_ms: int | None = None) -> float:
        """Return non-negative elapsed calibration time in seconds based on timestamps."""
        if self._start_timestamp_ms is None:
            return 0.0
        if current_timestamp_ms is not None:
            if isinstance(current_timestamp_ms, bool) or not math.isfinite(current_timestamp_ms):
                ref_ms = self._latest_timestamp_ms
            elif self._latest_timestamp_ms is not None:
                ref_ms = max(int(current_timestamp_ms), self._latest_timestamp_ms)
            else:
                ref_ms = int(current_timestamp_ms)
        else:
            ref_ms = self._latest_timestamp_ms
        if ref_ms is None:
            return 0.0
        return max(0.0, (ref_ms - self._start_timestamp_ms) / 1000.0)

    def remaining_seconds(self, current_timestamp_ms: int | None = None) -> float:
        """Return remaining seconds until ``target_duration_sec`` is reached."""
        return max(0.0, self.target_duration_sec - self.elapsed_seconds(current_timestamp_ms))

    def sample_progress_ratio(self) -> float:
        """Return progress in [0.0, 1.0] based strictly on accepted calibration samples."""
        if self._state == CalibrationState.NOT_STARTED:
            return 0.0
        return min(1.0, self.accepted_count / float(self.min_samples))

    def time_progress_ratio(self, current_timestamp_ms: int | None = None) -> float:
        """Return elapsed-duration progress in [0.0, 1.0] toward ``target_duration_sec``."""
        if self._state == CalibrationState.NOT_STARTED:
            return 0.0
        return min(1.0, max(0.0, self.elapsed_seconds(current_timestamp_ms) / self.target_duration_sec))

    def progress_ratio(self, current_timestamp_ms: int | None = None) -> float:
        """Return joint collection progress in [0.0, 1.0] bounded by time and sample counts.

        Does NOT imply quality acceptance; check ``state`` or ``progress_status()``.
        """
        if self._state == CalibrationState.NOT_STARTED:
            return 0.0
        return min(self.time_progress_ratio(current_timestamp_ms), self.sample_progress_ratio())

    def progress_status(self, current_timestamp_ms: int | None = None) -> CalibrationProgress:
        """Return explicit progress metrics separating time, samples, evaluability, and quality."""
        elapsed = 0.0 if self._state == CalibrationState.NOT_STARTED else self.elapsed_seconds(current_timestamp_ms)
        time_prog = self.time_progress_ratio(current_timestamp_ms)
        sample_prog = self.sample_progress_ratio()
        overall_prog = min(time_prog, sample_prog)
        total_eval = self.total_evaluated_count
        acc_ratio = (self.accepted_count / float(total_eval)) if total_eval > 0 else 0.0
        meets_samples = self.accepted_count >= self.min_samples
        meets_min_dur = self._state != CalibrationState.NOT_STARTED and elapsed >= self.min_duration_sec
        meets_target_dur = self._state != CalibrationState.NOT_STARTED and elapsed >= self.target_duration_sec
        can_eval = self._state != CalibrationState.NOT_STARTED and meets_samples and meets_min_dur

        if self._state == CalibrationState.ACCEPTED:
            quality_passed: bool | None = True
        elif self._state in (CalibrationState.REJECTED, CalibrationState.INSUFFICIENT_DATA):
            quality_passed = False
        else:
            quality_passed = None

        status_reason = self._last_result.reason if self._last_result is not None else self._last_rejection_reason
        return CalibrationProgress(
            state=self._state,
            elapsed_seconds=round(elapsed, 3),
            target_duration_sec=self.target_duration_sec,
            min_duration_sec=self.min_duration_sec,
            time_progress_ratio=round(time_prog, 4),
            sample_progress_ratio=round(sample_prog, 4),
            overall_progress_ratio=round(overall_prog, 4),
            accepted_count=self.accepted_count,
            min_samples=self.min_samples,
            rejected_count=self._rejected_count,
            total_evaluated_count=total_eval,
            acceptance_ratio=round(acc_ratio, 4),
            meets_min_samples=meets_samples,
            meets_min_duration=meets_min_dur,
            meets_target_duration=meets_target_dur,
            can_evaluate=can_eval,
            quality_passed=quality_passed,
            reason=status_reason,
        )

    def is_duration_complete(self, current_timestamp_ms: int | None = None) -> bool:
        """Return True once elapsed calibration time meets ``target_duration_sec``."""
        return self._active and self.elapsed_seconds(current_timestamp_ms) >= self.target_duration_sec

    def validate_sample(self, features: FrameFeatures) -> SampleValidationResult:
        """Validate whether ``features`` represents a stable, neutral-face frame."""
        if not features.face_detected:
            return SampleValidationResult(False, "No face detected")

        if not features.is_complete:
            return SampleValidationResult(False, "Incomplete facial measurements")

        assert features.left_ear is not None
        assert features.right_ear is not None
        assert features.average_ear is not None
        assert features.mar is not None
        assert features.pitch is not None
        assert features.yaw is not None
        assert features.roll is not None

        values = (
            features.left_ear,
            features.right_ear,
            features.average_ear,
            features.mar,
            features.pitch,
            features.yaw,
            features.roll,
        )
        if not all(math.isfinite(v) for v in values):
            return SampleValidationResult(False, "Invalid non-finite measurement")

        q = self.quality

        # Reject closed eyes or single-eye winks while permitting natural asymmetry
        if (
            features.average_ear < q.min_ear
            or features.left_ear < q.min_single_eye_ear
            or features.right_ear < q.min_single_eye_ear
        ):
            return SampleValidationResult(False, "Eyes closed — keep both eyes open")

        if features.average_ear > q.max_ear or features.mar < 0.0:
            return SampleValidationResult(False, "Out-of-range eye or mouth metric")

        # Reject open mouth / speaking
        if features.mar > q.max_mar:
            return SampleValidationResult(False, "Mouth open — keep mouth closed")

        # Reject large head turns or tilts away from neutral front-facing posture
        if (
            abs(features.yaw) > q.max_abs_yaw_deg
            or abs(features.roll) > q.max_abs_roll_deg
            or abs(features.pitch) > q.max_abs_pitch_deg
        ):
            return SampleValidationResult(False, "Look straight at camera (head turned/tilted)")

        # Anchor delta check strictly against the last ACCEPTED sample so rejected frames
        # never pull or corrupt the baseline reference anchor.
        prev_acc = self._prev_accepted_features
        if prev_acc is not None and 0 <= (features.timestamp_ms - prev_acc.timestamp_ms) <= q.max_delta_gap_ms:
            assert prev_acc.average_ear is not None
            assert prev_acc.mar is not None
            assert prev_acc.pitch is not None
            assert prev_acc.yaw is not None
            assert prev_acc.roll is not None

            if abs(features.average_ear - prev_acc.average_ear) > q.max_ear_delta:
                return SampleValidationResult(False, "Unstable eyes / blink transition")
            if abs(features.mar - prev_acc.mar) > q.max_mar_delta:
                return SampleValidationResult(False, "Unstable mouth movement")
            if (
                abs(features.pitch - prev_acc.pitch) > q.max_pose_delta_deg
                or abs(features.yaw - prev_acc.yaw) > q.max_pose_delta_deg
                or abs(features.roll - prev_acc.roll) > q.max_pose_delta_deg
            ):
                return SampleValidationResult(False, "Head moving — hold head steady")

        # Continuous consecutive-frame head pose motion guard to catch rapid oscillating jerks.
        prev_pose = self._prev_pose_features
        if prev_pose is not None and 0 <= (features.timestamp_ms - prev_pose.timestamp_ms) <= q.max_delta_gap_ms:
            assert prev_pose.pitch is not None
            assert prev_pose.yaw is not None
            assert prev_pose.roll is not None
            if (
                abs(features.pitch - prev_pose.pitch) > q.max_pose_delta_deg
                or abs(features.yaw - prev_pose.yaw) > q.max_pose_delta_deg
                or abs(features.roll - prev_pose.roll) > q.max_pose_delta_deg
            ):
                return SampleValidationResult(False, "Head moving — hold head steady")

        return SampleValidationResult(True, None)

    def _record_rejection(self, reason: str) -> None:
        self._rejected_count += 1
        self._last_rejection_reason = reason
        self._rejection_counts[reason] = self._rejection_counts.get(reason, 0) + 1

    def add_sample(self, features: FrameFeatures) -> bool:
        """Evaluate one frame and either record it or track its rejection reason."""
        if not self._active:
            return False

        ts = features.timestamp_ms
        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
            self._record_rejection("Invalid or non-monotonic timestamp")
            return False
        if self._start_timestamp_ms is not None and ts < self._start_timestamp_ms:
            self._record_rejection("Invalid or non-monotonic timestamp")
            return False
        if self._last_sample_timestamp_ms is not None:
            if ts < self._last_sample_timestamp_ms:
                self._record_rejection("Invalid or non-monotonic timestamp")
                return False
            if ts == self._last_sample_timestamp_ms:
                self._record_rejection("Duplicate or non-increasing timestamp")
                return False

        if self._start_timestamp_ms is None:
            self._start_timestamp_ms = ts
        self._latest_timestamp_ms = ts
        self._last_sample_timestamp_ms = ts

        if features.face_detected:
            self._face_detected_count += 1

        result = self.validate_sample(features)

        if (
            features.is_complete
            and features.pitch is not None
            and features.yaw is not None
            and features.roll is not None
            and math.isfinite(features.pitch)
            and math.isfinite(features.yaw)
            and math.isfinite(features.roll)
        ):
            self._prev_pose_features = features

        if not result.accepted:
            self._record_rejection(result.reason or "Invalid sample")
            return False

        assert features.average_ear is not None
        assert features.mar is not None
        assert features.pitch is not None
        assert features.yaw is not None
        assert features.roll is not None

        self._prev_accepted_features = features
        self._last_rejection_reason = None
        self._ear_samples.append(float(features.average_ear))
        self._mar_samples.append(float(features.mar))
        self._pitch_samples.append(float(features.pitch))
        self._yaw_samples.append(float(features.yaw))
        self._roll_samples.append(float(features.roll))
        return True

    def evaluate(self) -> CalibrationResult:
        """Apply outlier trimming and quality checks, returning structured CalibrationResult."""
        elapsed = self.elapsed_seconds()
        total_eval = self.total_evaluated_count
        rejected = self._rejected_count
        cand_count = self.accepted_count

        if self._state == CalibrationState.NOT_STARTED and total_eval == 0:
            res = CalibrationResult(
                state=CalibrationState.NOT_STARTED,
                baseline=None,
                calibration_source=self.calibration_source,
                reason="Calibration has not been started.",
                accepted_count=0,
                rejected_count=0,
                outlier_rejected_count=0,
                total_evaluated_count=0,
                face_detected_count=0,
                duration_seconds=0.0,
                acceptance_ratio=0.0,
                confidence=0.0,
                rejection_counts={},
                quality_metrics={},
            )
            self._last_result = res
            return res

        ear_arr = np.asarray(self._ear_samples, dtype=np.float64)
        mar_arr = np.asarray(self._mar_samples, dtype=np.float64)
        pitch_arr = np.asarray(self._pitch_samples, dtype=np.float64)
        yaw_arr = np.asarray(self._yaw_samples, dtype=np.float64)
        roll_arr = np.asarray(self._roll_samples, dtype=np.float64)

        q = self.quality
        if cand_count > 0:
            inlier_mask, outlier_count = _filter_mad_outliers(
                ear=ear_arr,
                mar=mar_arr,
                pitch=pitch_arr,
                yaw=yaw_arr,
                roll=roll_arr,
                quality=q,
            )
            ear_in = ear_arr[inlier_mask]
            mar_in = mar_arr[inlier_mask]
            pitch_in = pitch_arr[inlier_mask]
            yaw_in = yaw_arr[inlier_mask]
            roll_in = roll_arr[inlier_mask]
        else:
            outlier_count = 0
            ear_in = ear_arr
            mar_in = mar_arr
            pitch_in = pitch_arr
            yaw_in = yaw_arr
            roll_in = roll_arr

        self._outlier_rejected_count = outlier_count
        inlier_count = int(len(ear_in))
        acceptance_ratio = (inlier_count / float(total_eval)) if total_eval > 0 else 0.0
        face_ratio = (self._face_detected_count / float(total_eval)) if total_eval > 0 else 0.0

        def _make_failure(state: CalibrationState, reason: str, metrics: dict[str, Any]) -> CalibrationResult:
            self._state = state
            fail_res = CalibrationResult(
                state=state,
                baseline=None,
                calibration_source=self.calibration_source,
                reason=reason,
                accepted_count=inlier_count,
                rejected_count=rejected,
                outlier_rejected_count=outlier_count,
                total_evaluated_count=total_eval,
                face_detected_count=self._face_detected_count,
                duration_seconds=round(elapsed, 3),
                acceptance_ratio=round(acceptance_ratio, 4),
                confidence=0.0,
                rejection_counts=self.rejection_counts,
                quality_metrics=metrics,
            )
            self._last_result = fail_res
            return fail_res

        # 1. Sample count check (preserving Phase 2 message prefix)
        if inlier_count < self.min_samples:
            top_cause = (
                max(self._rejection_counts.items(), key=lambda kv: kv[1])[0]
                if self._rejection_counts
                else None
            )
            cause_suffix = f" Top cause: {top_cause}." if top_cause else ""
            failed_checks = ["min_samples"]
            if elapsed < self.min_duration_sec:
                failed_checks.append("min_duration")
            if acceptance_ratio < q.min_acceptance_ratio and total_eval > 0:
                failed_checks.append("min_acceptance_ratio")
            if self._face_detected_count < self.min_samples or face_ratio < q.min_acceptance_ratio:
                failed_checks.append("face_coverage")
            fail_state = (
                CalibrationState.INSUFFICIENT_DATA
                if (self._face_detected_count < self.min_samples or total_eval == 0)
                else CalibrationState.REJECTED
            )
            return _make_failure(
                fail_state,
                f"Calibration failed: only {inlier_count} accepted neutral samples "
                f"(minimum {self.min_samples} required; {rejected} rejected, "
                f"{outlier_count} outliers trimmed).{cause_suffix} "
                "Keep eyes open, mouth closed, look at the camera, and press C to recalibrate.",
                {
                    "face_detection_ratio": round(face_ratio, 4),
                    "elapsed_seconds": round(elapsed, 3),
                    "failed_checks": failed_checks,
                    "top_rejection_cause": top_cause,
                },
            )

        # 2. Minimum calibration duration span check
        if elapsed < self.min_duration_sec:
            failed_checks = ["min_duration"]
            if acceptance_ratio < q.min_acceptance_ratio and total_eval > 0:
                failed_checks.append("min_acceptance_ratio")
            return _make_failure(
                CalibrationState.INSUFFICIENT_DATA,
                f"Calibration failed: elapsed duration {elapsed:.2f}s is below minimum "
                f"{self.min_duration_sec:.2f}s required ({inlier_count} samples).",
                {
                    "face_detection_ratio": round(face_ratio, 4),
                    "elapsed_seconds": round(elapsed, 3),
                    "failed_checks": failed_checks,
                },
            )

        # 3. Minimum acceptance fraction check
        if acceptance_ratio < q.min_acceptance_ratio:
            top_cause = (
                max(self._rejection_counts.items(), key=lambda kv: kv[1])[0]
                if self._rejection_counts
                else None
            )
            cause_suffix = f" Top cause: {top_cause}." if top_cause else ""
            failed_checks = ["min_acceptance_ratio"]
            if face_ratio < q.min_acceptance_ratio:
                failed_checks.append("face_coverage")
            fail_state = (
                CalibrationState.INSUFFICIENT_DATA
                if face_ratio < q.min_acceptance_ratio
                else CalibrationState.REJECTED
            )
            return _make_failure(
                fail_state,
                f"Calibration failed: acceptance ratio {acceptance_ratio:.1%} is below minimum "
                f"{q.min_acceptance_ratio:.0%} ({inlier_count}/{total_eval} valid neutral frames; "
                f"face_coverage={face_ratio:.1%}).{cause_suffix}",
                {
                    "face_detection_ratio": round(face_ratio, 4),
                    "elapsed_seconds": round(elapsed, 3),
                    "failed_checks": failed_checks,
                    "top_rejection_cause": top_cause,
                },
            )

        # 4. Robust summary & spread stability checks on clean inliers
        stats = {
            "ear": _compute_metric_summary(ear_in),
            "mar": _compute_metric_summary(mar_in),
            "pitch": _compute_metric_summary(pitch_in),
            "yaw": _compute_metric_summary(yaw_in),
            "roll": _compute_metric_summary(roll_in),
        }
        ear_std = stats["ear"]["std"]
        mar_std = stats["mar"]["std"]
        pitch_std = stats["pitch"]["std"]
        yaw_std = stats["yaw"]["std"]
        roll_std = stats["roll"]["std"]
        pitch_iqr = stats["pitch"]["iqr"]
        yaw_iqr = stats["yaw"]["iqr"]
        roll_iqr = stats["roll"]["iqr"]
        max_pose_iqr = max(pitch_iqr, yaw_iqr, roll_iqr)

        failed_checks = []
        if ear_std > q.max_ear_std:
            failed_checks.append("max_ear_std")
        if stats["ear"]["iqr"] > q.max_ear_iqr:
            failed_checks.append("max_ear_iqr")
        if mar_std > q.max_mar_std:
            failed_checks.append("max_mar_std")
        if stats["mar"]["iqr"] > q.max_mar_iqr:
            failed_checks.append("max_mar_iqr")
        if max(pitch_std, yaw_std, roll_std) > q.max_pose_std_deg:
            failed_checks.append("max_pose_std_deg")
        if max_pose_iqr > q.max_pose_iqr_deg:
            failed_checks.append("max_pose_iqr_deg")

        if failed_checks:
            return _make_failure(
                CalibrationState.REJECTED,
                "Calibration failed: facial measurements were too unstable "
                f"[checks={', '.join(failed_checks)}] "
                f"(EAR std={ear_std:.3f}/iqr={stats['ear']['iqr']:.3f}, "
                f"MAR std={mar_std:.3f}/iqr={stats['mar']['iqr']:.3f}, "
                f"pose std=({pitch_std:.1f}, {yaw_std:.1f}, {roll_std:.1f}) deg, "
                f"pose iqr=({pitch_iqr:.1f}, {yaw_iqr:.1f}, {roll_iqr:.1f}) deg). "
                "Hold steady with neutral expression and press C to recalibrate.",
                {
                    "face_detection_ratio": round(face_ratio, 4),
                    "elapsed_seconds": round(elapsed, 3),
                    "max_pose_iqr_deg": round(float(max_pose_iqr), 4),
                    "failed_checks": failed_checks,
                    "metrics": stats,
                },
            )

        # 5. Compute calibration quality confidence in (0, 1]
        sample_factor = min(1.0, inlier_count / float(max(self.min_samples, DEFAULT_CALIBRATION_MIN_SAMPLES)))
        ear_stab = max(0.0, 1.0 - (ear_std / q.max_ear_std))
        pose_stab = max(0.0, 1.0 - (max(pitch_std, yaw_std, roll_std) / q.max_pose_std_deg))
        confidence = round(
            float(np.clip(0.35 * acceptance_ratio + 0.25 * sample_factor + 0.40 * min(ear_stab, pose_stab), 0.0, 1.0)),
            3,
        )

        compact_percentiles = {
            metric: {
                k: round(float(v), 6)
                for k, v in s.items()
                if k in {"p10", "p25", "p50", "p75", "p90", "iqr", "std", "mad"}
            }
            for metric, s in stats.items()
        }

        baseline = CalibrationBaseline(
            version=CALIBRATION_SCHEMA_VERSION,
            calibrated_at_utc=datetime.now(timezone.utc).isoformat(),
            sample_count=inlier_count,
            rejected_count=rejected,
            duration_seconds=round(elapsed, 3),
            ear=stats["ear"]["p50"],
            mar=stats["mar"]["p50"],
            pitch=stats["pitch"]["p50"],
            yaw=stats["yaw"]["p50"],
            roll=stats["roll"]["p50"],
            calibration_source=self.calibration_source,
            quality_status=CalibrationState.ACCEPTED.value,
            confidence=confidence,
            outlier_rejected_count=outlier_count,
            percentiles=compact_percentiles,
        )

        self._state = CalibrationState.ACCEPTED
        ok_res = CalibrationResult(
            state=CalibrationState.ACCEPTED,
            baseline=baseline,
            calibration_source=self.calibration_source,
            reason=f"Accepted {inlier_count} neutral samples ({rejected} frame-rejected, {outlier_count} outliers trimmed).",
            accepted_count=inlier_count,
            rejected_count=rejected,
            outlier_rejected_count=outlier_count,
            total_evaluated_count=total_eval,
            face_detected_count=self._face_detected_count,
            duration_seconds=round(elapsed, 3),
            acceptance_ratio=round(acceptance_ratio, 4),
            confidence=confidence,
            rejection_counts=self.rejection_counts,
            quality_metrics={
                "face_detection_ratio": round(face_ratio, 4),
                "elapsed_seconds": round(elapsed, 3),
                "max_pose_iqr_deg": round(float(max_pose_iqr), 4),
                "failed_checks": [],
                "metrics": stats,
            },
        )
        self._last_result = ok_res
        return ok_res

    def build_baseline(self) -> CalibrationBaseline:
        """Compute validated median baseline or raise CalibrationError on failure."""
        result = self.evaluate()
        self._active = False
        if result.state != CalibrationState.ACCEPTED or result.baseline is None:
            raise CalibrationError(result.reason)
        return result.baseline


def run_calibration_on_stream(
    frames: Iterable[FrameFeatures],
    target_duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
    min_samples: int = DEFAULT_CALIBRATION_MIN_SAMPLES,
    min_duration_sec: float | None = None,
    quality_config: CalibrationQualityConfig | None = None,
    max_timestamp_ms: int | None = None,
    calibration_source: str = "dedicated_calibration",
) -> CalibrationResult:
    """Shared stream calibration API enforcing strict future-frame cutoff for live and offline paths."""
    calibrator = NeutralCalibrator(
        target_duration_sec=target_duration_sec,
        min_samples=min_samples,
        quality_config=quality_config,
        min_duration_sec=min_duration_sec,
        calibration_source=calibration_source,
    )
    started = False
    last_seen_ts: int | None = None
    for feats in frames:
        if last_seen_ts is not None and feats.timestamp_ms <= last_seen_ts:
            # Guard against duplicate/non-increasing timestamps skewing calibration sample counts
            continue
        last_seen_ts = feats.timestamp_ms
        if max_timestamp_ms is not None and feats.timestamp_ms > max_timestamp_ms:
            break
        if not started:
            calibrator.start(start_timestamp_ms=feats.timestamp_ms)
            started = True
        calibrator.add_sample(feats)
    return calibrator.evaluate()


def finalize_calibration(
    calibrator: NeutralCalibrator,
    output_path: str | Path,
) -> CalibrationBaseline:
    """Validate and build the baseline, saving JSON ONLY when calibration succeeds."""
    baseline = calibrator.build_baseline()
    save_calibration(baseline, output_path)
    return baseline
