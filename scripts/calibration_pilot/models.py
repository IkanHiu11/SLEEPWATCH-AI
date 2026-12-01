"""Data contracts, strict anonymous identifier guards, and privacy settings for the Phase 4.1.9 pilot."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any

from sleepwatch import __version__ as APP_VERSION
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
)

PILOT_SCHEMA_VERSION: str = "calibration_pilot_v1.0"
PILOT_FEATURE_SCHEMA_VERSION: str = "2.1"
DEFAULT_PILOT_DURATION_SEC: float = 30.0
DEFAULT_PILOT_MIN_UI_PORT: int = 8055
DEFAULT_PILOT_MAX_GAP_FLAG_MS: int = 500
DEFAULT_PILOT_CONTINUOUS_DROPOUT_FLAG_MS: int = 1_500

RAW_VIDEO_CONSENT_STATEMENT: str = (
    "I explicitly consent to local raw video recording stored strictly on this device under "
    "outputs/calibration_pilot/ for offline technical debugging. No data is uploaded to cloud "
    "services, and I can delete the raw video file at any time while keeping anonymized derived "
    "facial metrics if desired."
)

NON_CLINICAL_PILOT_NOTICE: str = (
    "EXPERIMENTAL RESEARCH ACQUISITION ONLY: SLEEPWATCH AI pilot calibration is NOT medically "
    "or clinically validated, does NOT diagnose fatigue or medical conditions, and is NOT loaded "
    "into production drowsiness monitoring."
)

PARTICIPANT_INSTRUCTIONS: tuple[str, ...] = (
    "Sit comfortably in your normal seated working or study posture.",
    "Position your face naturally and unobstructed in front of the webcam.",
    "Look toward the camera or primary screen center naturally.",
    "Keep a comfortable, relaxed neutral head posture and gently closed, relaxed mouth.",
    "Blink normally throughout the recording; do NOT deliberately force your eyes open or avoid blinking.",
    "Avoid exaggerated facial expressions, speaking, or smiling broadly during the neutral segment.",
    "Avoid unnecessary head turning, nodding, or leaning away while recording.",
    "You may stop the recording safely at any time without penalty.",
)

# Strict anonymous identifier syntax: prevents emails, names, spaces, student IDs, or path traversal.
_PARTICIPANT_ID_RE = re.compile(r"^P[0-9]{3,4}$")
_SESSION_ID_RE = re.compile(r"^S[0-9]{3,4}$")
_RECORDING_ID_RE = re.compile(r"^R[0-9]{3,4}$")
_CAMERA_SETUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,47}$")
_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

# PII guardrail patterns blocked even in free-form ID/tag inputs
_PII_REJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"@"),
    re.compile(r"\.\.[\\/]"),
    re.compile(r"[\\/:*?\"<>|\s]"),
    re.compile(r"\b(?:email|gmail|yahoo|outlook|student|name)\b", re.IGNORECASE),
)


class InvalidIdentifierError(ValueError):
    """Raised when participant, session, recording, or setup IDs violate anonymity or safety rules."""


class PilotStage(str, Enum):
    """Staged empirical pilot execution phases."""

    STAGE_A_TECHNICAL = "stage_a_technical"
    STAGE_B_MAIN = "stage_b_main"


class CaptureCondition(str, Enum):
    """Controlled capture protocol condition (aligned with Phase 4.1.7 collection design)."""

    NEUTRAL_NATURAL_BLINK = "neutral_natural_blink"
    NEUTRAL_SUPPRESSED_BLINK_CONTROL = "neutral_suppressed_blink_control"
    STRESS_EYES_CLOSED = "stress_eyes_closed"
    STRESS_SPEAKING = "stress_speaking"
    STRESS_HEAD_MOVEMENT = "stress_head_movement"
    OTHER_CONTROL = "other_control"


class CaptureStatus(str, Enum):
    """Explicit lifecycle outcome of one pilot capture run."""

    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    STOPPED_EARLY = "stopped_early"
    FAILED = "failed"
    ABORTED = "aborted"


class TimestampStatus(str, Enum):
    """Frame timestamp disposition recorded without silent repair or omission."""

    VALID = "valid"
    DUPLICATE = "duplicate"
    NON_MONOTONIC = "non_monotonic"
    INVALID = "invalid"


MEASUREMENT_CSV_COLUMNS: tuple[str, ...] = (
    "observation_index",
    "raw_timestamp_ms",
    "analysis_timestamp_ms",
    "elapsed_ms",
    "timestamp_status",
    "timestamp_disposition",
    "frame_gap_ms",
    "face_detected",
    "num_faces",
    "ear",
    "left_ear",
    "right_ear",
    "mar",
    "pitch",
    "yaw",
    "roll",
    "eye_valid",
    "mouth_valid",
    "pose_valid",
    "measurement_valid",
    "tracking_quality",
    "candidate_accepted",
    "candidate_rejected",
    "candidate_rejection_reason",
)


def _check_no_pii_or_unsafe(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise InvalidIdentifierError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise InvalidIdentifierError(f"{field_name} cannot be empty.")
    for pattern in _PII_REJECT_PATTERNS:
        if pattern.search(stripped):
            raise InvalidIdentifierError(
                f"{field_name} rejected for safety/privacy ('{stripped}'). "
                "Do not include names, email addresses, whitespace, or path characters."
            )
    return stripped


def validate_participant_id(participant_id: str) -> str:
    """Validate anonymous participant identifier (strictly P001..P9999)."""
    cleaned = _check_no_pii_or_unsafe(participant_id, "participant_id")
    if not _PARTICIPANT_ID_RE.fullmatch(cleaned):
        raise InvalidIdentifierError(
            f"Invalid participant_id '{cleaned}'. Use an anonymous code like 'P001' "
            "(P followed by 3-4 digits). Do not use real names, emails, or student IDs."
        )
    return cleaned


def validate_session_id(session_id: str) -> str:
    """Validate anonymous session identifier (S001..S9999)."""
    cleaned = _check_no_pii_or_unsafe(session_id, "session_id")
    if not _SESSION_ID_RE.fullmatch(cleaned):
        raise InvalidIdentifierError(
            f"Invalid session_id '{cleaned}'. Use format 'S001' (S followed by 3-4 digits)."
        )
    return cleaned


def validate_recording_id(recording_id: str) -> str:
    """Validate anonymous recording identifier within a session (R001..R9999)."""
    cleaned = _check_no_pii_or_unsafe(recording_id, "recording_id")
    if not _RECORDING_ID_RE.fullmatch(cleaned):
        raise InvalidIdentifierError(
            f"Invalid recording_id '{cleaned}'. Use format 'R001' (R followed by 3-4 digits)."
        )
    return cleaned


def validate_camera_setup_id(camera_setup_id: str) -> str:
    """Validate hardware setup identifier (e.g. CAM_LAPTOP_01) with zero PII."""
    cleaned = _check_no_pii_or_unsafe(camera_setup_id, "camera_setup_id")
    if not _CAMERA_SETUP_ID_RE.fullmatch(cleaned):
        raise InvalidIdentifierError(
            f"Invalid camera_setup_id '{cleaned}'. Use 2-48 alphanumeric/underscore/hyphen characters."
        )
    return cleaned


def validate_safe_tag(tag: str, field_name: str) -> str:
    """Validate categorical setup tags (camera position, lighting, glasses)."""
    cleaned = _check_no_pii_or_unsafe(tag, field_name)
    if not _SAFE_TAG_RE.fullmatch(cleaned):
        raise InvalidIdentifierError(
            f"Invalid {field_name} '{cleaned}'. Use 1-48 alphanumeric/underscore/hyphen characters."
        )
    return cleaned


@dataclass(frozen=True)
class PilotPrivacyConfig:
    """Privacy enforcement guarantees for pilot acquisition (raw video OFF by default)."""

    record_raw_video: bool = False
    consent_confirmed: bool = False
    consent_statement: str = RAW_VIDEO_CONSENT_STATEMENT
    local_only: bool = True
    cloud_upload: bool = False
    raw_video_filename: str | None = None
    raw_video_deleted_utc: str | None = None

    def __post_init__(self) -> None:
        if not self.local_only or self.cloud_upload:
            raise ValueError("Pilot acquisition must remain strictly local_only=True with cloud_upload=False.")
        if self.record_raw_video and not self.consent_confirmed:
            raise ValueError(
                "Raw video recording is opt-in only and requires explicit consent_confirmed=True."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_video_recording_enabled": bool(self.record_raw_video),
            "consent_confirmed": bool(self.consent_confirmed),
            "consent_statement": self.consent_statement if self.record_raw_video else None,
            "local_only": bool(self.local_only),
            "cloud_upload": bool(self.cloud_upload),
            "raw_video_filename": self.raw_video_filename,
            "raw_video_deleted_utc": self.raw_video_deleted_utc,
            "retention_note": (
                "Derived measurements and anonymous metadata are stored locally under outputs/calibration_pilot/. "
                "Raw video is disabled by default; when explicitly consented, retain locally only for technical "
                "verification and delete promptly via the Delete Raw Video control."
            ),
        }


@dataclass(frozen=True)
class PilotCaptureConfig:
    """Configurable experimental acquisition settings isolated from production config.py."""

    participant_id: str
    session_id: str = "S001"
    recording_id: str = "R001"
    camera_setup_id: str = "CAM_DEFAULT_01"
    pilot_stage: PilotStage = PilotStage.STAGE_A_TECHNICAL
    capture_condition: CaptureCondition = CaptureCondition.NEUTRAL_NATURAL_BLINK
    camera_position_tag: str = "laptop_low"
    lighting_condition: str = "even_daylight"
    glasses_worn: str = "none"
    target_duration_sec: float = DEFAULT_PILOT_DURATION_SEC
    target_fps_cadence: float | None = None
    camera_index: int | None = DEFAULT_CAMERA_INDEX
    frame_width: int = DEFAULT_FRAME_WIDTH
    frame_height: int = DEFAULT_FRAME_HEIGHT
    max_frame_gap_flag_ms: int = DEFAULT_PILOT_MAX_GAP_FLAG_MS
    privacy: PilotPrivacyConfig = field(default_factory=PilotPrivacyConfig)
    stage_b_review_acknowledged: bool = False
    setup_notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "participant_id", validate_participant_id(self.participant_id))
        object.__setattr__(self, "session_id", validate_session_id(self.session_id))
        object.__setattr__(self, "recording_id", validate_recording_id(self.recording_id))
        object.__setattr__(self, "camera_setup_id", validate_camera_setup_id(self.camera_setup_id))
        object.__setattr__(self, "camera_position_tag", validate_safe_tag(self.camera_position_tag, "camera_position_tag"))
        object.__setattr__(self, "lighting_condition", validate_safe_tag(self.lighting_condition, "lighting_condition"))
        object.__setattr__(self, "glasses_worn", validate_safe_tag(self.glasses_worn, "glasses_worn"))

        if not isinstance(self.pilot_stage, PilotStage):
            object.__setattr__(self, "pilot_stage", PilotStage(str(self.pilot_stage)))
        if not isinstance(self.capture_condition, CaptureCondition):
            object.__setattr__(self, "capture_condition", CaptureCondition(str(self.capture_condition)))

        if isinstance(self.target_duration_sec, bool) or self.target_duration_sec <= 0.0 or self.target_duration_sec > 300.0:
            raise ValueError(f"target_duration_sec must be in (0, 300], got {self.target_duration_sec}.")
        if self.target_fps_cadence is not None and (
            isinstance(self.target_fps_cadence, bool) or self.target_fps_cadence <= 0.0
        ):
            raise ValueError(f"target_fps_cadence must be > 0 when set, got {self.target_fps_cadence}.")
        if self.camera_index is not None and (isinstance(self.camera_index, bool) or self.camera_index < 0):
            raise ValueError(f"camera_index must be >= 0 or None, got {self.camera_index}.")
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError(f"frame dimensions must be positive, got {self.frame_width}x{self.frame_height}.")
        if "@" in self.setup_notes:
            raise InvalidIdentifierError("setup_notes must not contain email addresses or direct PII.")

    @property
    def unique_recording_key(self) -> str:
        return f"{self.participant_id}__{self.session_id}__{self.recording_id}"


@dataclass(frozen=True)
class RawObservationRecord:
    """Single logged frame-level pilot observation before any statistical trimming."""

    observation_index: int
    raw_timestamp_ms: Any
    analysis_timestamp_ms: int | None
    elapsed_ms: int | None
    timestamp_status: str
    timestamp_disposition: str
    frame_gap_ms: int | None
    face_detected: bool
    num_faces: int
    ear: float | None
    left_ear: float | None
    right_ear: float | None
    mar: float | None
    pitch: float | None
    yaw: float | None
    roll: float | None
    eye_valid: bool
    mouth_valid: bool
    pose_valid: bool
    measurement_valid: bool
    tracking_quality: str
    candidate_accepted: bool
    candidate_rejected: bool
    candidate_rejection_reason: str

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "observation_index": self.observation_index,
            "raw_timestamp_ms": self.raw_timestamp_ms,
            "analysis_timestamp_ms": "" if self.analysis_timestamp_ms is None else self.analysis_timestamp_ms,
            "elapsed_ms": "" if self.elapsed_ms is None else self.elapsed_ms,
            "timestamp_status": self.timestamp_status,
            "timestamp_disposition": self.timestamp_disposition,
            "frame_gap_ms": "" if self.frame_gap_ms is None else self.frame_gap_ms,
            "face_detected": self.face_detected,
            "num_faces": self.num_faces,
            "ear": "" if self.ear is None else round(float(self.ear), 6),
            "left_ear": "" if self.left_ear is None else round(float(self.left_ear), 6),
            "right_ear": "" if self.right_ear is None else round(float(self.right_ear), 6),
            "mar": "" if self.mar is None else round(float(self.mar), 6),
            "pitch": "" if self.pitch is None else round(float(self.pitch), 4),
            "yaw": "" if self.yaw is None else round(float(self.yaw), 4),
            "roll": "" if self.roll is None else round(float(self.roll), 4),
            "eye_valid": self.eye_valid,
            "mouth_valid": self.mouth_valid,
            "pose_valid": self.pose_valid,
            "measurement_valid": self.measurement_valid,
            "tracking_quality": self.tracking_quality,
            "candidate_accepted": self.candidate_accepted,
            "candidate_rejected": self.candidate_rejected,
            "candidate_rejection_reason": self.candidate_rejection_reason,
        }


@dataclass(frozen=True)
class PilotRecordingMetadata:
    """Complete self-describing metadata JSON contract stored with every pilot recording."""

    pilot_schema_version: str
    recording_uuid: str
    unique_recording_key: str
    participant_id: str
    session_id: str
    recording_id: str
    pilot_stage: str
    capture_condition: str
    camera_setup_id: str
    camera_position_tag: str
    lighting_condition: str
    glasses_worn: str
    camera_index: int | None
    frame_width: int
    frame_height: int
    reported_camera_fps: float | None
    target_duration_sec: float
    observed_duration_sec: float
    sampling_cadence_target_fps: float | None
    effective_fps: float | None
    application_version: str
    feature_schema_version: str
    calibration_schema_version: str
    timestamp_source: str
    capture_started_utc: str
    capture_ended_utc: str
    capture_status: str
    capture_failure_reason: str | None
    total_observations: int
    valid_timestamp_count: int
    timestamp_anomaly_counts: dict[str, int]
    valid_measurement_count: int
    face_detected_count: int
    candidate_calibration_reference: dict[str, Any]
    privacy: dict[str, Any]
    stage_b_review_acknowledged: bool
    setup_notes: str = ""
    non_medical_disclaimer: str = NON_CLINICAL_PILOT_NOTICE

    def to_dict(self) -> dict[str, Any]:
        return {
            "pilot_schema_version": self.pilot_schema_version,
            "recording_uuid": self.recording_uuid,
            "unique_recording_key": self.unique_recording_key,
            "participant_id": self.participant_id,
            "session_id": self.session_id,
            "recording_id": self.recording_id,
            "pilot_stage": self.pilot_stage,
            "capture_condition": self.capture_condition,
            "camera_setup_id": self.camera_setup_id,
            "camera_position_tag": self.camera_position_tag,
            "lighting_condition": self.lighting_condition,
            "glasses_worn": self.glasses_worn,
            "camera_index": self.camera_index,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "reported_camera_fps": self.reported_camera_fps,
            "target_duration_sec": self.target_duration_sec,
            "observed_duration_sec": self.observed_duration_sec,
            "sampling_cadence_target_fps": self.sampling_cadence_target_fps,
            "effective_fps": self.effective_fps,
            "application_version": self.application_version,
            "feature_schema_version": self.feature_schema_version,
            "calibration_schema_version": self.calibration_schema_version,
            "timestamp_source": self.timestamp_source,
            "capture_started_utc": self.capture_started_utc,
            "capture_ended_utc": self.capture_ended_utc,
            "capture_status": self.capture_status,
            "capture_failure_reason": self.capture_failure_reason,
            "total_observations": self.total_observations,
            "valid_timestamp_count": self.valid_timestamp_count,
            "timestamp_anomaly_counts": self.timestamp_anomaly_counts,
            "valid_measurement_count": self.valid_measurement_count,
            "face_detected_count": self.face_detected_count,
            "candidate_calibration_reference": self.candidate_calibration_reference,
            "privacy": self.privacy,
            "stage_b_review_acknowledged": self.stage_b_review_acknowledged,
            "setup_notes": self.setup_notes,
            "non_medical_disclaimer": self.non_medical_disclaimer,
            "metadata_notes": {
                "app_version": APP_VERSION,
                "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
                "feature_schema_version": PILOT_FEATURE_SCHEMA_VERSION,
                "thresholds_modified": False,
                "clinically_validated": False,
            },
        }
