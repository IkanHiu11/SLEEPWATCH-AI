"""Isolated Calibration Pilot Acquisition & Data Quality Analysis Infrastructure (Phase 4.1.9).

This package lives strictly under ``scripts/calibration_pilot/`` and is intentionally
isolated from the production ``sleepwatch`` monitoring pipeline so exploratory pilot
captures, reports, and candidate diagnostics cannot alter production thresholds or
automatically load into live monitoring sessions.
"""

from __future__ import annotations

from scripts.calibration_pilot.analyzer import (
    analyze_pilot_corpus,
    analyze_pilot_recording,
    evaluate_timestamp_sequence,
)
from scripts.calibration_pilot.capture import (
    PilotAcquisitionError,
    PilotAcquisitionService,
    PilotAcquisitionStateError,
    run_stream_pilot_capture,
)
from scripts.calibration_pilot.models import (
    DEFAULT_PILOT_DURATION_SEC,
    MEASUREMENT_CSV_COLUMNS,
    NON_CLINICAL_PILOT_NOTICE,
    PILOT_SCHEMA_VERSION,
    PARTICIPANT_INSTRUCTIONS,
    CaptureCondition,
    CaptureStatus,
    PilotCaptureConfig,
    PilotPrivacyConfig,
    PilotRecordingMetadata,
    PilotStage,
    RawObservationRecord,
    validate_camera_setup_id,
    validate_participant_id,
    validate_recording_id,
    validate_session_id,
)
from scripts.calibration_pilot.storage import (
    CorruptedPilotRecordError,
    DuplicateIdentifierError,
    InvalidIdentifierError,
    PilotStorage,
)

__all__ = [
    "CALIBRATION_PILOT_READY",
    "CaptureCondition",
    "CaptureStatus",
    "CorruptedPilotRecordError",
    "DEFAULT_PILOT_DURATION_SEC",
    "DuplicateIdentifierError",
    "InvalidIdentifierError",
    "MEASUREMENT_CSV_COLUMNS",
    "NON_CLINICAL_PILOT_NOTICE",
    "PARTICIPANT_INSTRUCTIONS",
    "PILOT_SCHEMA_VERSION",
    "PilotAcquisitionError",
    "PilotAcquisitionService",
    "PilotAcquisitionStateError",
    "PilotCaptureConfig",
    "PilotPrivacyConfig",
    "PilotRecordingMetadata",
    "PilotStage",
    "PilotStorage",
    "RawObservationRecord",
    "analyze_pilot_corpus",
    "analyze_pilot_recording",
    "evaluate_timestamp_sequence",
    "run_stream_pilot_capture",
    "validate_camera_setup_id",
    "validate_participant_id",
    "validate_recording_id",
    "validate_session_id",
]

CALIBRATION_PILOT_READY = True
