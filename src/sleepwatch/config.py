"""Centralized configuration for SLEEPWATCH AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

# Project directory paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
ML_MODELS_DIR: Path = MODELS_DIR / "ml"
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_MANIFESTS_DIR: Path = DATA_DIR / "manifests"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
ML_OUTPUTS_DIR: Path = OUTPUTS_DIR / "ml"
SESSIONS_DIR: Path = OUTPUTS_DIR / "sessions"
DEFAULT_FACE_LANDMARKER_MODEL: Path = MODELS_DIR / "face_landmarker.task"

# Default video capture settings
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_FRAME_WIDTH: int = 640
DEFAULT_FRAME_HEIGHT: int = 480

# Default MediaPipe Face Landmarker settings
DEFAULT_NUM_FACES: int = 1
DEFAULT_RUNNING_MODE: str = "VIDEO"
DEFAULT_MIN_FACE_DETECTION_CONFIDENCE: float = 0.5
DEFAULT_MIN_FACE_PRESENCE_CONFIDENCE: float = 0.5
DEFAULT_MIN_TRACKING_CONFIDENCE: float = 0.5

# MediaPipe 478-landmark indices used for Phase 2 geometric feature extraction
# Six-point eye landmarks ordered as: [outer/inner corner1, upper1, upper2, corner2, lower2, lower1]
RIGHT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (362, 385, 387, 263, 373, 380)

# Mouth landmarks for MAR: horizontal corners (61, 291) and inner-lip vertical pairs
# (82-87 left-center, 13-14 center, 312-317 right-center)
MOUTH_HORIZONTAL_INDICES: tuple[int, int] = (61, 291)
MOUTH_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = ((82, 87), (13, 14), (312, 317))
MOUTH_MAR_INDICES: tuple[int, ...] = (61, 291, 13, 14, 82, 87, 312, 317)

# Six facial landmarks used for 3D-to-2D solvePnP head pose estimation:
# 1 (nose tip), 152 (chin), 33 (right eye outer), 263 (left eye outer), 61 (mouth right), 291 (mouth left)
HEAD_POSE_LANDMARK_INDICES: tuple[int, int, int, int, int, int] = (1, 152, 33, 263, 61, 291)

# Neutral-face calibration defaults
CALIBRATION_SCHEMA_VERSION: str = "1.0"
DEFAULT_CALIBRATION_DURATION_SEC: float = 6.0
DEFAULT_CALIBRATION_MIN_DURATION_SEC: float = 2.0
DEFAULT_CALIBRATION_MIN_SAMPLES: int = 30
DEFAULT_CALIBRATION_PATH: Path = OUTPUTS_DIR / "calibration" / "neutral_baseline.json"


@dataclass(frozen=True)
class CalibrationQualityConfig:
    """Quality thresholds used ONLY to gate neutral-face calibration samples.

    Note: These bounds filter out obvious blinks, open-mouth speaking, extreme head turns,
    and unstable motion during neutral baseline capture. They are NOT universal
    drowsiness detection thresholds.
    """

    min_ear: float = 0.18
    min_single_eye_ear: float = 0.12
    max_ear: float = 0.65
    max_mar: float = 0.15
    max_abs_yaw_deg: float = 20.0
    max_abs_roll_deg: float = 20.0
    max_abs_pitch_deg: float = 35.0
    max_ear_delta: float = 0.08
    max_mar_delta: float = 0.06
    max_pose_delta_deg: float = 8.0
    max_delta_gap_ms: int = 500
    max_ear_std: float = 0.06
    max_mar_std: float = 0.05
    max_pose_std_deg: float = 8.0
    min_acceptance_ratio: float = 0.25
    outlier_mad_multiplier: float = 3.5
    min_samples_for_outlier_filter: int = 8
    ear_outlier_min_band: float = 0.05
    mar_outlier_min_band: float = 0.03
    pose_outlier_min_band_deg: float = 5.0
    max_ear_iqr: float = 0.08
    max_mar_iqr: float = 0.06
    max_pose_iqr_deg: float = 10.0

    def __post_init__(self) -> None:
        if self.min_ear <= 0.0 or self.min_ear >= self.max_ear:
            raise ValueError(
                f"Require 0 < min_ear < max_ear, got min_ear={self.min_ear}, max_ear={self.max_ear}."
            )
        if self.min_single_eye_ear <= 0.0 or self.min_single_eye_ear > self.min_ear:
            raise ValueError(
                f"Require 0 < min_single_eye_ear <= min_ear, got {self.min_single_eye_ear}."
            )
        if self.max_mar <= 0.0:
            raise ValueError(f"max_mar must be > 0, got {self.max_mar}.")
        if self.max_delta_gap_ms <= 0:
            raise ValueError(f"max_delta_gap_ms must be > 0, got {self.max_delta_gap_ms}.")
        if not 0.0 < self.min_acceptance_ratio <= 1.0:
            raise ValueError(
                f"min_acceptance_ratio must be in (0, 1], got {self.min_acceptance_ratio}."
            )
        if self.min_samples_for_outlier_filter < 3:
            raise ValueError(
                f"min_samples_for_outlier_filter must be >= 3, got {self.min_samples_for_outlier_filter}."
            )
        for name in (
            "max_abs_yaw_deg",
            "max_abs_roll_deg",
            "max_abs_pitch_deg",
            "max_ear_delta",
            "max_mar_delta",
            "max_pose_delta_deg",
            "max_ear_std",
            "max_mar_std",
            "max_pose_std_deg",
            "outlier_mad_multiplier",
            "ear_outlier_min_band",
            "mar_outlier_min_band",
            "pose_outlier_min_band_deg",
            "max_ear_iqr",
            "max_mar_iqr",
            "max_pose_iqr_deg",
        ):
            val = getattr(self, name)
            if val <= 0.0:
                raise ValueError(f"{name} must be > 0, got {val}.")

# Blendshape names shown in the Phase 1 demo overlay.
# Note: These are raw facial movement scores from MediaPipe, NOT drowsiness probabilities.
DEFAULT_DISPLAY_BLENDSHAPES: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "browInnerUp",
)

VALID_RUNNING_MODES: frozenset[str] = frozenset({"IMAGE", "VIDEO"})


@dataclass(frozen=True)
class VideoConfig:
    """Configuration for webcam or recorded video input."""

    source: int | Path = DEFAULT_CAMERA_INDEX
    frame_width: int = DEFAULT_FRAME_WIDTH
    frame_height: int = DEFAULT_FRAME_HEIGHT

    def __post_init__(self) -> None:
        if isinstance(self.source, bool):
            raise ValueError("Video source cannot be a boolean; pass a camera index (int) or file path.")
        if isinstance(self.source, int) and self.source < 0:
            raise ValueError(f"Camera index must be >= 0, got {self.source}.")
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError(
                f"Frame dimensions must be positive, got {self.frame_width}x{self.frame_height}."
            )


@dataclass(frozen=True)
class FaceLandmarkerConfig:
    """Configuration for the MediaPipe Face Landmarker Tasks API wrapper."""

    model_path: Path = DEFAULT_FACE_LANDMARKER_MODEL
    running_mode: str = DEFAULT_RUNNING_MODE
    num_faces: int = DEFAULT_NUM_FACES
    min_face_detection_confidence: float = DEFAULT_MIN_FACE_DETECTION_CONFIDENCE
    min_face_presence_confidence: float = DEFAULT_MIN_FACE_PRESENCE_CONFIDENCE
    min_tracking_confidence: float = DEFAULT_MIN_TRACKING_CONFIDENCE
    output_face_blendshapes: bool = True
    output_facial_transformation_matrixes: bool = True

    def __post_init__(self) -> None:
        normalized_mode = self.running_mode.upper()
        object.__setattr__(self, "running_mode", normalized_mode)
        object.__setattr__(self, "model_path", Path(self.model_path))

        if normalized_mode not in VALID_RUNNING_MODES:
            raise ValueError(
                f"running_mode must be one of {sorted(VALID_RUNNING_MODES)}, got {self.running_mode!r}."
            )
        if self.num_faces < 1:
            raise ValueError(f"num_faces must be >= 1, got {self.num_faces}.")

        for field_name in (
            "min_face_detection_confidence",
            "min_face_presence_confidence",
            "min_tracking_confidence",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {value}.")


@dataclass(frozen=True)
class TemporalConfig:
    """Configurable thresholds and rolling window durations for Phase 3 temporal analysis.

    Note: ``POSSIBLE_SLEEP`` is a rule-based temporal warning based on sustained eye
    closure and visible posture cues, NOT a medical diagnosis or confirmed sleep state.
    """

    # Rolling window & tracking hygiene
    window_duration_ms: int = 30_000
    max_history_ms: int = 60_000
    max_frame_gap_ms: int = 1_000
    max_tracked_samples: int = 3_600

    # Personalized eye-closure & blink settings
    ear_close_ratio: float = 0.62
    ear_reopen_ratio: float = 0.68
    default_ear_close_threshold: float = 0.21
    min_blink_duration_ms: int = 60
    max_blink_duration_ms: int = 500
    min_inter_blink_ms: int = 100
    prolonged_closure_duration_ms: int = 800
    possible_sleep_closure_ms: int = 2_500

    # PERCLOS settings
    min_valid_observation_ms: int = 10_000

    # Possible yawn detection settings (MAR relative to neutral baseline)
    yawn_mar_delta_threshold: float = 0.28
    default_mar_yawn_threshold: float = 0.35
    yawn_reopen_ratio: float = 0.85
    yawn_min_duration_ms: int = 1_500
    yawn_cooldown_ms: int = 4_000

    # Head nod detection settings (relative downward pitch drop from neutral baseline)
    head_nod_pitch_drop_deg: float = 12.0
    head_nod_recovery_deg: float = 6.0
    head_nod_min_duration_ms: int = 400
    head_nod_max_duration_ms: int = 8_000
    head_nod_cooldown_ms: int = 1_000
    max_reliable_yaw_deg: float = 40.0

    # Rule-based alertness classifier & hysteresis settings
    max_missing_face_percentage: float = 50.0
    max_face_absent_ms: int = 3_000
    perclos_slightly_drowsy_pct: float = 15.0
    perclos_highly_drowsy_pct: float = 30.0
    slow_blink_duration_ms: int = 300
    escalation_persistence_ms: int = 1_000
    recovery_persistence_ms: int = 2_000
    possible_sleep_persistence_ms: int = 0

    def __post_init__(self) -> None:
        if self.window_duration_ms <= 0 or self.max_history_ms < self.window_duration_ms:
            raise ValueError(
                "Require 0 < window_duration_ms <= max_history_ms, got "
                f"{self.window_duration_ms} and {self.max_history_ms}."
            )
        if self.max_frame_gap_ms <= 0 or self.max_tracked_samples < 2:
            raise ValueError("max_frame_gap_ms must be > 0 and max_tracked_samples >= 2.")
        if not 0.0 < self.ear_close_ratio <= self.ear_reopen_ratio < 1.0:
            raise ValueError("Require 0 < ear_close_ratio <= ear_reopen_ratio < 1.0.")
        if self.min_blink_duration_ms <= 0 or self.max_blink_duration_ms < self.min_blink_duration_ms:
            raise ValueError("Require 0 < min_blink_duration_ms <= max_blink_duration_ms.")
        if self.prolonged_closure_duration_ms <= self.max_blink_duration_ms:
            raise ValueError("prolonged_closure_duration_ms must exceed max_blink_duration_ms.")
        if self.possible_sleep_closure_ms <= self.prolonged_closure_duration_ms:
            raise ValueError("possible_sleep_closure_ms must exceed prolonged_closure_duration_ms.")
        if self.min_valid_observation_ms <= 0:
            raise ValueError("min_valid_observation_ms must be > 0.")
        if self.yawn_min_duration_ms <= 0 or self.yawn_cooldown_ms < 0:
            raise ValueError("yawn_min_duration_ms must be > 0 and yawn_cooldown_ms >= 0.")
        if self.head_nod_recovery_deg >= self.head_nod_pitch_drop_deg:
            raise ValueError("head_nod_recovery_deg must be < head_nod_pitch_drop_deg.")
        if not 0.0 < self.perclos_slightly_drowsy_pct < self.perclos_highly_drowsy_pct <= 100.0:
            raise ValueError("Require 0 < perclos_slightly_drowsy_pct < perclos_highly_drowsy_pct <= 100.")
        if (
            self.escalation_persistence_ms < 0
            or self.recovery_persistence_ms < 0
            or self.possible_sleep_persistence_ms < 0
        ):
            raise ValueError("Persistence durations must be >= 0.")


SUPPORTED_ML_SCHEMA_VERSIONS: tuple[str, ...] = ("1.0", "2.0", "2.1")
RECOMMENDED_EXTRACTION_TARGET_FPS: float = 15.0


@dataclass(frozen=True)
class MLConfig:
    """Configuration for Phase 4 ML feature extraction, splitting, training, and artifacts."""

    feature_schema_version: str = "1.0"
    window_duration_ms: int = 30_000
    window_step_ms: int = 10_000
    min_valid_observation_ms: int = 10_000
    test_size: float = 0.2
    n_cv_splits: int = 5
    random_state: int = 42
    comparison_metric: str = "macro_f1"
    models_dir: Path = ML_MODELS_DIR
    outputs_dir: Path = ML_OUTPUTS_DIR

    def __post_init__(self) -> None:
        object.__setattr__(self, "models_dir", Path(self.models_dir))
        object.__setattr__(self, "outputs_dir", Path(self.outputs_dir))
        if self.feature_schema_version not in SUPPORTED_ML_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported feature_schema_version {self.feature_schema_version!r}; "
                f"expected one of {SUPPORTED_ML_SCHEMA_VERSIONS}."
            )
        if self.window_duration_ms <= 0 or self.window_step_ms <= 0:
            raise ValueError("window_duration_ms and window_step_ms must be > 0.")
        if self.min_valid_observation_ms <= 0:
            raise ValueError("min_valid_observation_ms must be > 0.")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError(f"test_size must be in (0, 1), got {self.test_size}.")
        if self.n_cv_splits < 2:
            raise ValueError(f"n_cv_splits must be >= 2, got {self.n_cv_splits}.")


@dataclass(frozen=True)
class DashboardConfig:
    """Configuration for Phase 5 local web dashboard and persistent session analytics."""

    host: str = "127.0.0.1"
    port: int = 8050
    sessions_dir: Path = SESSIONS_DIR
    stream_max_fps: float = 15.0
    sample_log_interval_ms: int = 1_000
    ml_inference_interval_ms: int = 1_000
    max_timeline_points: int = 3_600
    max_live_chart_points: int = 180
    max_alert_events: int = 200

    def __post_init__(self) -> None:
        object.__setattr__(self, "sessions_dir", Path(self.sessions_dir))
        if not 1 <= self.port <= 65535:
            raise ValueError(f"Dashboard port must be in 1..65535, got {self.port}.")
        if self.stream_max_fps <= 0.0:
            raise ValueError("stream_max_fps must be > 0.")
        if self.sample_log_interval_ms <= 0 or self.max_timeline_points < 10:
            raise ValueError("sample_log_interval_ms must be > 0 and max_timeline_points >= 10.")
        if self.ml_inference_interval_ms < 0:
            raise ValueError(
                f"ml_inference_interval_ms must be >= 0, got {self.ml_inference_interval_ms}."
            )


VALID_AUDIO_FAILURE_MODES: frozenset[str] = frozenset({"degrade", "raise"})


def validate_audio_volume(value: float, name: str = "volume") -> float:
    """Validate and return an audio volume scalar in ``[0.0, 1.0]``."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float in [0.0, 1.0], got bool {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float in [0.0, 1.0], got {value!r}.") from exc
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be finite and between 0.0 and 1.0, got {value!r}.")
    return numeric


def validate_non_negative_ms(value: int, name: str = "interval_ms") -> int:
    """Validate and return a non-negative integer duration in milliseconds."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative int, got bool {value!r}.")
    try:
        numeric = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}.") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer millisecond value, got {value!r}.")
    if numeric < 0:
        raise ValueError(f"{name} must be >= 0 ms, got {numeric}.")
    return numeric


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for Phase 7 Smart Audio Alert Engine & AlertStateManager.

    Audio alerts are disabled by default (``audio_enabled=False``) until Phase 7.2
    integration and validation are completed.
    """

    audio_enabled: bool = False
    muted: bool = False
    speech_enabled: bool = False
    warning_volume: float = 0.6
    critical_volume: float = 0.9
    warning_cooldown_ms: int = 8_000
    critical_cooldown_ms: int = 2_000
    critical_repeat_interval_ms: int = 3_000
    speech_cooldown_ms: int = 12_000
    speech_voice: str | None = None
    device_failure_mode: str = "degrade"
    warning_sound_path: Path | None = None
    critical_sound_path: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.audio_enabled, bool):
            raise ValueError(f"audio_enabled must be a bool, got {self.audio_enabled!r}.")
        if not isinstance(self.muted, bool):
            raise ValueError(f"muted must be a bool, got {self.muted!r}.")
        if not isinstance(self.speech_enabled, bool):
            raise ValueError(f"speech_enabled must be a bool, got {self.speech_enabled!r}.")

        object.__setattr__(
            self,
            "warning_volume",
            validate_audio_volume(self.warning_volume, "warning_volume"),
        )
        object.__setattr__(
            self,
            "critical_volume",
            validate_audio_volume(self.critical_volume, "critical_volume"),
        )
        object.__setattr__(
            self,
            "warning_cooldown_ms",
            validate_non_negative_ms(self.warning_cooldown_ms, "warning_cooldown_ms"),
        )
        object.__setattr__(
            self,
            "critical_cooldown_ms",
            validate_non_negative_ms(self.critical_cooldown_ms, "critical_cooldown_ms"),
        )
        object.__setattr__(
            self,
            "critical_repeat_interval_ms",
            validate_non_negative_ms(
                self.critical_repeat_interval_ms, "critical_repeat_interval_ms"
            ),
        )
        object.__setattr__(
            self,
            "speech_cooldown_ms",
            validate_non_negative_ms(self.speech_cooldown_ms, "speech_cooldown_ms"),
        )
        if self.speech_voice is not None:
            if not isinstance(self.speech_voice, str) or not self.speech_voice.strip():
                raise ValueError("speech_voice must be a non-empty string or None.")
            object.__setattr__(self, "speech_voice", self.speech_voice.strip())

        normalized_mode = str(self.device_failure_mode).strip().lower()
        object.__setattr__(self, "device_failure_mode", normalized_mode)
        if normalized_mode not in VALID_AUDIO_FAILURE_MODES:
            raise ValueError(
                f"device_failure_mode must be one of {sorted(VALID_AUDIO_FAILURE_MODES)}, "
                f"got {self.device_failure_mode!r}."
            )

        if self.warning_sound_path is not None:
            object.__setattr__(self, "warning_sound_path", Path(self.warning_sound_path))
        if self.critical_sound_path is not None:
            object.__setattr__(self, "critical_sound_path", Path(self.critical_sound_path))


@dataclass(frozen=True)
class SleepWatchConfig:
    """Top-level configuration container for SLEEPWATCH AI."""

    project_root: Path = PROJECT_ROOT
    models_dir: Path = MODELS_DIR
    data_dir: Path = DATA_DIR
    outputs_dir: Path = OUTPUTS_DIR
    video: VideoConfig = field(default_factory=VideoConfig)
    landmarker: FaceLandmarkerConfig = field(default_factory=FaceLandmarkerConfig)
    calibration_quality: CalibrationQualityConfig = field(default_factory=CalibrationQualityConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    display_blendshapes: tuple[str, ...] = DEFAULT_DISPLAY_BLENDSHAPES
