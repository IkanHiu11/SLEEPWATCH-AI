"""ML feature builder reusing the Phase 1–3 geometric and temporal pipelines."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import queue
import re
import shutil
import time
from typing import Any, Callable, Iterable, Iterator
import uuid

import cv2
import numpy as np
import pandas as pd

from sleepwatch.calibration import (
    CalibrationBaseline,
    CalibrationState,
    NeutralCalibrator,
)
from sleepwatch.config import (
    CalibrationQualityConfig,
    DEFAULT_CALIBRATION_MIN_SAMPLES,
    FaceLandmarkerConfig,
    MLConfig,
    RECOMMENDED_EXTRACTION_TARGET_FPS,
    TemporalConfig,
)
from sleepwatch.face_landmarker import FaceLandmarkerWrapper
from sleepwatch.features import FeatureExtractor, FrameFeatures
from sleepwatch.ml.dataset_manifest import DatasetManifest, ManifestSample
from sleepwatch.ml.label_mapping import map_to_target_label
from sleepwatch.temporal import TemporalAnalysisPipeline, WindowSummary
from sleepwatch.temporal.window_analyzer import clip_interval_to_window
from sleepwatch.video_io import VideoInput


class FeatureSchemaError(ValueError):
    """Raised when feature names or ordering do not match the expected ML schema."""


FEATURE_SCHEMA_V1: str = "1.0"
FEATURE_SCHEMA_V2: str = "2.0"
FEATURE_SCHEMA_V2_1: str = "2.1"

# Minimum window ear_p90 denominator required before computing ear_p10_to_p90_ratio
# to guard against near-zero landmark collapse amplification.
MIN_EAR_RATIO_DENOMINATOR: float = 0.01

# Explicit calibration and threshold provenance vocabulary (Phase 4.1.4+).
CALIBRATION_STATUS_ACCEPTED: str = "accepted_personal_baseline"
CALIBRATION_STATUS_PROXY_ACCEPTED: str = "accepted_opening_segment_proxy"
CALIBRATION_STATUS_PROXY_REJECTED: str = "proxy_calibration_rejected"
CALIBRATION_STATUS_PROXY_INSUFFICIENT: str = "proxy_calibration_insufficient_data"
CALIBRATION_STATUS_UNAVAILABLE: str = "uncalibrated_no_baseline"

THRESHOLD_SOURCE_ACCEPTED: str = "accepted_personal_baseline"
THRESHOLD_SOURCE_PROXY: str = "opening_segment_proxy"
THRESHOLD_SOURCE_FIXED_FALLBACK: str = "fixed_default_fallback"
THRESHOLD_SOURCE_UNAVAILABLE: str = "none_unavailable"

# Canonical ordered ML feature names (schema v1.0, preserved for backward compatibility).
# Saved Phase 4 v1.0 models depend on this exact schema.
FEATURE_NAMES: tuple[str, ...] = (
    # Eye features (10)
    "avg_ear",
    "left_ear",
    "right_ear",
    "relative_ear_to_baseline",
    "perclos",
    "blink_count",
    "blink_rate_per_min",
    "avg_blink_duration_ms",
    "prolonged_closure_count",
    "max_eye_closure_duration_ms",
    # Mouth features (4)
    "avg_mar",
    "relative_mar_to_baseline",
    "possible_yawn_count",
    "possible_yawn_rate_per_min",
    # Head pose features (5)
    "relative_pitch_deg",
    "relative_yaw_deg",
    "relative_roll_deg",
    "head_nod_count",
    "active_head_down_ms",
    # Observation quality (3)
    "valid_observation_ms",
    "missing_face_percentage",
    "valid_measurement_count",
)

# Proposed Phase 4.1.3 ordered ML feature names (schema v2.0).
# Removes FPS proxy valid_measurement_count, eliminates count/rate & ms/ratio collinearities,
# normalizes head_nod_count -> head_nod_rate_per_min, and replaces raw counts with
# time-based measurement_coverage_ratio.
FEATURE_NAMES_V2: tuple[str, ...] = (
    # Eye features (9)
    "avg_ear",
    "left_ear",
    "right_ear",
    "relative_ear_to_baseline",
    "perclos",
    "blink_rate_per_min",
    "avg_blink_duration_ms",
    "prolonged_closure_count",
    "max_eye_closure_duration_ms",
    # Mouth features (3)
    "avg_mar",
    "relative_mar_to_baseline",
    "possible_yawn_rate_per_min",
    # Head pose features (5)
    "relative_pitch_deg",
    "relative_yaw_deg",
    "relative_roll_deg",
    "head_nod_rate_per_min",
    "active_head_down_ms",
    # Observation quality (2)
    "measurement_coverage_ratio",
    "missing_face_percentage",
)

# Phase 4.1.4 ordered ML feature names (schema v2.1 — full 26 features).
# Strictly separates 13 calibration-independent features (including scale-invariant
# distributional metrics) from 13 personal-baseline-dependent features (including
# threshold-dependent PERCLOS/blinks/yawns/nods and relative_* ratios/deltas).
# Uncalibrated V2.1 extraction keeps all 13 baseline-dependent features strictly NaN
# instead of fabricating fixed EAR 0.21, MAR 0.35, or pitch/yaw 0.0 deg fallbacks.
FEATURE_NAMES_V2_1: tuple[str, ...] = (
    # Eye features (14): 8 calibration-independent + 6 baseline-dependent
    "avg_ear",
    "left_ear",
    "right_ear",
    "ear_std",
    "ear_iqr",
    "ear_p10",
    "ear_p90",
    "ear_p10_to_p90_ratio",
    "relative_ear_to_baseline",
    "perclos",
    "blink_rate_per_min",
    "avg_blink_duration_ms",
    "prolonged_closure_count",
    "max_eye_closure_duration_ms",
    # Mouth features (4): 2 calibration-independent + 2 baseline-dependent
    "avg_mar",
    "mar_std",
    "relative_mar_to_baseline",
    "possible_yawn_rate_per_min",
    # Head pose features (6): 1 calibration-independent + 5 baseline-dependent
    "pitch_std",
    "relative_pitch_deg",
    "relative_yaw_deg",
    "relative_roll_deg",
    "head_nod_rate_per_min",
    "active_head_down_ms",
    # Observation quality (2): 2 calibration-independent
    "measurement_coverage_ratio",
    "missing_face_percentage",
)

# Approved 13 calibration-independent V2.1 core ML features (preserving canonical order).
CORE_TEMPORAL_FEATURE_NAMES_V2_1: tuple[str, ...] = (
    "avg_ear",
    "left_ear",
    "right_ear",
    "ear_std",
    "ear_iqr",
    "ear_p10",
    "ear_p90",
    "ear_p10_to_p90_ratio",
    "avg_mar",
    "mar_std",
    "pitch_std",
    "measurement_coverage_ratio",
    "missing_face_percentage",
)
CALIBRATION_INDEPENDENT_FEATURES_V2_1: tuple[str, ...] = CORE_TEMPORAL_FEATURE_NAMES_V2_1

# Approved 13 personal-baseline-dependent V2.1 features (NaN whenever no ACCEPTED baseline exists).
BASELINE_DEPENDENT_FEATURES_V2_1: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES_V2_1 if name not in CORE_TEMPORAL_FEATURE_NAMES_V2_1
)

# Baseline-relative features unavailable when neutral calibration is absent.
UNBASELINE_EXCLUDED_FEATURES: tuple[str, ...] = (
    "relative_ear_to_baseline",
    "relative_mar_to_baseline",
    "relative_pitch_deg",
    "relative_yaw_deg",
    "relative_roll_deg",
)

# Approved 17 uncalibrated core temporal features (v1.0).
CORE_TEMPORAL_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name not in UNBASELINE_EXCLUDED_FEATURES
)

# Approved 14 uncalibrated core temporal features (v2.0).
CORE_TEMPORAL_FEATURE_NAMES_V2: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES_V2 if name not in UNBASELINE_EXCLUDED_FEATURES
)

FEATURE_SCHEMAS_BY_VERSION: dict[str, tuple[tuple[str, ...], ...]] = {
    FEATURE_SCHEMA_V1: (FEATURE_NAMES, CORE_TEMPORAL_FEATURE_NAMES),
    FEATURE_SCHEMA_V2: (FEATURE_NAMES_V2, CORE_TEMPORAL_FEATURE_NAMES_V2),
    FEATURE_SCHEMA_V2_1: (FEATURE_NAMES_V2_1, CORE_TEMPORAL_FEATURE_NAMES_V2_1),
}

# Canonical feature schemas accepted by saved model artifacts and MLPredictor.
APPROVED_FEATURE_SCHEMAS: tuple[tuple[str, ...], ...] = (
    FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES,
    FEATURE_NAMES_V2,
    CORE_TEMPORAL_FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
)

FEATURE_SPECS_V2: dict[str, dict[str, Any]] = {
    "avg_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean binocular Eye Aspect Ratio across valid face frames in (cutoff_ms, now_ms].",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid EAR frames exist.",
    },
    "left_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean anatomical left-eye EAR in (cutoff_ms, now_ms]; retained for ocular/camera asymmetry.",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or left EAR is unavailable.",
    },
    "right_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean anatomical right-eye EAR in (cutoff_ms, now_ms]; retained for ocular/camera asymmetry.",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or right EAR is unavailable.",
    },
    "relative_ear_to_baseline": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Ratio avg_ear / baseline.ear relative to an ACCEPTED personal neutral baseline.",
        "baseline_dependent": True,
        "missing_value_behavior": "NaN whenever no ACCEPTED baseline exists (never zero-filled or defaulted to 0.21).",
    },
    "perclos": {
        "category": "eye",
        "unit": "percent (%)",
        "description": "Percentage of valid observation time in (cutoff_ms, now_ms] with average_ear < ear_close_threshold.",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms.",
    },
    "blink_rate_per_min": {
        "category": "eye",
        "unit": "events / minute",
        "description": "Completed normal blinks per minute normalized by valid_observation_ms (replaces collinear blink_count).",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms; genuine 0.0 when observed with 0 blinks.",
    },
    "avg_blink_duration_ms": {
        "category": "eye",
        "unit": "milliseconds (ms)",
        "description": "Mean duration of completed blinks whose end falls in (cutoff_ms, now_ms].",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when blink_count == 0 (filled row-locally to 0.0 inside ML preprocessing only when blink rate == 0.0).",
    },
    "prolonged_closure_count": {
        "category": "eye",
        "unit": "count (events/window)",
        "description": "Completed prolonged eye closures (>= 800 ms) ending inside (cutoff_ms, now_ms].",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 (empty/unobserved window).",
    },
    "max_eye_closure_duration_ms": {
        "category": "eye",
        "unit": "milliseconds (ms)",
        "description": "Longest eye closure episode clipped strictly to [cutoff_ms, now_ms] (bounded <= window_duration_ms).",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0; genuine 0.0 when observed with no closures.",
    },
    "avg_mar": {
        "category": "mouth",
        "unit": "ratio (unitless)",
        "description": "Mean Mouth Aspect Ratio across valid face frames in (cutoff_ms, now_ms].",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid MAR frames exist.",
    },
    "relative_mar_to_baseline": {
        "category": "mouth",
        "unit": "ratio delta (unitless)",
        "description": "Signed difference avg_mar - baseline.mar relative to an ACCEPTED personal neutral baseline.",
        "baseline_dependent": True,
        "missing_value_behavior": "NaN whenever no ACCEPTED baseline exists.",
    },
    "possible_yawn_rate_per_min": {
        "category": "mouth",
        "unit": "events / minute",
        "description": "Possible sustained yawn triggers per minute normalized by valid_observation_ms (replaces collinear possible_yawn_count).",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms; genuine 0.0 when observed with 0 yawns.",
    },
    "relative_pitch_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Mean (pitch - baseline.pitch) across valid pose frames in (cutoff_ms, now_ms].",
        "baseline_dependent": True,
        "missing_value_behavior": "NaN whenever no ACCEPTED baseline exists or pose is unavailable.",
    },
    "relative_yaw_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Signed mean (yaw - baseline.yaw) across valid pose frames in (cutoff_ms, now_ms]; symmetric left/right turns cancel toward 0.0 (preserved identically across offline/live inference).",
        "baseline_dependent": True,
        "missing_value_behavior": "NaN whenever no ACCEPTED baseline exists or pose is unavailable.",
    },
    "relative_roll_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Signed mean (roll - baseline.roll) across valid pose frames in (cutoff_ms, now_ms]; symmetric left/right tilts cancel toward 0.0 (preserved identically across offline/live inference).",
        "baseline_dependent": True,
        "missing_value_behavior": "NaN whenever no ACCEPTED baseline exists or pose is unavailable.",
    },
    "head_nod_rate_per_min": {
        "category": "head_pose",
        "unit": "events / minute",
        "description": "Completed head-nod cycles per minute normalized by valid_observation_ms (replaces raw head_nod_count).",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms; genuine 0.0 when observed with 0 nods.",
    },
    "active_head_down_ms": {
        "category": "head_pose",
        "unit": "milliseconds (ms)",
        "description": "Active ongoing downward head posture clipped strictly to [cutoff_ms, now_ms] (bounded <= window_duration_ms).",
        "baseline_dependent": False,
        "missing_value_behavior": "NaN when valid_observation_ms <= 0; genuine 0.0 when observed upright.",
    },
    "measurement_coverage_ratio": {
        "category": "quality",
        "unit": "ratio in [0.0, 1.0]",
        "description": "Time-based fraction valid_observation_ms / window_duration_ms across verified timestamp intervals (<= max_frame_gap_ms). FPS-independent.",
        "baseline_dependent": False,
        "missing_value_behavior": "0.0 when valid_observation_ms <= 0 (empty or all-dropped window); NaN only if window_duration_ms <= 0.",
    },
    "missing_face_percentage": {
        "category": "quality",
        "unit": "percent (%)",
        "description": "Percentage of accounted tracked time in window where face_detected was False.",
        "baseline_dependent": False,
        "missing_value_behavior": "100.0 when no face-detected intervals exist inside contiguous tracked intervals.",
    },
}


FEATURE_SPECS_V2_1: dict[str, dict[str, Any]] = {
    "avg_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean binocular EAR across valid face frames with average_ear > 0 in (cutoff_ms, now_ms]. Not a standalone drowsiness indicator across uncalibrated individuals.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid EAR frames exist.",
    },
    "left_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean anatomical left-eye EAR across valid face frames with left_ear > 0 in (cutoff_ms, now_ms].",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid positive left EAR frames exist.",
    },
    "right_ear": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Mean anatomical right-eye EAR across valid face frames with right_ear > 0 in (cutoff_ms, now_ms].",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid positive right EAR frames exist.",
    },
    "ear_std": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Within-window population standard deviation (ddof=0) of valid average_ear > 0 in (cutoff_ms, now_ms]. Captures total EAR dispersion without assuming a fixed threshold; not a substitute for personalized PERCLOS.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid EAR frames exist.",
    },
    "ear_iqr": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Within-window interquartile range (p75 - p25) of valid average_ear > 0 in (cutoff_ms, now_ms]. Robust to sparse brief blinks; captures central eyelid dispersion.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid EAR frames exist.",
    },
    "ear_p10": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Within-window 10th percentile of valid average_ear > 0 in (cutoff_ms, now_ms]. Captures lower-tail EAR without fixed 0.21 cutoff.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid EAR frames exist.",
    },
    "ear_p90": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Within-window 90th percentile of valid average_ear > 0 in (cutoff_ms, now_ms]. Reflects upper-tail eye opening in window unless eyes stay closed >= 90% of the window.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid EAR frames exist.",
    },
    "ear_p10_to_p90_ratio": {
        "category": "eye",
        "unit": "ratio in (0.0, 1.0]",
        "description": "Scale-normalized within-window tail ratio ear_p10 / ear_p90 when ear_p90 >= 0.01. Equal to ~1.0 for both continuously open and continuously closed eyes; requires distributional context.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms, fewer than 2 valid EAR frames exist, or ear_p90 < 0.01.",
    },
    "relative_ear_to_baseline": {
        "category": "eye",
        "unit": "ratio (unitless)",
        "description": "Ratio avg_ear / baseline.ear relative to an ACCEPTED personal neutral baseline.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists or valid_observation_ms <= 0.",
    },
    "perclos": {
        "category": "eye",
        "unit": "percent (%)",
        "description": "Percentage of valid observation time with average_ear < baseline.ear * ear_close_ratio using an ACCEPTED personal baseline.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to 0.21) or valid_observation_ms < min_valid_observation_ms.",
    },
    "blink_rate_per_min": {
        "category": "eye",
        "unit": "events / minute",
        "description": "Completed normal blinks per minute normalized by valid_observation_ms using personalized blink thresholds.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to 0.21) or valid_observation_ms < min_valid_observation_ms.",
    },
    "avg_blink_duration_ms": {
        "category": "eye",
        "unit": "milliseconds (ms)",
        "description": "Mean duration of completed blinks in (cutoff_ms, now_ms] using personalized blink thresholds.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists, valid_observation_ms <= 0, or blink_count == 0.",
    },
    "prolonged_closure_count": {
        "category": "eye",
        "unit": "count (events/window)",
        "description": "Completed prolonged eye closures (>= 800 ms) ending inside (cutoff_ms, now_ms] using personalized EAR thresholds.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to 0.21) or valid_observation_ms <= 0.",
    },
    "max_eye_closure_duration_ms": {
        "category": "eye",
        "unit": "milliseconds (ms)",
        "description": "Longest eye closure episode clipped strictly to [cutoff_ms, now_ms] using personalized EAR thresholds.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to 0.21) or valid_observation_ms <= 0.",
    },
    "avg_mar": {
        "category": "mouth",
        "unit": "ratio (unitless)",
        "description": "Mean Mouth Aspect Ratio across valid face frames with mar >= 0 in (cutoff_ms, now_ms].",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms <= 0 or no valid MAR frames exist.",
    },
    "mar_std": {
        "category": "mouth",
        "unit": "ratio (unitless)",
        "description": "Within-window population standard deviation (ddof=0) of valid mar >= 0 in (cutoff_ms, now_ms]. Invariant to resting neutral mouth offset.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid MAR frames exist.",
    },
    "relative_mar_to_baseline": {
        "category": "mouth",
        "unit": "ratio delta (unitless)",
        "description": "Signed difference avg_mar - baseline.mar relative to an ACCEPTED personal neutral baseline.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists or valid_observation_ms <= 0.",
    },
    "possible_yawn_rate_per_min": {
        "category": "mouth",
        "unit": "events / minute",
        "description": "Possible sustained yawn triggers per minute using personalized threshold baseline.mar + yawn_mar_delta_threshold.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to MAR 0.35) or valid_observation_ms < min_valid_observation_ms.",
    },
    "pitch_std": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Within-window population standard deviation (ddof=0) of valid head pitch angles (pitch/yaw/roll all finite) in (cutoff_ms, now_ms]. Invariant to neutral camera pitch offset.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "NaN when valid_observation_ms < min_valid_observation_ms or fewer than 2 valid pose frames exist.",
    },
    "relative_pitch_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Mean (pitch - baseline.pitch) across valid pose frames in (cutoff_ms, now_ms].",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists, valid_observation_ms <= 0, or pose is unavailable.",
    },
    "relative_yaw_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Signed mean (yaw - baseline.yaw) across valid pose frames in (cutoff_ms, now_ms]; symmetric left/right turns cancel toward 0.0 (consistent across offline extraction and live inference).",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists, valid_observation_ms <= 0, or pose is unavailable.",
    },
    "relative_roll_deg": {
        "category": "head_pose",
        "unit": "degrees (deg)",
        "description": "Signed mean (roll - baseline.roll) across valid pose frames in (cutoff_ms, now_ms]; symmetric left/right tilts cancel toward 0.0 (consistent across offline extraction and live inference).",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists, valid_observation_ms <= 0, or pose is unavailable.",
    },
    "head_nod_rate_per_min": {
        "category": "head_pose",
        "unit": "events / minute",
        "description": "Completed downward head-nod cycles per minute relative to ACCEPTED baseline.pitch and baseline.yaw.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to pitch/yaw 0.0 deg) or valid_observation_ms < min_valid_observation_ms.",
    },
    "active_head_down_ms": {
        "category": "head_pose",
        "unit": "milliseconds (ms)",
        "description": "Active ongoing downward head posture clipped strictly to [cutoff_ms, now_ms] relative to ACCEPTED baseline.pitch and baseline.yaw.",
        "calibration_independent": False,
        "personal_baseline_dependent": True,
        "baseline_dependent": True,
        "threshold_source_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
        "threshold_source_when_uncalibrated": THRESHOLD_SOURCE_UNAVAILABLE,
        "missing_value_behavior": "NaN whenever no ACCEPTED personal baseline exists (never falls back to pitch/yaw 0.0 deg) or valid_observation_ms <= 0.",
    },
    "measurement_coverage_ratio": {
        "category": "quality",
        "unit": "ratio in [0.0, 1.0]",
        "description": "Time-based fraction valid_observation_ms / window_duration_ms across verified timestamp intervals (<= max_frame_gap_ms). FPS-independent.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "0.0 when valid_observation_ms <= 0; NaN only if window_duration_ms <= 0.",
    },
    "missing_face_percentage": {
        "category": "quality",
        "unit": "percent (%)",
        "description": "Percentage of accounted tracked time in window where face_detected was False.",
        "calibration_independent": True,
        "personal_baseline_dependent": False,
        "baseline_dependent": False,
        "threshold_source_when_calibrated": "none",
        "threshold_source_when_uncalibrated": "none",
        "missing_value_behavior": "100.0 when no face-detected intervals exist inside contiguous tracked intervals.",
    },
}


def resolve_feature_names(
    schema_version: str = FEATURE_SCHEMA_V1,
    include_baseline_features: bool = True,
) -> tuple[str, ...]:
    """Return canonical ordered feature tuple for ``schema_version`` (\"1.0\", \"2.0\", or \"2.1\")."""
    if schema_version not in FEATURE_SCHEMAS_BY_VERSION:
        raise FeatureSchemaError(
            f"Unsupported feature schema version {schema_version!r}; "
            f"supported versions: {sorted(FEATURE_SCHEMAS_BY_VERSION)}."
        )
    full_names, core_names = FEATURE_SCHEMAS_BY_VERSION[schema_version]
    return full_names if include_baseline_features else core_names


def resolve_excluded_features(schema_version: str = FEATURE_SCHEMA_V1) -> tuple[str, ...]:
    """Return personal-baseline-dependent features excluded when training uncalibrated models."""
    if schema_version not in FEATURE_SCHEMAS_BY_VERSION:
        raise FeatureSchemaError(
            f"Unsupported feature schema version {schema_version!r}; "
            f"supported versions: {sorted(FEATURE_SCHEMAS_BY_VERSION)}."
        )
    if schema_version == FEATURE_SCHEMA_V2_1:
        return BASELINE_DEPENDENT_FEATURES_V2_1
    return UNBASELINE_EXCLUDED_FEATURES


def resolve_metadata_columns(schema_version: str = FEATURE_SCHEMA_V1) -> tuple[str, ...]:
    """Return CSV/DataFrame metadata columns appropriate for ``schema_version``."""
    if schema_version not in FEATURE_SCHEMAS_BY_VERSION:
        raise FeatureSchemaError(
            f"Unsupported feature schema version {schema_version!r}; "
            f"supported versions: {sorted(FEATURE_SCHEMAS_BY_VERSION)}."
        )
    if schema_version == FEATURE_SCHEMA_V2_1:
        return METADATA_COLUMNS_V2_1
    return METADATA_COLUMNS


def get_feature_schema_spec(schema_version: str = FEATURE_SCHEMA_V2) -> dict[str, Any]:
    """Return machine-readable specification metadata for a versioned ML feature schema."""
    if schema_version not in FEATURE_SCHEMAS_BY_VERSION:
        raise FeatureSchemaError(f"Unsupported feature schema version {schema_version!r}.")
    full_names, core_names = FEATURE_SCHEMAS_BY_VERSION[schema_version]
    if schema_version == FEATURE_SCHEMA_V1:
        return {
            "schema_version": FEATURE_SCHEMA_V1,
            "full_feature_names": list(full_names),
            "core_feature_names": list(core_names),
            "baseline_dependent_features": list(UNBASELINE_EXCLUDED_FEATURES),
            "feature_count_full": len(full_names),
            "feature_count_core": len(core_names),
            "backward_compatibility": "Canonical Phase 4 baseline schema preserved verbatim.",
        }
    if schema_version == FEATURE_SCHEMA_V2_1:
        return {
            "schema_version": FEATURE_SCHEMA_V2_1,
            "full_feature_names": list(full_names),
            "core_feature_names": list(core_names),
            "calibration_independent_features": list(core_names),
            "personal_baseline_dependent_features": list(BASELINE_DEPENDENT_FEATURES_V2_1),
            "baseline_dependent_features": list(BASELINE_DEPENDENT_FEATURES_V2_1),
            "feature_count_full": len(full_names),
            "feature_count_core": len(core_names),
            "feature_count_baseline_dependent": len(BASELINE_DEPENDENT_FEATURES_V2_1),
            "metadata_columns": list(METADATA_COLUMNS_V2_1),
            "feature_provenance": {
                "calibration_independent": list(core_names),
                "personal_baseline_dependent": list(BASELINE_DEPENDENT_FEATURES_V2_1),
            },
            "threshold_source": {
                "when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
                "when_proxy_accepted": THRESHOLD_SOURCE_PROXY,
                "when_uncalibrated_ml": THRESHOLD_SOURCE_UNAVAILABLE,
                "fixed_fallback_policy": (
                    "Fixed EAR 0.21, MAR 0.35, and neutral pitch/yaw 0.0 deg fallbacks are NEVER "
                    "written as personal baseline features in uncalibrated V2.1 extraction; baseline-dependent "
                    "features remain NaN while Phase 3 RuleClassifier continues operating independently."
                ),
            },
            "calibration_status": {
                "accepted_personal": CALIBRATION_STATUS_ACCEPTED,
                "accepted_proxy": CALIBRATION_STATUS_PROXY_ACCEPTED,
                "rejected_proxy": CALIBRATION_STATUS_PROXY_REJECTED,
                "insufficient_proxy": CALIBRATION_STATUS_PROXY_INSUFFICIENT,
                "uncalibrated": CALIBRATION_STATUS_UNAVAILABLE,
            },
            "added_in_v2_1": {
                "ear_std": "Population std of valid positive EAR in window.",
                "ear_iqr": "Interquartile range (p75 - p25) of valid positive EAR in window.",
                "ear_p10": "10th percentile lower-tail EAR without fixed 0.21 cutoff.",
                "ear_p90": "90th percentile upper-tail open-eye EAR context in window.",
                "ear_p10_to_p90_ratio": "Scale-normalized ratio ear_p10 / ear_p90 guarded by ear_p90 >= 0.01.",
                "mar_std": "Population std of valid MAR >= 0 invariant to resting lip separation.",
                "pitch_std": "Population std of valid solvePnP pitch angles invariant to camera tilt offset.",
            },
            "reclassified_in_v2_1": {
                "fixed_threshold_temporal_features": (
                    "Moved perclos, blink_rate_per_min, avg_blink_duration_ms, prolonged_closure_count, "
                    "max_eye_closure_duration_ms, possible_yawn_rate_per_min, head_nod_rate_per_min, and "
                    "active_head_down_ms into personal_baseline_dependent so uncalibrated V2.1 keeps them NaN "
                    "instead of baking fixed 0.21/0.35/0.0 fallbacks into ML training datasets."
                ),
            },
            "rejected_candidates": {
                "pitch_range": (
                    "Omitted raw max(pitch) - min(pitch): grows monotonically with frame count N (FPS sampling bias), "
                    "lacks outlier resistance to single-frame solvePnP or Euler angle glitches, and pitch variability "
                    "is represented more stably by pitch_std."
                ),
            },
            "scientific_caveats": [
                "Distributional EAR/MAR/pitch features are not standalone drowsiness indicators and do not replace calibrated PERCLOS or blink detection.",
                "Window feature calculations use strictly past/in-window frames [now - window_ms, now] without future-frame leakage.",
                "Offline dataset windows inherit video-level weak labels when timestamps are absent, whereas live inference reflects real-time rolling windows.",
                "No clinical, diagnostic, or safety-critical validity is claimed.",
            ],
            "recommended_extraction_sampling": {
                "recommended_target_fps": RECOMMENDED_EXTRACTION_TARGET_FPS,
                "default_target_fps_changed": False,
                "sampling_notes": "Temporal durations remain measured in milliseconds; duplicate timestamps are deduplicated; gap-burst bug prevented in downsampling.",
            },
            "features": {name: FEATURE_SPECS_V2_1[name] for name in full_names},
        }
    return {
        "schema_version": FEATURE_SCHEMA_V2,
        "full_feature_names": list(full_names),
        "core_feature_names": list(core_names),
        "baseline_dependent_features": list(UNBASELINE_EXCLUDED_FEATURES),
        "feature_count_full": len(full_names),
        "feature_count_core": len(core_names),
        "removed_from_v1": {
            "valid_measurement_count": "Removed due to 38.10x participant/class variance and direct video FPS leakage (618.8 vs 905.2 frames/30s); replaced by FPS-independent measurement_coverage_ratio.",
            "valid_observation_ms": "Removed from ML inputs to avoid exact r=1.0 collinearity with measurement_coverage_ratio over fixed 30s windows (retained in WindowSummary/sufficiency gating).",
            "blink_count": "Removed as redundant with blink_rate_per_min (Pearson r=0.99997); rate normalizes partial-coverage windows.",
            "possible_yawn_count": "Removed as redundant with possible_yawn_rate_per_min (Pearson r=0.9995); rate normalizes partial-coverage windows.",
            "head_nod_count": "Consolidated into duration-normalized head_nod_rate_per_min (Pearson r=0.99993) for consistency across episodic rates.",
        },
        "added_or_modified_in_v2": {
            "measurement_coverage_ratio": "Time-based ratio valid_observation_ms / window_duration_ms in [0.0, 1.0]; immune to variable/irregular FPS and dropped duplicates.",
            "head_nod_rate_per_min": "Completed head nods normalized per valid observation minute when >= min_valid_observation_ms (else NaN).",
            "empty_window_semantics": "When valid_observation_ms <= 0, behavioral features stay NaN rather than 0.0 while measurement_coverage_ratio == 0.0.",
        },
        "recommended_extraction_sampling": {
            "recommended_target_fps": RECOMMENDED_EXTRACTION_TARGET_FPS,
            "default_target_fps_changed": False,
            "sampling_notes": "Temporal durations remain measured in milliseconds; duplicate timestamps are deduplicated; gap-burst bug prevented in downsampling.",
        },
        "features": {name: FEATURE_SPECS_V2[name] for name in full_names},
    }


# Metadata columns stored alongside ML features (never passed as model inputs!)
METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "participant_id",
    "session_id",
    "dataset_name",
    "fold_id",
    "source_label",
    "target_label",
    "target_id",
    "label_granularity",
    "window_start_ms",
    "window_end_ms",
    "baseline_calibrated",
    "rule_classifier_state",
    "rule_classifier_confidence",
)

METADATA_COLUMNS_V2_1: tuple[str, ...] = (
    "sample_id",
    "participant_id",
    "session_id",
    "dataset_name",
    "fold_id",
    "source_label",
    "target_label",
    "target_id",
    "label_granularity",
    "window_start_ms",
    "window_end_ms",
    "baseline_calibrated",
    "calibration_status",
    "threshold_source",
    "rule_classifier_state",
    "rule_classifier_confidence",
)

ALL_METADATA_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(METADATA_COLUMNS + METADATA_COLUMNS_V2_1)
)


@dataclass(frozen=True)
class FeatureVectorResult:
    """Single ML-ready feature vector paired with missing-feature and provenance diagnostics."""

    schema_version: str
    feature_names: tuple[str, ...]
    values: dict[str, float]
    missing_features: tuple[str, ...]
    baseline_calibrated: bool
    calibration_status: str = CALIBRATION_STATUS_UNAVAILABLE
    threshold_source: str = THRESHOLD_SOURCE_FIXED_FALLBACK
    calibration_independent_features: tuple[str, ...] = ()
    personal_baseline_dependent_features: tuple[str, ...] = ()

    def to_ordered_array(self, expected_names: tuple[str, ...] | None = None) -> np.ndarray:
        """Return a 1D float64 NumPy array ordered strictly as ``expected_names``."""
        target = self.feature_names if expected_names is None else expected_names
        validate_feature_schema(list(self.values.keys()), expected_names=target)
        return np.array([self.values[name] for name in target], dtype=np.float64)


def _to_float_or_nan(value: float | int | None) -> float:
    """Convert numeric values to float, preserving None/non-finite explicitly as NaN."""
    if value is None:
        return float("nan")
    numeric = float(value)
    return numeric if math.isfinite(numeric) else float("nan")


def validate_feature_schema(
    provided_names: list[str] | tuple[str, ...],
    expected_names: tuple[str, ...] = FEATURE_NAMES,
    require_exact_order: bool = False,
) -> None:
    """Validate that input features match the expected ML schema."""
    provided_tuple = tuple(provided_names)
    if require_exact_order:
        if provided_tuple != expected_names:
            raise FeatureSchemaError(
                f"Feature order/names mismatch.\nExpected: {expected_names}\nGot     : {provided_tuple}"
            )
        return

    missing = sorted(set(expected_names) - set(provided_tuple))
    extra = sorted(set(provided_tuple) - set(expected_names))
    if missing or extra:
        raise FeatureSchemaError(
            f"Feature schema mismatch (missing={missing}, unexpected={extra})."
        )


def _resolve_vector_provenance(
    schema_version: str,
    baseline: CalibrationBaseline | None,
    explicit_calibration_status: str | None = None,
) -> tuple[bool, str, str]:
    """Return ``(baseline_calibrated, calibration_status, threshold_source)``."""
    has_valid_baseline = (
        baseline is not None and baseline.quality_status == CalibrationState.ACCEPTED.value
    )
    if has_valid_baseline:
        assert baseline is not None
        if baseline.calibration_source == "opening_segment_proxy":
            return True, CALIBRATION_STATUS_PROXY_ACCEPTED, THRESHOLD_SOURCE_PROXY
        return True, CALIBRATION_STATUS_ACCEPTED, THRESHOLD_SOURCE_ACCEPTED

    cal_status = explicit_calibration_status or CALIBRATION_STATUS_UNAVAILABLE
    thresh_src = (
        THRESHOLD_SOURCE_UNAVAILABLE
        if schema_version == FEATURE_SCHEMA_V2_1
        else THRESHOLD_SOURCE_FIXED_FALLBACK
    )
    return False, cal_status, thresh_src


def _compute_v21_distributional_metrics(
    ear_vals: list[float],
    mar_vals: list[float],
    pitch_vals: list[float],
    sufficient_observation: bool,
) -> dict[str, float | None]:
    """Compute calibration-independent within-window V2.1 distributional metrics."""
    out: dict[str, float | None] = {
        "ear_std": None,
        "ear_iqr": None,
        "ear_p10": None,
        "ear_p90": None,
        "ear_p10_to_p90_ratio": None,
        "mar_std": None,
        "pitch_std": None,
    }
    if not sufficient_observation:
        return out

    if len(ear_vals) >= 2:
        ear_arr = np.asarray(ear_vals, dtype=np.float64)
        p10, p25, p75, p90 = np.percentile(ear_arr, [10.0, 25.0, 75.0, 90.0])
        ear_p10 = float(p10)
        ear_p90 = float(p90)
        out["ear_std"] = float(np.std(ear_arr, ddof=0))
        out["ear_iqr"] = float(p75 - p25)
        out["ear_p10"] = ear_p10
        out["ear_p90"] = ear_p90
        if math.isfinite(ear_p90) and ear_p90 >= MIN_EAR_RATIO_DENOMINATOR:
            ratio = ear_p10 / ear_p90
            if math.isfinite(ratio):
                out["ear_p10_to_p90_ratio"] = min(1.0, max(0.0, float(ratio)))

    if len(mar_vals) >= 2:
        mar_arr = np.asarray(mar_vals, dtype=np.float64)
        out["mar_std"] = float(np.std(mar_arr, ddof=0))

    if len(pitch_vals) >= 2:
        pitch_arr = np.asarray(pitch_vals, dtype=np.float64)
        out["pitch_std"] = float(np.std(pitch_arr, ddof=0))

    return out


def build_feature_vector(
    summary: WindowSummary,
    frame_history: list[FrameFeatures] | tuple[FrameFeatures, ...] | deque[FrameFeatures],
    pipeline: TemporalAnalysisPipeline | None = None,
    baseline: CalibrationBaseline | None = None,
    schema_version: str = FEATURE_SCHEMA_V1,
    calibration_status: str | None = None,
) -> FeatureVectorResult:
    """Build a consistent ML feature dictionary from Phase 2/3 window outputs.

    Supports ``schema_version="1.0"`` (22 features), ``"2.0"`` (19 features),
    and ``"2.1"`` (26 features separating 13 calibration-independent features from
    13 personal-baseline-dependent features). Missing or uncalibrated values remain
    ``NaN`` rather than being silently replaced with zeros or fixed fallbacks.
    """
    target_feature_names = resolve_feature_names(schema_version, include_baseline_features=True)
    has_valid_baseline, resolved_cal_status, resolved_thresh_src = _resolve_vector_provenance(
        schema_version=schema_version,
        baseline=baseline,
        explicit_calibration_status=calibration_status,
    )
    if (
        schema_version == FEATURE_SCHEMA_V2_1
        and has_valid_baseline
        and pipeline is not None
        and pipeline.baseline is None
    ):
        raise ValueError(
            "Schema v2.1 cannot pair a calibrated baseline with an uncalibrated TemporalAnalysisPipeline "
            "whose thresholds used fixed defaults (0.21 EAR / 0.35 MAR / 0.0 deg pitch)."
        )

    now_ms = summary.timestamp_ms
    cutoff_ms = now_ms - summary.window_duration_ms

    left_ear_sum = 0.0
    left_ear_count = 0
    right_ear_sum = 0.0
    right_ear_count = 0
    pitch_sum = 0.0
    pitch_count = 0
    yaw_sum = 0.0
    yaw_count = 0
    roll_sum = 0.0
    roll_count = 0
    valid_face_count = 0
    ear_vals_v21: list[float] = []
    left_ear_vals_v21: list[float] = []
    right_ear_vals_v21: list[float] = []
    mar_vals_v21: list[float] = []
    pitch_vals_v21: list[float] = []
    seen_timestamps: set[int] = set()

    for f in frame_history:
        if f.timestamp_ms <= cutoff_ms or f.timestamp_ms > now_ms:
            continue
        if f.timestamp_ms in seen_timestamps:
            # Prevent duplicate-timestamp frames from double-counting measurements
            continue
        seen_timestamps.add(f.timestamp_ms)
        if not f.face_detected:
            continue
        valid_face_count += 1
        if f.left_ear is not None and math.isfinite(f.left_ear):
            val_le = float(f.left_ear)
            left_ear_sum += val_le
            left_ear_count += 1
            if val_le > 0.0:
                left_ear_vals_v21.append(val_le)
        if f.right_ear is not None and math.isfinite(f.right_ear):
            val_re = float(f.right_ear)
            right_ear_sum += val_re
            right_ear_count += 1
            if val_re > 0.0:
                right_ear_vals_v21.append(val_re)
        if f.average_ear is not None and math.isfinite(f.average_ear) and float(f.average_ear) > 0.0:
            ear_vals_v21.append(float(f.average_ear))
        if f.mar is not None and math.isfinite(f.mar) and float(f.mar) >= 0.0:
            mar_vals_v21.append(float(f.mar))
        if (
            f.pitch is not None
            and f.yaw is not None
            and f.roll is not None
            and math.isfinite(f.pitch)
            and math.isfinite(f.yaw)
            and math.isfinite(f.roll)
        ):
            pitch_vals_v21.append(float(f.pitch))
        if has_valid_baseline:
            assert baseline is not None
            if f.pitch is not None and math.isfinite(f.pitch):
                pitch_sum += float(f.pitch) - baseline.pitch
                pitch_count += 1
            if f.yaw is not None and math.isfinite(f.yaw):
                yaw_sum += float(f.yaw) - baseline.yaw
                yaw_count += 1
            if f.roll is not None and math.isfinite(f.roll):
                roll_sum += float(f.roll) - baseline.roll
                roll_count += 1

    mean_left_ear = (left_ear_sum / left_ear_count) if left_ear_count else None
    mean_right_ear = (right_ear_sum / right_ear_count) if right_ear_count else None
    mean_left_ear_v21 = (
        sum(left_ear_vals_v21) / len(left_ear_vals_v21) if left_ear_vals_v21 else None
    )
    mean_right_ear_v21 = (
        sum(right_ear_vals_v21) / len(right_ear_vals_v21) if right_ear_vals_v21 else None
    )
    rel_pitch = (pitch_sum / pitch_count) if (has_valid_baseline and pitch_count) else None
    rel_yaw = (yaw_sum / yaw_count) if (has_valid_baseline and yaw_count) else None
    rel_roll = (roll_sum / roll_count) if (has_valid_baseline and roll_count) else None

    if has_valid_baseline and summary.average_ear is not None and baseline is not None and baseline.ear > 0.0:
        rel_ear: float | None = summary.average_ear / baseline.ear
    else:
        rel_ear = None

    if has_valid_baseline and summary.average_mar is not None and baseline is not None:
        rel_mar: float | None = summary.average_mar - baseline.mar
    else:
        rel_mar = None

    # Maximum eye closure duration attributable to (cutoff_ms, now_ms] (active or completed)
    max_closure_ms = float(
        clip_interval_to_window(
            max(0, now_ms - summary.active_closure_duration_ms),
            now_ms,
            cutoff_ms,
            now_ms,
        )
    )
    if pipeline is not None:
        blinks = pipeline.blink_detector.get_blinks_in_window(summary.window_duration_ms, now_ms)
        prolonged = pipeline.blink_detector.get_prolonged_closures_in_window(
            summary.window_duration_ms, now_ms
        )
        for ev in (*blinks, *prolonged):
            clipped_ms = clip_interval_to_window(
                ev.start_timestamp_ms, ev.end_timestamp_ms, cutoff_ms, now_ms
            )
            max_closure_ms = max(max_closure_ms, float(clipped_ms))
    if summary.valid_observation_ms <= 0:
        max_closure_val: float | None = None
    else:
        max_closure_val = max_closure_ms

    min_obs_ms = pipeline.config.min_valid_observation_ms if pipeline is not None else 10_000
    obs_minutes = (summary.valid_observation_ms / 60_000.0) if summary.valid_observation_ms > 0 else 0.0

    # Yawn & nod rates normalized by valid observation minutes (NaN when insufficient)
    if summary.perclos is not None and summary.valid_observation_ms > 0:
        yawn_rate_v1: float | None = summary.possible_yawn_count / obs_minutes
    else:
        yawn_rate_v1 = None

    has_sufficient_rate_obs = (
        summary.valid_observation_ms >= min_obs_ms and summary.valid_observation_ms > 0
    )
    yawn_rate_v2: float | None = (
        (summary.possible_yawn_count / obs_minutes) if has_sufficient_rate_obs else None
    )
    nod_rate_v2: float | None = (
        (summary.head_nod_count / obs_minutes) if has_sufficient_rate_obs else None
    )

    # FPS-independent time-based coverage ratio = observed valid duration / window duration
    if summary.window_duration_ms <= 0:
        coverage_ratio: float | None = None
    elif summary.valid_observation_ms <= 0:
        coverage_ratio = 0.0
    else:
        coverage_ratio = min(
            1.0,
            max(0.0, float(summary.valid_observation_ms) / float(summary.window_duration_ms)),
        )

    if schema_version == FEATURE_SCHEMA_V2_1:
        has_valid_obs = summary.valid_observation_ms > 0
        dist_metrics = _compute_v21_distributional_metrics(
            ear_vals=ear_vals_v21,
            mar_vals=mar_vals_v21,
            pitch_vals=pitch_vals_v21,
            sufficient_observation=has_sufficient_rate_obs,
        )
        # In V2.1, personal-baseline-dependent temporal features NEVER use fixed fallbacks (0.21/0.35/0.0)
        allow_baseline_metrics = has_valid_baseline and has_valid_obs
        raw_values: dict[str, float | int | None] = {
            # Calibration-independent eye features
            "avg_ear": summary.average_ear if has_valid_obs else None,
            "left_ear": mean_left_ear_v21 if has_valid_obs else None,
            "right_ear": mean_right_ear_v21 if has_valid_obs else None,
            "ear_std": dist_metrics["ear_std"],
            "ear_iqr": dist_metrics["ear_iqr"],
            "ear_p10": dist_metrics["ear_p10"],
            "ear_p90": dist_metrics["ear_p90"],
            "ear_p10_to_p90_ratio": dist_metrics["ear_p10_to_p90_ratio"],
            # Personal-baseline-dependent eye features
            "relative_ear_to_baseline": rel_ear if allow_baseline_metrics else None,
            "perclos": summary.perclos if allow_baseline_metrics else None,
            "blink_rate_per_min": summary.blink_rate_per_min if allow_baseline_metrics else None,
            "avg_blink_duration_ms": summary.average_blink_duration_ms if allow_baseline_metrics else None,
            "prolonged_closure_count": summary.prolonged_closure_count if allow_baseline_metrics else None,
            "max_eye_closure_duration_ms": max_closure_val if allow_baseline_metrics else None,
            # Mouth features
            "avg_mar": summary.average_mar if has_valid_obs else None,
            "mar_std": dist_metrics["mar_std"],
            "relative_mar_to_baseline": rel_mar if allow_baseline_metrics else None,
            "possible_yawn_rate_per_min": yawn_rate_v2 if allow_baseline_metrics else None,
            # Head pose features
            "pitch_std": dist_metrics["pitch_std"],
            "relative_pitch_deg": rel_pitch if allow_baseline_metrics else None,
            "relative_yaw_deg": rel_yaw if allow_baseline_metrics else None,
            "relative_roll_deg": rel_roll if allow_baseline_metrics else None,
            "head_nod_rate_per_min": nod_rate_v2 if allow_baseline_metrics else None,
            "active_head_down_ms": summary.active_head_down_ms if allow_baseline_metrics else None,
            # Observation quality
            "measurement_coverage_ratio": coverage_ratio,
            "missing_face_percentage": summary.missing_face_percentage,
        }
    elif schema_version == FEATURE_SCHEMA_V2:
        has_valid_obs = summary.valid_observation_ms > 0
        raw_values = {
            "avg_ear": summary.average_ear if has_valid_obs else None,
            "left_ear": mean_left_ear if has_valid_obs else None,
            "right_ear": mean_right_ear if has_valid_obs else None,
            "relative_ear_to_baseline": rel_ear if has_valid_obs else None,
            "perclos": summary.perclos if has_valid_obs else None,
            "blink_rate_per_min": summary.blink_rate_per_min if has_valid_obs else None,
            "avg_blink_duration_ms": summary.average_blink_duration_ms if has_valid_obs else None,
            "prolonged_closure_count": summary.prolonged_closure_count if has_valid_obs else None,
            "max_eye_closure_duration_ms": max_closure_val,
            "avg_mar": summary.average_mar if has_valid_obs else None,
            "relative_mar_to_baseline": rel_mar if has_valid_obs else None,
            "possible_yawn_rate_per_min": yawn_rate_v2,
            "relative_pitch_deg": rel_pitch if has_valid_obs else None,
            "relative_yaw_deg": rel_yaw if has_valid_obs else None,
            "relative_roll_deg": rel_roll if has_valid_obs else None,
            "head_nod_rate_per_min": nod_rate_v2,
            "active_head_down_ms": summary.active_head_down_ms if has_valid_obs else None,
            "measurement_coverage_ratio": coverage_ratio,
            "missing_face_percentage": summary.missing_face_percentage,
        }
    else:
        raw_values = {
            "avg_ear": summary.average_ear,
            "left_ear": mean_left_ear,
            "right_ear": mean_right_ear,
            "relative_ear_to_baseline": rel_ear,
            "perclos": summary.perclos,
            "blink_count": summary.blink_count,
            "blink_rate_per_min": summary.blink_rate_per_min,
            "avg_blink_duration_ms": summary.average_blink_duration_ms,
            "prolonged_closure_count": summary.prolonged_closure_count,
            "max_eye_closure_duration_ms": max_closure_val,
            "avg_mar": summary.average_mar,
            "relative_mar_to_baseline": rel_mar,
            "possible_yawn_count": summary.possible_yawn_count,
            "possible_yawn_rate_per_min": yawn_rate_v1,
            "relative_pitch_deg": rel_pitch,
            "relative_yaw_deg": rel_yaw,
            "relative_roll_deg": rel_roll,
            "head_nod_count": summary.head_nod_count,
            "active_head_down_ms": summary.active_head_down_ms,
            "valid_observation_ms": summary.valid_observation_ms,
            "missing_face_percentage": summary.missing_face_percentage,
            "valid_measurement_count": valid_face_count,
        }

    cleaned = {name: _to_float_or_nan(raw_values[name]) for name in target_feature_names}
    missing = tuple(name for name in target_feature_names if math.isnan(cleaned[name]))

    return FeatureVectorResult(
        schema_version=schema_version,
        feature_names=target_feature_names,
        values=cleaned,
        missing_features=missing,
        baseline_calibrated=has_valid_baseline,
        calibration_status=resolved_cal_status,
        threshold_source=resolved_thresh_src,
        calibration_independent_features=resolve_feature_names(
            schema_version, include_baseline_features=False
        ),
        personal_baseline_dependent_features=resolve_excluded_features(schema_version),
    )


def get_feature_extraction_metadata(
    ml_config: MLConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    target_fps: float | None = None,
) -> dict[str, Any]:
    """Return serializable metadata describing feature names, ordering, window, and sampling settings."""
    m_cfg = ml_config or MLConfig()
    t_cfg = temporal_config or TemporalConfig()
    schema_version = m_cfg.feature_schema_version
    active_names = resolve_feature_names(schema_version, include_baseline_features=True)
    cal_indep_names = resolve_feature_names(schema_version, include_baseline_features=False)
    baseline_dep_names = resolve_excluded_features(schema_version)

    meta: dict[str, Any] = {
        "feature_schema_version": schema_version,
        "feature_names": list(active_names),
        "feature_count": len(active_names),
        "metadata_columns": list(resolve_metadata_columns(schema_version)),
        "window_duration_ms": m_cfg.window_duration_ms,
        "window_step_ms": m_cfg.window_step_ms,
        "min_valid_observation_ms": m_cfg.min_valid_observation_ms,
        "temporal_ear_close_ratio": t_cfg.ear_close_ratio,
        "temporal_default_ear_threshold": t_cfg.default_ear_close_threshold,
        "ml_fixed_fallback_disabled": (schema_version == FEATURE_SCHEMA_V2_1),
        "target_fps": target_fps,
        "sampling_policy": {
            "target_fps": target_fps,
            "mode": "downsampled_target_fps" if target_fps is not None else "native_source_fps",
            "duration_unit": "milliseconds",
            "duplicate_timestamp_deduplication": True,
            "recommended_target_fps": RECOMMENDED_EXTRACTION_TARGET_FPS,
        },
        "label_granularity_note": (
            "Propagated video-level weak labels when start/end timestamps are unset; "
            "each window does NOT have independent frame-by-frame clinical verification."
        ),
        "unavailable_without_baseline": list(baseline_dep_names),
        "calibration_independent": list(cal_indep_names),
        "personal_baseline_dependent": list(baseline_dep_names),
        "threshold_source": {
            "ml_features_when_uncalibrated": (
                THRESHOLD_SOURCE_UNAVAILABLE
                if schema_version == FEATURE_SCHEMA_V2_1
                else THRESHOLD_SOURCE_FIXED_FALLBACK
            ),
            "ml_features_when_calibrated": THRESHOLD_SOURCE_ACCEPTED,
            "phase3_rule_classifier": (
                "Uses personalized thresholds when calibrated or legacy Phase 3 fallbacks when uncalibrated."
            ),
        },
        "calibration_status": {
            "accepted_personal_baseline": CALIBRATION_STATUS_ACCEPTED,
            "accepted_opening_segment_proxy": CALIBRATION_STATUS_PROXY_ACCEPTED,
            "proxy_calibration_rejected": CALIBRATION_STATUS_PROXY_REJECTED,
            "proxy_calibration_insufficient_data": CALIBRATION_STATUS_PROXY_INSUFFICIENT,
            "uncalibrated_no_baseline": CALIBRATION_STATUS_UNAVAILABLE,
        },
    }
    if schema_version != FEATURE_SCHEMA_V1:
        meta["schema_spec"] = get_feature_schema_spec(schema_version)
    return meta


def extract_windows_from_frame_stream(
    sample: ManifestSample,
    frame_features_stream: Iterable[FrameFeatures],
    task_name: str = "alertness_3class",
    baseline: CalibrationBaseline | None = None,
    ml_config: MLConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    proxy_calibration_duration_ms: int | None = None,
    proxy_calibration_min_samples: int = DEFAULT_CALIBRATION_MIN_SAMPLES,
    proxy_calibration_min_duration_sec: float | None = None,
    calibration_quality_config: CalibrationQualityConfig | None = None,
    calibration_result_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract rolling ML feature rows from an ordered sequence/stream of FrameFeatures.

    Works identically for recorded video extraction and synthetic test streams without
    opening a webcam or buffering an entire video's frames in memory. When
    ``baseline`` is None and ``proxy_calibration_duration_ms`` is set, applies the exact
    live ``NeutralCalibrator`` strictly on frames in ``[first_ts, first_ts + proxy_ms]``
    and keeps all proxy frames strictly excluded from post-calibration evaluation windows.
    """
    if proxy_calibration_duration_ms is not None and proxy_calibration_duration_ms <= 0:
        raise ValueError(
            f"proxy_calibration_duration_ms must be > 0 when set, got {proxy_calibration_duration_ms}."
        )

    m_cfg = ml_config or MLConfig()
    t_cfg = temporal_config or TemporalConfig(
        window_duration_ms=m_cfg.window_duration_ms,
        max_history_ms=max(60_000, m_cfg.window_duration_ms),
        min_valid_observation_ms=m_cfg.min_valid_observation_ms,
    )
    mapped_label = map_to_target_label(sample.dataset_name, sample.label, task_name=task_name)

    use_proxy = baseline is None and proxy_calibration_duration_ms is not None
    calibrator: NeutralCalibrator | None = None
    proxy_cutoff_ms: int | None = None
    proxy_finalized = not use_proxy
    active_baseline = baseline
    resolved_calibration_status: str | None = None

    if use_proxy:
        assert proxy_calibration_duration_ms is not None
        calibrator = NeutralCalibrator(
            target_duration_sec=proxy_calibration_duration_ms / 1000.0,
            min_samples=proxy_calibration_min_samples,
            min_duration_sec=proxy_calibration_min_duration_sec,
            quality_config=calibration_quality_config,
            calibration_source="opening_segment_proxy",
        )

    pipeline = TemporalAnalysisPipeline(baseline=active_baseline, config=t_cfg)
    frame_history: deque[FrameFeatures] = deque()
    rows: list[dict[str, Any]] = []
    next_emit_ms: int | None = None
    last_input_ts_ms: int | None = None

    def _finalize_proxy_if_needed() -> None:
        nonlocal proxy_finalized, active_baseline, pipeline, resolved_calibration_status
        if proxy_finalized or calibrator is None:
            return
        cal_res = calibrator.evaluate()
        if calibration_result_out is not None:
            calibration_result_out.update(cal_res.to_dict())
            calibration_result_out["proxy_cutoff_timestamp_ms"] = proxy_cutoff_ms
        if cal_res.state == CalibrationState.ACCEPTED and cal_res.baseline is not None:
            active_baseline = cal_res.baseline
            resolved_calibration_status = CALIBRATION_STATUS_PROXY_ACCEPTED
        else:
            active_baseline = None
            resolved_calibration_status = (
                CALIBRATION_STATUS_PROXY_INSUFFICIENT
                if cal_res.state == CalibrationState.INSUFFICIENT_DATA
                else CALIBRATION_STATUS_PROXY_REJECTED
            )
        pipeline = TemporalAnalysisPipeline(baseline=active_baseline, config=t_cfg)
        frame_history.clear()
        proxy_finalized = True

    for feats in frame_features_stream:
        if sample.start_timestamp_ms is not None and feats.timestamp_ms < sample.start_timestamp_ms:
            continue
        if sample.end_timestamp_ms is not None and feats.timestamp_ms > sample.end_timestamp_ms:
            break

        if last_input_ts_ms is not None:
            if feats.timestamp_ms == last_input_ts_ms:
                # Ignore duplicate timestamp frames to avoid double-counting or crashing tracker
                continue
            if feats.timestamp_ms < last_input_ts_ms:
                raise ValueError(
                    f"Frame timestamps must be non-decreasing (got {feats.timestamp_ms}, prev={last_input_ts_ms})."
                )
        last_input_ts_ms = feats.timestamp_ms

        if not proxy_finalized and calibrator is not None:
            assert proxy_calibration_duration_ms is not None
            if proxy_cutoff_ms is None:
                proxy_cutoff_ms = feats.timestamp_ms + int(proxy_calibration_duration_ms)
                calibrator.start(start_timestamp_ms=feats.timestamp_ms)
            if feats.timestamp_ms <= proxy_cutoff_ms:
                calibrator.add_sample(feats)
                continue
            _finalize_proxy_if_needed()

        frame_history.append(feats)
        # Keep frame_history bounded in O(1) amortized time
        prune_cutoff = feats.timestamp_ms - m_cfg.window_duration_ms
        while len(frame_history) > 1 and frame_history[0].timestamp_ms < prune_cutoff:
            frame_history.popleft()

        res = pipeline.process(feats)
        summary = res.window_summary

        if next_emit_ms is None:
            next_emit_ms = feats.timestamp_ms + m_cfg.window_duration_ms

        if (
            feats.timestamp_ms >= next_emit_ms
            and summary.valid_observation_ms >= m_cfg.min_valid_observation_ms
        ):
            vec = build_feature_vector(
                summary=summary,
                frame_history=frame_history,
                pipeline=pipeline,
                baseline=active_baseline,
                schema_version=m_cfg.feature_schema_version,
                calibration_status=resolved_calibration_status,
            )
            label_granularity = (
                "clip_interval"
                if (sample.start_timestamp_ms is not None or sample.end_timestamp_ms is not None)
                else "video_level_weak_label"
            )
            row: dict[str, Any] = {
                "sample_id": sample.sample_id,
                "participant_id": sample.participant_id,
                "session_id": sample.session_id,
                "dataset_name": sample.dataset_name,
                "fold_id": sample.fold_id,
                "source_label": mapped_label.canonical_source_label,
                "target_label": mapped_label.target_label,
                "target_id": mapped_label.target_id,
                "label_granularity": label_granularity,
                "window_start_ms": max(0, feats.timestamp_ms - m_cfg.window_duration_ms),
                "window_end_ms": feats.timestamp_ms,
                "baseline_calibrated": vec.baseline_calibrated,
            }
            if m_cfg.feature_schema_version == FEATURE_SCHEMA_V2_1:
                row["calibration_status"] = vec.calibration_status
                row["threshold_source"] = vec.threshold_source
            row["rule_classifier_state"] = res.classification.state.value
            row["rule_classifier_confidence"] = res.classification.confidence
            row.update(vec.values)
            rows.append(row)
            next_emit_ms = feats.timestamp_ms + m_cfg.window_step_ms

    if not proxy_finalized:
        _finalize_proxy_if_needed()

    return rows


_CHECKPOINT_SCHEMA_VERSION = "1.0"
_STRING_CSV_DTYPES: dict[str, Any] = {
    "sample_id": str,
    "participant_id": str,
    "session_id": str,
}


@dataclass(frozen=True)
class ExtractionProgress:
    """Structured progress snapshot emitted during dataset feature extraction."""

    event_type: str  # "frame" | "clip_done" | "resume"
    sample_id: str
    participant_id: str
    video_name: str
    clip_index: int
    total_clips: int
    completed_clips: int
    clip_frames_processed: int
    clip_expected_frames: int | None
    clip_progress_pct: float | None
    clip_windows_extracted: int
    total_windows_extracted: int
    elapsed_sec: float
    eta_sec: float | None


def _safe_part_filename(sample_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("_") or "sample"
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}.csv"


def _probe_video_frame_count(video_path: Path) -> int | None:
    """Best-effort OpenCV header lookup for expected frame count (never fails extraction)."""
    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return count if count > 0 else None
    except Exception:
        return None
    finally:
        cap.release()


def _resize_rgb_if_needed(rgb_frame: np.ndarray, max_frame_dim: int | None) -> tuple[np.ndarray, int, int]:
    """Optional opt-in aspect-preserving resize for very high-resolution source videos."""
    height, width = rgb_frame.shape[:2]
    if max_frame_dim is None or max(width, height) <= max_frame_dim:
        return rgb_frame, width, height
    scale = max_frame_dim / float(max(width, height))
    new_w = max(2, int(round(width * scale)))
    new_h = max(2, int(round(height * scale)))
    resized = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w, new_h


def _build_extraction_fingerprint(
    manifest: DatasetManifest,
    task_name: str,
    ml_config: MLConfig,
    target_fps: float | None,
    max_frame_dim: int | None,
    calibrated_participants: list[str],
    proxy_calibration_duration_ms: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": ml_config.feature_schema_version,
        "task_name": task_name,
        "window_duration_ms": ml_config.window_duration_ms,
        "window_step_ms": ml_config.window_step_ms,
        "min_valid_observation_ms": ml_config.min_valid_observation_ms,
        "target_fps": target_fps,
        "max_frame_dim": max_frame_dim,
        "calibrated_participants": sorted(calibrated_participants),
        "samples": [
            {
                "sample_id": s.sample_id,
                "participant_id": s.participant_id,
                "video_path": str(s.video_path),
                "label": s.label,
                "fold_id": s.fold_id,
                "start_ms": s.start_timestamp_ms,
                "end_ms": s.end_timestamp_ms,
            }
            for s in manifest.samples
        ],
    }
    if proxy_calibration_duration_ms is not None:
        payload["proxy_calibration_duration_ms"] = int(proxy_calibration_duration_ms)
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def _validate_checkpoint_part(
    part_path: Path,
    expected_sample: ManifestSample,
    expected_window_count: int,
    expected_columns: list[str],
) -> pd.DataFrame:
    """Verify a saved checkpoint CSV part exists, matches schema, and belongs exclusively to one sample."""
    if not part_path.is_file():
        raise FeatureSchemaError(f"Missing checkpoint part file: {part_path}")
    df_part = pd.read_csv(part_path, dtype=_STRING_CSV_DTYPES)
    if list(df_part.columns) != expected_columns:
        raise FeatureSchemaError(
            f"Corrupted checkpoint part columns in {part_path}: {list(df_part.columns)}"
        )
    if len(df_part) != expected_window_count:
        raise FeatureSchemaError(
            f"Checkpoint part row count mismatch for {expected_sample.sample_id}: "
            f"expected {expected_window_count}, found {len(df_part)}."
        )
    if not df_part.empty:
        bad_ids = set(df_part["sample_id"].astype(str)) - {expected_sample.sample_id}
        if bad_ids:
            raise FeatureSchemaError(
                f"Unexpected sample_id(s) {sorted(bad_ids)} inside checkpoint {part_path}."
            )
    return df_part


def _iter_video_frame_features(
    sample: ManifestSample,
    lm_cfg: FaceLandmarkerConfig,
    target_fps: float | None,
    max_frame_dim: int | None,
    video_factory: Callable[[Path], Any] | None,
    landmarker_factory: Callable[[FaceLandmarkerConfig], Any] | None,
    expected_frames: int | None,
    progress_interval_sec: float,
    on_frame_tick: Callable[[int, int | None], None] | None,
    counter_out: dict[str, int | None],
) -> Iterator[FrameFeatures]:
    """Stream frames from one video through MediaPipe and Phase 2 without retaining raw frames."""
    extractor = FeatureExtractor()
    min_step_ms = (1000.0 / target_fps) if (target_fps is not None and target_fps > 0.0) else 0.0
    next_keep_ts_ms: float | None = None
    last_raw_frame_ts_ms: int | None = None
    last_report_time = time.perf_counter()

    video = video_factory(sample.video_path) if video_factory is not None else VideoInput(source=sample.video_path)
    with video:
        landmarker = (
            landmarker_factory(lm_cfg)
            if landmarker_factory is not None
            else FaceLandmarkerWrapper(lm_cfg)
        )
        with landmarker:
            for frame in video:
                if sample.start_timestamp_ms is not None and frame.timestamp_ms < sample.start_timestamp_ms:
                    continue
                if sample.end_timestamp_ms is not None and frame.timestamp_ms > sample.end_timestamp_ms:
                    break

                if last_raw_frame_ts_ms is not None and frame.timestamp_ms <= last_raw_frame_ts_ms:
                    counter_out["duplicate_frames_skipped"] = int(counter_out.get("duplicate_frames_skipped") or 0) + 1
                    continue
                last_raw_frame_ts_ms = frame.timestamp_ms

                if counter_out.get("first_frame_ts_ms") is None:
                    counter_out["first_frame_ts_ms"] = int(frame.timestamp_ms)
                counter_out["last_frame_ts_ms"] = int(frame.timestamp_ms)
                counter_out["decoded_frames"] = int(counter_out.get("decoded_frames") or 0) + 1

                if min_step_ms > 0.0:
                    ts_f = float(frame.timestamp_ms)
                    if next_keep_ts_ms is None:
                        next_keep_ts_ms = ts_f
                    elif (ts_f + 0.5) < next_keep_ts_ms:
                        continue
                    # Advance cadence past current timestamp without bursting frames after gaps
                    steps = max(1, int(math.floor((ts_f + 0.5 - next_keep_ts_ms) / min_step_ms) + 1))
                    next_keep_ts_ms += float(steps) * min_step_ms

                rgb, width, height = _resize_rgb_if_needed(frame.rgb_frame, max_frame_dim)
                detection = landmarker.detect_video(rgb, frame.timestamp_ms)
                feats = extractor.extract(detection, frame_width=width, frame_height=height)
                counter_out["processed_frames"] = int(counter_out.get("processed_frames") or 0) + 1
                if feats.face_detected:
                    counter_out["face_detected_frames"] = int(counter_out.get("face_detected_frames") or 0) + 1
                    if feats.average_ear is not None and math.isfinite(feats.average_ear) and feats.average_ear > 0.0:
                        counter_out["valid_ear_frames"] = int(counter_out.get("valid_ear_frames") or 0) + 1
                    if feats.mar is not None and math.isfinite(feats.mar) and feats.mar >= 0.0:
                        counter_out["valid_mar_frames"] = int(counter_out.get("valid_mar_frames") or 0) + 1
                    if (
                        feats.pitch is not None
                        and feats.yaw is not None
                        and feats.roll is not None
                        and math.isfinite(feats.pitch)
                        and math.isfinite(feats.yaw)
                        and math.isfinite(feats.roll)
                    ):
                        counter_out["valid_pose_frames"] = int(counter_out.get("valid_pose_frames") or 0) + 1
                yield feats

                if on_frame_tick is not None:
                    now = time.perf_counter()
                    if (now - last_report_time) >= progress_interval_sec:
                        last_report_time = now
                        on_frame_tick(int(counter_out["decoded_frames"] or 0), expected_frames)


def _extract_single_sample_task(args: tuple[Any, ...]) -> dict[str, Any]:
    """Picklable worker task extracting one video directly to an atomic checkpoint CSV part."""
    (
        clip_index,
        sample,
        task_name,
        participant_baseline,
        m_cfg,
        lm_cfg,
        temporal_config,
        target_fps,
        max_frame_dim,
        part_path,
        single_worker_mode,
        progress_interval_sec,
        progress_queue,
        video_factory,
        landmarker_factory,
        proxy_calibration_duration_ms,
        calibration_quality_config,
    ) = args

    if not single_worker_mode:
        # Prevent OpenCV thread oversubscription when multiple worker processes run concurrently
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

    t0 = time.perf_counter()
    expected_frames = _probe_video_frame_count(sample.video_path) if video_factory is None else None
    counter_out: dict[str, int | None] = {
        "decoded_frames": 0,
        "processed_frames": 0,
        "duplicate_frames_skipped": 0,
        "face_detected_frames": 0,
        "valid_ear_frames": 0,
        "valid_mar_frames": 0,
        "valid_pose_frames": 0,
        "first_frame_ts_ms": None,
        "last_frame_ts_ms": None,
    }

    def _emit_tick(decoded: int, expected: int | None) -> None:
        if progress_queue is not None:
            progress_queue.put(
                {
                    "type": "tick",
                    "clip_index": clip_index,
                    "sample_id": sample.sample_id,
                    "participant_id": sample.participant_id,
                    "video_name": sample.video_path.name,
                    "decoded_frames": decoded,
                    "expected_frames": expected,
                }
            )

    frame_gen = _iter_video_frame_features(
        sample=sample,
        lm_cfg=lm_cfg,
        target_fps=target_fps,
        max_frame_dim=max_frame_dim,
        video_factory=video_factory,
        landmarker_factory=landmarker_factory,
        expected_frames=expected_frames,
        progress_interval_sec=progress_interval_sec,
        on_frame_tick=_emit_tick if progress_queue is not None else None,
        counter_out=counter_out,
    )
    proxy_cal_out: dict[str, Any] = {}
    sample_rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frame_gen,
        task_name=task_name,
        baseline=participant_baseline,
        ml_config=m_cfg,
        temporal_config=temporal_config,
        proxy_calibration_duration_ms=proxy_calibration_duration_ms,
        calibration_quality_config=calibration_quality_config,
        calibration_result_out=proxy_cal_out if (participant_baseline is None and proxy_calibration_duration_ms is not None) else None,
    )

    active_feature_names = resolve_feature_names(m_cfg.feature_schema_version, include_baseline_features=True)
    columns = list(resolve_metadata_columns(m_cfg.feature_schema_version)) + list(active_feature_names)
    part_df = pd.DataFrame(sample_rows, columns=columns)
    _write_csv_atomic(part_df, part_path)

    elapsed_clip = time.perf_counter() - t0
    first_ts = counter_out["first_frame_ts_ms"]
    last_ts = counter_out["last_frame_ts_ms"]
    duration_ms = (last_ts - first_ts) if (first_ts is not None and last_ts is not None and last_ts >= first_ts) else 0
    return {
        "clip_index": clip_index,
        "sample_id": sample.sample_id,
        "participant_id": sample.participant_id,
        "video_name": sample.video_path.name,
        "part_file": part_path.name,
        "window_count": len(sample_rows),
        "decoded_frames": int(counter_out["decoded_frames"] or 0),
        "processed_frames": int(counter_out["processed_frames"] or 0),
        "duplicate_frames_skipped": int(counter_out["duplicate_frames_skipped"] or 0),
        "face_detected_frames": int(counter_out["face_detected_frames"] or 0),
        "valid_ear_frames": int(counter_out["valid_ear_frames"] or 0),
        "valid_mar_frames": int(counter_out["valid_mar_frames"] or 0),
        "valid_pose_frames": int(counter_out["valid_pose_frames"] or 0),
        "first_frame_ts_ms": first_ts,
        "last_frame_ts_ms": last_ts,
        "duration_ms": int(duration_ms),
        "expected_frames": expected_frames,
        "elapsed_sec": round(elapsed_clip, 3),
        "proxy_calibration": proxy_cal_out or None,
    }


def extract_features_from_manifest(
    manifest: DatasetManifest,
    task_name: str = "alertness_3class",
    baseline_by_participant: dict[str, CalibrationBaseline] | None = None,
    ml_config: MLConfig | None = None,
    landmarker_config: FaceLandmarkerConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    output_csv: Path | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    fresh: bool = False,
    workers: int = 1,
    target_fps: float | None = None,
    max_frame_dim: int | None = None,
    keep_checkpoints: bool = False,
    progress_interval_sec: float = 5.0,
    progress_callback: Callable[[ExtractionProgress], None] | None = None,
    video_factory: Callable[[Path], Any] | None = None,
    landmarker_factory: Callable[[FaceLandmarkerConfig], Any] | None = None,
    proxy_calibration_duration_ms: int | None = None,
    calibration_quality_config: CalibrationQualityConfig | None = None,
    disable_proxy_calibration: bool = False,
    manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Phase 1–3 feature extraction over every video in ``manifest`` with checkpointing & resume.

    By default, disables unused MediaPipe blendshapes & transformation matrices (preserving
    landmarks, EAR, MAR, Head Pose, PERCLOS, and temporal features verbatim), streams frames
    without retaining large frame buffers in memory, checkpoints each completed video atomically,
    and writes the final output CSV only after all videos complete cleanly.
    """
    if disable_proxy_calibration and proxy_calibration_duration_ms is not None:
        raise ValueError(
            "Proxy calibration is explicitly disabled (disable_proxy_calibration=True); "
            "cannot combine with proxy_calibration_duration_ms."
        )
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    if target_fps is not None and target_fps <= 0.0:
        raise ValueError(f"target_fps must be > 0 when set, got {target_fps}.")
    if max_frame_dim is not None and max_frame_dim < 64:
        raise ValueError(f"max_frame_dim must be >= 64 when set, got {max_frame_dim}.")

    m_cfg = ml_config or MLConfig()
    # ML schema uses landmarks only (blendshapes/matrices unused -> disable for higher throughput)
    lm_cfg = landmarker_config or FaceLandmarkerConfig(
        running_mode="VIDEO",
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    if (video_factory is not None or landmarker_factory is not None) and workers > 1:
        # Custom test doubles / injected closures cannot be pickled across spawned processes
        workers = 1
    effective_workers = min(int(workers), len(manifest.samples))

    resolved_ckpt_dir: Path | None = checkpoint_dir
    ephemeral_ckpt = False
    if resolved_ckpt_dir is None:
        if output_csv is not None:
            resolved_ckpt_dir = Path(output_csv).with_suffix(".checkpoints")
        else:
            # Even in-memory callers get atomic checkpoint staging cleaned up on success
            ephemeral_parent = Path(manifest.samples[0].video_path).parent
            resolved_ckpt_dir = ephemeral_parent / f".sleepwatch_extract_{uuid.uuid4().hex[:8]}.tmp"
            ephemeral_ckpt = True

    if fresh and resolved_ckpt_dir.exists():
        shutil.rmtree(resolved_ckpt_dir)

    parts_dir = resolved_ckpt_dir / "parts"
    state_path = resolved_ckpt_dir / "checkpoint_state.json"

    calibrated_pids = (
        sorted(baseline_by_participant.keys())
        if baseline_by_participant is not None
        else []
    )
    fingerprint = _build_extraction_fingerprint(
        manifest=manifest,
        task_name=task_name,
        ml_config=m_cfg,
        target_fps=target_fps,
        max_frame_dim=max_frame_dim,
        calibrated_participants=calibrated_pids,
        proxy_calibration_duration_ms=proxy_calibration_duration_ms,
    )
    active_feature_names = resolve_feature_names(m_cfg.feature_schema_version, include_baseline_features=True)
    columns = list(resolve_metadata_columns(m_cfg.feature_schema_version)) + list(active_feature_names)

    completed_meta: dict[str, dict[str, Any]] = {}
    if resume and not fresh and state_path.is_file():
        try:
            saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise ValueError(
                f"Corrupted checkpoint state file at {state_path}: {exc}. "
                "Re-run with --fresh (or fresh=True) to start cleanly."
            ) from exc
        if saved_state.get("config_fingerprint") != fingerprint:
            raise ValueError(
                f"Existing checkpoint at {resolved_ckpt_dir} does not match the current manifest or "
                "extraction configuration (--window-ms/--step-ms/--task/--target-fps). "
                "Re-run with --fresh (or fresh=True) to clear old checkpoints and start over."
            )
        raw_completed = saved_state.get("completed_samples") or {}
        for sample in manifest.samples:
            entry = raw_completed.get(sample.sample_id)
            if not entry:
                continue
            part_file = parts_dir / entry["part_file"]
            try:
                _validate_checkpoint_part(
                    part_file,
                    expected_sample=sample,
                    expected_window_count=int(entry["window_count"]),
                    expected_columns=columns,
                )
                completed_meta[sample.sample_id] = entry
            except (FeatureSchemaError, OSError, ValueError, KeyError):
                # Corrupt/incomplete checkpoint part is safely excluded so this clip re-runs cleanly
                continue

    parts_dir.mkdir(parents=True, exist_ok=True)
    state_payload: dict[str, Any] = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "status": "in_progress",
        "config_fingerprint": fingerprint,
        "task_name": task_name,
        "manifest_sample_ids": [s.sample_id for s in manifest.samples],
        "completed_samples": dict(completed_meta),
        "failed_samples": {},
    }
    _write_json_atomic(state_path, state_payload)

    # Probe total expected frames up front for reliable percentage & ETA calculation
    total_clips = len(manifest.samples)
    clip_expected_map: dict[str, int | None] = {}
    if video_factory is None:
        for s in manifest.samples:
            clip_expected_map[s.sample_id] = _probe_video_frame_count(s.video_path)
    else:
        for s in manifest.samples:
            clip_expected_map[s.sample_id] = None

    total_expected_all: int | None = (
        sum(clip_expected_map[s.sample_id] or 0 for s in manifest.samples)
        if all(clip_expected_map[s.sample_id] is not None for s in manifest.samples)
        else None
    )

    run_start = time.perf_counter()
    completed_frames_prior = sum(int(e.get("decoded_frames", 0)) for e in completed_meta.values())
    active_decoded_frames: dict[str, int] = {}
    new_frames_done_finished = 0
    total_windows_so_far = sum(int(e.get("window_count", 0)) for e in completed_meta.values())

    def _compute_eta_sec(current_new_frames: int, finished_new_clips: int) -> float | None:
        elapsed = time.perf_counter() - run_start
        if elapsed < 3.0:
            return None
        if total_expected_all is not None:
            total_done_global = completed_frames_prior + current_new_frames
            remaining_frames = max(0, total_expected_all - total_done_global)
            if current_new_frames < 150:
                return None
            rate = current_new_frames / elapsed
            return (remaining_frames / rate) if rate > 0 else None
        remaining_clips = total_clips - len(completed_meta)
        if finished_new_clips < 2:
            return None
        rate_clips = finished_new_clips / elapsed
        return (remaining_clips / rate_clips) if rate_clips > 0 else None

    if completed_meta and progress_callback is not None:
        last_resumed = manifest.samples[0]
        for s in manifest.samples:
            if s.sample_id in completed_meta:
                last_resumed = s
        progress_callback(
            ExtractionProgress(
                event_type="resume",
                sample_id=last_resumed.sample_id,
                participant_id=last_resumed.participant_id,
                video_name=last_resumed.video_path.name,
                clip_index=len(completed_meta),
                total_clips=total_clips,
                completed_clips=len(completed_meta),
                clip_frames_processed=0,
                clip_expected_frames=None,
                clip_progress_pct=100.0 if len(completed_meta) == total_clips else 0.0,
                clip_windows_extracted=0,
                total_windows_extracted=total_windows_so_far,
                elapsed_sec=0.0,
                eta_sec=None,
            )
        )

    pending_tasks: list[tuple[int, ManifestSample]] = [
        (idx + 1, sample)
        for idx, sample in enumerate(manifest.samples)
        if sample.sample_id not in completed_meta
    ]

    finished_new_clips = 0

    class _InlineProgressQueue:
        """Direct in-process progress adapter when running with workers=1."""

        def put(self, event: dict[str, Any]) -> None:
            sid = event["sample_id"]
            active_decoded_frames[sid] = int(event["decoded_frames"])
            cur_new = new_frames_done_finished + sum(active_decoded_frames.values())
            exp = event["expected_frames"]
            pct = min(100.0, (event["decoded_frames"] / float(exp) * 100.0)) if exp else None
            if progress_callback is not None:
                progress_callback(
                    ExtractionProgress(
                        event_type="frame",
                        sample_id=sid,
                        participant_id=event["participant_id"],
                        video_name=event["video_name"],
                        clip_index=event["clip_index"],
                        total_clips=total_clips,
                        completed_clips=len(completed_meta),
                        clip_frames_processed=event["decoded_frames"],
                        clip_expected_frames=exp,
                        clip_progress_pct=pct,
                        clip_windows_extracted=0,
                        total_windows_extracted=total_windows_so_far,
                        elapsed_sec=round(time.perf_counter() - run_start, 2),
                        eta_sec=_compute_eta_sec(cur_new, finished_new_clips),
                    )
                )

    def _record_completed_clip(res: dict[str, Any]) -> None:
        nonlocal new_frames_done_finished, total_windows_so_far, finished_new_clips
        sid = res["sample_id"]
        active_decoded_frames.pop(sid, None)
        new_frames_done_finished += int(res["decoded_frames"])
        total_windows_so_far += int(res["window_count"])
        finished_new_clips += 1

        completed_meta[sid] = {
            "sample_id": sid,
            "participant_id": res["participant_id"],
            "part_file": res["part_file"],
            "window_count": int(res["window_count"]),
            "decoded_frames": int(res["decoded_frames"]),
            "processed_frames": int(res["processed_frames"]),
            "duplicate_frames_skipped": int(res.get("duplicate_frames_skipped", 0)),
            "face_detected_frames": int(res.get("face_detected_frames", 0)),
            "valid_ear_frames": int(res.get("valid_ear_frames", 0)),
            "valid_mar_frames": int(res.get("valid_mar_frames", 0)),
            "valid_pose_frames": int(res.get("valid_pose_frames", 0)),
            "first_frame_ts_ms": res.get("first_frame_ts_ms"),
            "last_frame_ts_ms": res.get("last_frame_ts_ms"),
            "duration_ms": int(res.get("duration_ms", 0)),
            "expected_frames": res.get("expected_frames"),
            "elapsed_sec": float(res["elapsed_sec"]),
        }
        state_payload["completed_samples"] = dict(completed_meta)
        _write_json_atomic(state_path, state_payload)

        if progress_callback is not None:
            exp = res["expected_frames"] or res["decoded_frames"] or 1
            pct = min(100.0, (res["decoded_frames"] / float(exp) * 100.0)) if exp else 100.0
            progress_callback(
                ExtractionProgress(
                    event_type="clip_done",
                    sample_id=sid,
                    participant_id=res["participant_id"],
                    video_name=res["video_name"],
                    clip_index=int(res["clip_index"]),
                    total_clips=total_clips,
                    completed_clips=len(completed_meta),
                    clip_frames_processed=int(res["decoded_frames"]),
                    clip_expected_frames=res["expected_frames"],
                    clip_progress_pct=pct,
                    clip_windows_extracted=int(res["window_count"]),
                    total_windows_extracted=total_windows_so_far,
                    elapsed_sec=round(time.perf_counter() - run_start, 2),
                    eta_sec=_compute_eta_sec(new_frames_done_finished, finished_new_clips),
                )
            )

    try:
        if pending_tasks:
            if effective_workers == 1:
                inline_q = _InlineProgressQueue() if progress_callback is not None else None
                for clip_idx, sample in pending_tasks:
                    baseline = (
                        baseline_by_participant.get(sample.participant_id)
                        if baseline_by_participant is not None
                        else None
                    )
                    part_path = parts_dir / _safe_part_filename(sample.sample_id)
                    try:
                        res = _extract_single_sample_task(
                            (
                                clip_idx,
                                sample,
                                task_name,
                                baseline,
                                m_cfg,
                                lm_cfg,
                                temporal_config,
                                target_fps,
                                max_frame_dim,
                                part_path,
                                True,
                                progress_interval_sec,
                                inline_q,
                                video_factory,
                                landmarker_factory,
                                proxy_calibration_duration_ms,
                                calibration_quality_config,
                            )
                        )
                    except Exception as exc:
                        state_payload["status"] = "failed"
                        state_payload["failed_samples"][sample.sample_id] = str(exc)
                        _write_json_atomic(state_path, state_payload)
                        raise RuntimeError(
                            f"Feature extraction failed on sample_id={sample.sample_id!r} "
                            f"({sample.video_path}): {exc}. Completed {len(completed_meta)}/{total_clips} "
                            f"clip(s) remain saved in checkpoint {resolved_ckpt_dir}."
                        ) from exc
                    _record_completed_clip(res)
            else:
                mp_ctx = multiprocessing.get_context("spawn")
                with mp_ctx.Manager() as manager:
                    mp_queue = manager.Queue() if progress_callback is not None else None
                    pool = ProcessPoolExecutor(max_workers=effective_workers, mp_context=mp_ctx)
                    aborted_wait = False
                    try:
                        future_to_sample = {}
                        for clip_idx, sample in pending_tasks:
                            baseline = (
                                baseline_by_participant.get(sample.participant_id)
                                if baseline_by_participant is not None
                                else None
                            )
                            part_path = parts_dir / _safe_part_filename(sample.sample_id)
                            fut = pool.submit(
                                _extract_single_sample_task,
                                (
                                    clip_idx,
                                    sample,
                                    task_name,
                                    baseline,
                                    m_cfg,
                                    lm_cfg,
                                    temporal_config,
                                    target_fps,
                                    max_frame_dim,
                                    part_path,
                                    False,
                                    progress_interval_sec,
                                    mp_queue,
                                    None,
                                    None,
                                    proxy_calibration_duration_ms,
                                    calibration_quality_config,
                                ),
                            )
                            future_to_sample[fut] = (clip_idx, sample)

                        pending_futs = set(future_to_sample.keys())
                        while pending_futs:
                            if mp_queue is not None:
                                while True:
                                    try:
                                        ev = mp_queue.get_nowait()
                                    except queue.Empty:
                                        break
                                    sid = ev["sample_id"]
                                    active_decoded_frames[sid] = int(ev["decoded_frames"])
                                    cur_new = new_frames_done_finished + sum(active_decoded_frames.values())
                                    exp = ev["expected_frames"]
                                    pct = (
                                        min(100.0, (ev["decoded_frames"] / float(exp) * 100.0))
                                        if exp
                                        else None
                                    )
                                    if progress_callback is not None:
                                        progress_callback(
                                            ExtractionProgress(
                                                event_type="frame",
                                                sample_id=sid,
                                                participant_id=ev["participant_id"],
                                                video_name=ev["video_name"],
                                                clip_index=ev["clip_index"],
                                                total_clips=total_clips,
                                                completed_clips=len(completed_meta),
                                                clip_frames_processed=ev["decoded_frames"],
                                                clip_expected_frames=exp,
                                                clip_progress_pct=pct,
                                                clip_windows_extracted=0,
                                                total_windows_extracted=total_windows_so_far,
                                                elapsed_sec=round(time.perf_counter() - run_start, 2),
                                                eta_sec=_compute_eta_sec(cur_new, finished_new_clips),
                                            )
                                        )

                            done_now = {f for f in pending_futs if f.done()}
                            for fut in sorted(done_now, key=lambda x: future_to_sample[x][0]):
                                pending_futs.remove(fut)
                                _clip_idx, sample = future_to_sample[fut]
                                try:
                                    res = fut.result()
                                except Exception as exc:
                                    aborted_wait = True
                                    for rem in pending_futs:
                                        rem.cancel()
                                    pool.shutdown(wait=False, cancel_futures=True)
                                    state_payload["status"] = "failed"
                                    state_payload["failed_samples"][sample.sample_id] = str(exc)
                                    _write_json_atomic(state_path, state_payload)
                                    raise RuntimeError(
                                        f"Feature extraction failed on sample_id={sample.sample_id!r} "
                                        f"({sample.video_path}): {exc}. Completed {len(completed_meta)}/{total_clips} "
                                        f"clip(s) remain saved in checkpoint {resolved_ckpt_dir}."
                                    ) from exc
                                _record_completed_clip(res)

                            if pending_futs:
                                time.sleep(0.15)
                    except KeyboardInterrupt:
                        aborted_wait = True
                        for rem in pending_futs:
                            rem.cancel()
                        pool.shutdown(wait=False, cancel_futures=True)
                        state_payload["status"] = "interrupted"
                        _write_json_atomic(state_path, state_payload)
                        raise
                    finally:
                        if not aborted_wait:
                            pool.shutdown(wait=True)
    except KeyboardInterrupt:
        state_payload["status"] = "interrupted"
        _write_json_atomic(state_path, state_payload)
        raise

    # Merge validated per-video checkpoint parts strictly in manifest order & guard against duplicates
    part_frames: list[pd.DataFrame] = []
    seen_window_keys: set[tuple[str, int, int]] = set()

    for sample in manifest.samples:
        entry = completed_meta.get(sample.sample_id)
        if entry is None:
            raise RuntimeError(
                f"Extraction incomplete: missing sample_id={sample.sample_id!r}. "
                "Refusing to emit partial dataset as complete."
            )
        part_df = _validate_checkpoint_part(
            parts_dir / entry["part_file"],
            expected_sample=sample,
            expected_window_count=int(entry["window_count"]),
            expected_columns=columns,
        )
        if not part_df.empty:
            for row_sid, w_start, w_end in zip(
                part_df["sample_id"].astype(str),
                part_df["window_start_ms"].astype(int),
                part_df["window_end_ms"].astype(int),
            ):
                key = (row_sid, w_start, w_end)
                if key in seen_window_keys:
                    raise FeatureSchemaError(
                        f"Duplicate extracted window detected during merge: {key}"
                    )
                seen_window_keys.add(key)
            part_frames.append(part_df)

    if part_frames:
        df = pd.concat(part_frames, ignore_index=True)
        # Ensure IDs and provenance strings retain clean string dtype
        df["sample_id"] = df["sample_id"].astype(str)
        df["participant_id"] = df["participant_id"].astype(str)
        df["session_id"] = df["session_id"].astype(str)
        if m_cfg.feature_schema_version == FEATURE_SCHEMA_V2_1:
            df["calibration_status"] = df["calibration_status"].astype(str)
            df["threshold_source"] = df["threshold_source"].astype(str)
    else:
        df = pd.DataFrame(columns=columns)

    per_video_stats: list[dict[str, Any]] = []
    effective_fps_vals: list[float] = []
    for sample in manifest.samples:
        entry = completed_meta[sample.sample_id]
        dur_ms = int(entry.get("duration_ms", 0) or 0)
        dec = int(entry.get("decoded_frames", 0) or 0)
        proc = int(entry.get("processed_frames", 0) or 0)
        raw_fps = (dec / (dur_ms / 1000.0)) if dur_ms > 0 else None
        eff_fps = (proc / (dur_ms / 1000.0)) if dur_ms > 0 else None
        if eff_fps is not None:
            effective_fps_vals.append(eff_fps)
        per_video_stats.append(
            {
                "sample_id": sample.sample_id,
                "participant_id": sample.participant_id,
                "session_id": sample.session_id,
                "source_label": sample.label,
                "video_file": sample.video_path.name,
                "window_count": int(entry.get("window_count", 0) or 0),
                "decoded_frames": dec,
                "processed_frames": proc,
                "duplicate_frames_skipped": int(entry.get("duplicate_frames_skipped", 0) or 0),
                "face_detected_frames": int(entry.get("face_detected_frames", 0) or 0),
                "valid_ear_frames": int(entry.get("valid_ear_frames", 0) or 0),
                "valid_mar_frames": int(entry.get("valid_mar_frames", 0) or 0),
                "valid_pose_frames": int(entry.get("valid_pose_frames", 0) or 0),
                "first_frame_ts_ms": entry.get("first_frame_ts_ms"),
                "last_frame_ts_ms": entry.get("last_frame_ts_ms"),
                "duration_ms": dur_ms,
                "raw_decoded_fps": round(raw_fps, 3) if raw_fps is not None else None,
                "effective_processed_fps": round(eff_fps, 3) if eff_fps is not None else None,
                "expected_frames": entry.get("expected_frames"),
                "elapsed_sec": float(entry.get("elapsed_sec", 0.0) or 0.0),
            }
        )

    import platform
    import sys

    deps: dict[str, str] = {"cv2": str(cv2.__version__), "numpy": str(np.__version__), "pandas": str(pd.__version__)}
    try:
        import mediapipe as _mp

        deps["mediapipe"] = str(_mp.__version__)
    except Exception:
        pass
    try:
        import sklearn as _sk

        deps["scikit_learn"] = str(_sk.__version__)
    except Exception:
        pass

    meta = get_feature_extraction_metadata(m_cfg, temporal_config, target_fps=target_fps)
    meta["manifest_sample_count"] = len(manifest.samples)
    meta["completed_sample_count"] = len(completed_meta)
    meta["extracted_window_count"] = len(df)
    meta["extraction_complete"] = True
    meta["task_name"] = task_name
    meta["workers"] = effective_workers
    meta["target_fps"] = target_fps
    meta["max_frame_dim"] = max_frame_dim
    meta["mediapipe_blendshapes_enabled"] = bool(lm_cfg.output_face_blendshapes)
    meta["mediapipe_matrices_enabled"] = bool(lm_cfg.output_facial_transformation_matrixes)
    meta["calibrated_participant_count"] = len(calibrated_pids)
    meta["uncalibrated_participant_count"] = len(set(manifest.participants) - set(calibrated_pids))
    meta["proxy_calibration_enabled"] = proxy_calibration_duration_ms is not None
    meta["proxy_calibration_explicitly_disabled"] = bool(
        disable_proxy_calibration or proxy_calibration_duration_ms is None
    )
    meta["proxy_calibration_mode"] = (
        "disabled" if proxy_calibration_duration_ms is None else "opening_segment_proxy"
    )
    if manifest_path is not None:
        mp = Path(manifest_path)
        meta["source_manifest_path"] = str(mp)
        if mp.is_file():
            meta["source_manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    meta["extraction_config"] = {
        "schema_version": m_cfg.feature_schema_version,
        "task_name": task_name,
        "window_duration_ms": m_cfg.window_duration_ms,
        "window_step_ms": m_cfg.window_step_ms,
        "min_valid_observation_ms": m_cfg.min_valid_observation_ms,
        "target_fps": target_fps,
        "max_frame_dim": max_frame_dim,
        "workers": effective_workers,
        "proxy_calibration_enabled": proxy_calibration_duration_ms is not None,
        "proxy_calibration_explicitly_disabled": bool(
            disable_proxy_calibration or proxy_calibration_duration_ms is None
        ),
    }
    meta["environment"] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": deps,
    }
    meta["sampling_and_timestamp_audit"] = {
        "total_videos": len(per_video_stats),
        "total_decoded_frames": sum(v["decoded_frames"] for v in per_video_stats),
        "total_processed_frames": sum(v["processed_frames"] for v in per_video_stats),
        "total_duplicate_frames_skipped": sum(v["duplicate_frames_skipped"] for v in per_video_stats),
        "total_face_detected_frames": sum(v["face_detected_frames"] for v in per_video_stats),
        "total_valid_ear_frames": sum(v["valid_ear_frames"] for v in per_video_stats),
        "total_valid_mar_frames": sum(v["valid_mar_frames"] for v in per_video_stats),
        "total_valid_pose_frames": sum(v["valid_pose_frames"] for v in per_video_stats),
        "total_duration_ms": sum(v["duration_ms"] for v in per_video_stats),
        "requested_target_fps": target_fps,
        "min_effective_processed_fps": round(min(effective_fps_vals), 3) if effective_fps_vals else None,
        "median_effective_processed_fps": round(float(np.median(effective_fps_vals)), 3) if effective_fps_vals else None,
        "max_effective_processed_fps": round(max(effective_fps_vals), 3) if effective_fps_vals else None,
        "monotonic_timestamps_enforced": True,
    }
    meta["per_video_stats"] = per_video_stats
    if m_cfg.feature_schema_version == FEATURE_SCHEMA_V2_1 and not df.empty:
        meta["calibration_status_counts"] = {
            str(k): int(v) for k, v in df["calibration_status"].astype(str).value_counts().items()
        }
        meta["threshold_source_counts"] = {
            str(k): int(v) for k, v in df["threshold_source"].astype(str).value_counts().items()
        }

    if output_csv is not None:
        output_csv = Path(output_csv)
        _write_csv_atomic(df, output_csv)
        meta["output_csv_sha256"] = hashlib.sha256(output_csv.read_bytes()).hexdigest()
        meta_path = output_csv.with_suffix(".metadata.json")
        _write_json_atomic(meta_path, meta)

    state_payload["status"] = "completed"
    _write_json_atomic(state_path, state_payload)

    if (ephemeral_ckpt or not keep_checkpoints) and resolved_ckpt_dir.exists():
        shutil.rmtree(resolved_ckpt_dir, ignore_errors=True)

    return df, meta
