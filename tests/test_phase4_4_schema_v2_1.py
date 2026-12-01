"""Phase 4.1.4 tests for ML Feature Schema V2.1 design, provenance, and compatibility."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sleepwatch.calibration import CalibrationBaseline, CalibrationState
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    ML_MODELS_DIR,
    MLConfig,
    SUPPORTED_ML_SCHEMA_VERSIONS,
    TemporalConfig,
)
from sleepwatch.dashboard.monitor_service import discover_available_ml_models
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import (
    ALL_METADATA_COLUMNS,
    APPROVED_FEATURE_SCHEMAS,
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CALIBRATION_INDEPENDENT_FEATURES_V2_1,
    CALIBRATION_STATUS_ACCEPTED,
    CALIBRATION_STATUS_PROXY_ACCEPTED,
    CALIBRATION_STATUS_PROXY_INSUFFICIENT,
    CALIBRATION_STATUS_PROXY_REJECTED,
    CALIBRATION_STATUS_UNAVAILABLE,
    CORE_TEMPORAL_FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES_V2,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_V2_1,
    FEATURE_SCHEMAS_BY_VERSION,
    FEATURE_SPECS_V2_1,
    METADATA_COLUMNS_V2_1,
    THRESHOLD_SOURCE_ACCEPTED,
    THRESHOLD_SOURCE_FIXED_FALLBACK,
    THRESHOLD_SOURCE_PROXY,
    THRESHOLD_SOURCE_UNAVAILABLE,
    UNBASELINE_EXCLUDED_FEATURES,
    DatasetManifest,
    FeatureSchemaError,
    MLPredictor,
    ManifestSample,
    ModelArtifactBundle,
    ModelArtifactError,
    build_feature_vector,
    extract_features_from_manifest,
    extract_windows_from_frame_stream,
    get_feature_extraction_metadata,
    get_feature_schema_spec,
    load_model_bundle,
    prepare_unbaseline_dataset,
    resolve_excluded_features,
    resolve_feature_names,
    resolve_metadata_columns,
    run_grouped_cv_training,
    save_model_bundle,
)
from sleepwatch.ml.feature_builder import METADATA_COLUMNS
from sleepwatch.temporal import TemporalAnalysisPipeline, WindowSummary
from sleepwatch.video_io import VideoFrame


def _sample(tmp_path: Path, name: str = "clip.mp4", label: str = "Alert", pid: str = "P01") -> ManifestSample:
    vid = tmp_path / name
    if not vid.exists():
        vid.write_bytes(b"placeholder")
    return ManifestSample(f"s_{pid}_{name}", pid, f"{pid}_{label}", vid, label, "UTA-RLDD", fold_id=1)


def _baseline(
    ear: float = 0.38,
    mar: float = 0.02,
    pitch: float = -8.0,
    yaw: float = -2.0,
    roll: float = 1.0,
    source: str = "dedicated_calibration",
) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-25T00:00:00+00:00",
        sample_count=50,
        duration_seconds=6.0,
        ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        calibration_source=source,
        quality_status=CalibrationState.ACCEPTED.value,
    )


def _ff(
    ts: int,
    face: bool = True,
    ear: float | None = 0.37,
    left_ear: float | None = None,
    right_ear: float | None = None,
    mar: float | None = 0.02,
    pitch: float | None = -8.0,
    yaw: float | None = -2.0,
    roll: float | None = 1.0,
) -> FrameFeatures:
    if not face:
        return FrameFeatures(ts, False, None, None, None, None, None, None, None)
    le = ear if left_ear is None else left_ear
    re = ear if right_ear is None else right_ear
    avg = ear if (le is None or re is None) else (le + re) / 2.0
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=True,
        left_ear=le,
        right_ear=re,
        average_ear=avg,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )


def test_v21_feature_registry_ordering_and_provenance_spec() -> None:
    """Verify V2.1 constants, exact feature partitioning, ordering, and spec metadata."""
    assert FEATURE_SCHEMA_V2_1 == "2.1"
    assert FEATURE_SCHEMA_V2_1 in SUPPORTED_ML_SCHEMA_VERSIONS
    assert len(FEATURE_NAMES_V2_1) == 26
    assert len(CORE_TEMPORAL_FEATURE_NAMES_V2_1) == 13
    assert CORE_TEMPORAL_FEATURE_NAMES_V2_1 == CALIBRATION_INDEPENDENT_FEATURES_V2_1
    assert len(BASELINE_DEPENDENT_FEATURES_V2_1) == 13

    assert set(CORE_TEMPORAL_FEATURE_NAMES_V2_1).isdisjoint(set(BASELINE_DEPENDENT_FEATURES_V2_1))
    assert set(CORE_TEMPORAL_FEATURE_NAMES_V2_1) | set(BASELINE_DEPENDENT_FEATURES_V2_1) == set(
        FEATURE_NAMES_V2_1
    )
    assert set(FEATURE_NAMES_V2_1).isdisjoint(set(ALL_METADATA_COLUMNS))
    assert tuple(n for n in FEATURE_NAMES_V2_1 if n in CORE_TEMPORAL_FEATURE_NAMES_V2_1) == (
        CORE_TEMPORAL_FEATURE_NAMES_V2_1
    )

    assert resolve_feature_names(FEATURE_SCHEMA_V2_1, include_baseline_features=True) == FEATURE_NAMES_V2_1
    assert resolve_feature_names(FEATURE_SCHEMA_V2_1, include_baseline_features=False) == (
        CORE_TEMPORAL_FEATURE_NAMES_V2_1
    )
    assert resolve_excluded_features(FEATURE_SCHEMA_V2_1) == BASELINE_DEPENDENT_FEATURES_V2_1
    assert resolve_metadata_columns(FEATURE_SCHEMA_V2_1) == METADATA_COLUMNS_V2_1
    assert resolve_metadata_columns(FEATURE_SCHEMA_V2) == METADATA_COLUMNS
    assert FEATURE_NAMES_V2_1 in APPROVED_FEATURE_SCHEMAS
    assert CORE_TEMPORAL_FEATURE_NAMES_V2_1 in APPROVED_FEATURE_SCHEMAS
    assert FEATURE_SCHEMAS_BY_VERSION[FEATURE_SCHEMA_V2_1] == (
        FEATURE_NAMES_V2_1,
        CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    )

    spec = get_feature_schema_spec(FEATURE_SCHEMA_V2_1)
    assert spec["schema_version"] == "2.1"
    assert spec["feature_count_full"] == 26
    assert spec["feature_count_core"] == 13
    assert spec["feature_count_baseline_dependent"] == 13
    assert spec["calibration_independent_features"] == list(CORE_TEMPORAL_FEATURE_NAMES_V2_1)
    assert spec["personal_baseline_dependent_features"] == list(BASELINE_DEPENDENT_FEATURES_V2_1)
    assert "threshold_source" in spec
    assert "calibration_status" in spec
    assert "pitch_range" in spec["rejected_candidates"]
    assert set(FEATURE_SPECS_V2_1.keys()) == set(FEATURE_NAMES_V2_1)

    for feat_name in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        fspec = FEATURE_SPECS_V2_1[feat_name]
        assert fspec["calibration_independent"] is True
        assert fspec["personal_baseline_dependent"] is False
    for feat_name in BASELINE_DEPENDENT_FEATURES_V2_1:
        fspec = FEATURE_SPECS_V2_1[feat_name]
        assert fspec["calibration_independent"] is False
        assert fspec["personal_baseline_dependent"] is True
        assert fspec["threshold_source_when_uncalibrated"] == THRESHOLD_SOURCE_UNAVAILABLE

    meta = get_feature_extraction_metadata(MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1), target_fps=15.0)
    assert meta["feature_schema_version"] == "2.1"
    assert meta["feature_count"] == 26
    assert meta["ml_fixed_fallback_disabled"] is True
    assert meta["calibration_independent"] == list(CORE_TEMPORAL_FEATURE_NAMES_V2_1)
    assert meta["personal_baseline_dependent"] == list(BASELINE_DEPENDENT_FEATURES_V2_1)
    assert meta["threshold_source"]["ml_features_when_uncalibrated"] == THRESHOLD_SOURCE_UNAVAILABLE


def test_v1_and_v2_backward_compatibility_preserved(tmp_path: Path) -> None:
    """Existing V1.0 and V2.0 contracts, counts, defaults, and saved models stay untouched."""
    assert MLConfig().feature_schema_version == "1.0"
    assert len(FEATURE_NAMES) == 22
    assert len(CORE_TEMPORAL_FEATURE_NAMES) == 17
    assert len(FEATURE_NAMES_V2) == 19
    assert len(CORE_TEMPORAL_FEATURE_NAMES_V2) == 14
    assert len(METADATA_COLUMNS) == 14
    assert "calibration_status" not in METADATA_COLUMNS

    discovered = discover_available_ml_models(ML_MODELS_DIR)
    assert "logistic_regression" in discovered and "random_forest" in discovered
    v1_pred = MLPredictor.from_saved_model("logistic_regression", models_dir=ML_MODELS_DIR)
    assert v1_pred.bundle.feature_schema_version == "1.0"
    assert v1_pred.bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES

    # V1 and V2.0 continue to emit their exact historical feature sets without V2.1 changes
    sample = _sample(tmp_path)
    frames = [_ff(t, ear=0.16, mar=0.38, pitch=-18.0) for t in range(0, 31_000, 500)]
    rows_v2 = extract_windows_from_frame_stream(
        sample,
        frames,
        baseline=None,
        ml_config=MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows_v2) == 1
    assert set(METADATA_COLUMNS).issubset(rows_v2[0].keys())
    assert "calibration_status" not in rows_v2[0]
    assert rows_v2[0]["perclos"] == pytest.approx(100.0)


def test_no_fixed_threshold_fallback_and_phase3_rules_remain_operational(tmp_path: Path) -> None:
    """Uncalibrated V2.1 keeps fixed-threshold features NaN while Phase 3 RuleClassifier stays operational."""
    sample = _sample(tmp_path, pid="01")
    # Simulate Participant 01 open-eye scale (~0.16 < 0.21), wide mouth (> 0.35), tilted pitch (< 0.0)
    frames = []
    for idx, ts in enumerate(range(0, 31_000, 250)):
        ear = 0.08 if (idx % 10 in (4, 5)) else 0.16  # 20% eye closures from open EAR 0.16
        mar = 0.38 if 10_000 <= ts <= 12_000 else 0.02
        pitch = -16.0 if 20_000 <= ts <= 24_000 else -14.0
        frames.append(_ff(ts, ear=ear, mar=mar, pitch=pitch))

    # Live pipeline without baseline (Phase 3 RuleClassifier uses fallback thresholds operationally)
    pipe = TemporalAnalysisPipeline(baseline=None)
    for f in frames:
        res = pipe.process(f)

    # Confirm Phase 3 fallback actually produced non-NaN fallback values inside WindowSummary
    assert res.window_summary.perclos is not None
    assert res.window_summary.perclos > 90.0
    assert res.classification.state.value in {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY", "POSSIBLE_SLEEP"}

    # Build V2.1 vector on the same WindowSummary & pipeline -> must block all 13 baseline-dependent values
    vec = build_feature_vector(
        summary=res.window_summary,
        frame_history=frames,
        pipeline=pipe,
        baseline=None,
        schema_version=FEATURE_SCHEMA_V2_1,
    )
    assert vec.feature_names == FEATURE_NAMES_V2_1
    assert vec.baseline_calibrated is False
    assert vec.calibration_status == CALIBRATION_STATUS_UNAVAILABLE
    assert vec.threshold_source == THRESHOLD_SOURCE_UNAVAILABLE

    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        assert math.isnan(vec.values[bfeat]), f"Expected NaN without baseline for {bfeat}, got {vec.values[bfeat]}"

    for cfeat in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        assert math.isfinite(vec.values[cfeat]), f"Expected finite {cfeat}, got {vec.values[cfeat]}"
    assert vec.values["ear_p90"] == pytest.approx(0.16, abs=1e-6)
    assert vec.values["ear_p10"] < vec.values["ear_p90"]
    assert 0.0 < vec.values["ear_p10_to_p90_ratio"] < 1.0

    # End-to-end uncalibrated V2.1 extraction keeps RuleClassifier state operational while ML baseline features stay NaN
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1, window_duration_ms=30_000, window_step_ms=30_000)
    rows = extract_windows_from_frame_stream(sample, frames, baseline=None, ml_config=cfg)
    assert len(rows) == 1
    row = rows[0]
    assert row["rule_classifier_state"] == res.classification.state.value
    assert row["calibration_status"] == CALIBRATION_STATUS_UNAVAILABLE
    assert row["threshold_source"] == THRESHOLD_SOURCE_UNAVAILABLE
    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        assert math.isnan(row[bfeat])

    # Guard against mixing uncalibrated pipeline (0.21 fallback thresholds) with calibrated baseline in V2.1
    with pytest.raises(ValueError, match="uncalibrated TemporalAnalysisPipeline"):
        build_feature_vector(
            summary=res.window_summary,
            frame_history=frames,
            pipeline=pipe,
            baseline=_baseline(),
            schema_version=FEATURE_SCHEMA_V2_1,
        )


def test_rejected_and_insufficient_proxy_stay_uncalibrated_in_v21(tmp_path: Path) -> None:
    """Failed or insufficient opening proxy calibration keeps V2.1 baseline features strictly NaN."""
    sample = _sample(tmp_path)
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1, window_duration_ms=30_000, window_step_ms=30_000)

    # Case A: Eyes closed during opening 10s -> proxy REJECTED
    closed_opening = [_ff(t, ear=0.14) for t in range(0, 10_250, 250)]
    open_after = [_ff(t, ear=0.36) for t in range(10_250, 42_000, 250)]
    meta_rej: dict[str, Any] = {}
    rows_rej = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=closed_opening + open_after,
        baseline=None,
        ml_config=cfg,
        proxy_calibration_duration_ms=10_000,
        calibration_result_out=meta_rej,
    )
    assert meta_rej["state"] == CalibrationState.REJECTED.value
    assert len(rows_rej) == 1
    assert rows_rej[0]["baseline_calibrated"] is False
    assert rows_rej[0]["calibration_status"] == CALIBRATION_STATUS_PROXY_REJECTED
    assert rows_rej[0]["threshold_source"] == THRESHOLD_SOURCE_UNAVAILABLE
    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        assert math.isnan(rows_rej[0][bfeat])

    # Case B: Missing face during opening 10s -> INSUFFICIENT_DATA
    missing_opening = [_ff(t, face=False) for t in range(0, 10_250, 250)]
    meta_ins: dict[str, Any] = {}
    rows_ins = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=missing_opening + open_after,
        baseline=None,
        ml_config=cfg,
        proxy_calibration_duration_ms=10_000,
        calibration_result_out=meta_ins,
    )
    assert meta_ins["state"] == CalibrationState.INSUFFICIENT_DATA.value
    assert len(rows_ins) == 1
    assert rows_ins[0]["baseline_calibrated"] is False
    assert rows_ins[0]["calibration_status"] == CALIBRATION_STATUS_PROXY_INSUFFICIENT
    assert rows_ins[0]["threshold_source"] == THRESHOLD_SOURCE_UNAVAILABLE
    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        assert math.isnan(rows_ins[0][bfeat])


def test_accepted_personal_and_proxy_baselines_populate_v21_cleanly(tmp_path: Path) -> None:
    """Accepted personal baseline unlocks all 26 V2.1 features without altering calibration-independent values."""
    sample = _sample(tmp_path)
    base = _baseline(ear=0.40, mar=0.02, pitch=-8.0, yaw=1.0, roll=-1.0)
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1, window_duration_ms=30_000, window_step_ms=30_000)

    frames = []
    for ts in range(0, 30_500, 500):
        # 1 blink around ts=5000, 1 yawn around ts=12000..14500, 1 nod at ts=21000..22000
        ear = 0.16 if ts == 5_000 else 0.36
        mar = 0.42 if 12_000 <= ts <= 14_000 else 0.03
        pitch = -24.0 if 21_000 <= ts < 22_000 else -8.0
        frames.append(_ff(ts, ear=ear, mar=mar, pitch=pitch, yaw=2.0, roll=0.0))

    rows_cal = extract_windows_from_frame_stream(sample, frames, baseline=base, ml_config=cfg)
    rows_uncal = extract_windows_from_frame_stream(sample, frames, baseline=None, ml_config=cfg)
    assert len(rows_cal) == len(rows_uncal) == 1
    rc, ru = rows_cal[0], rows_uncal[0]

    assert rc["baseline_calibrated"] is True
    assert rc["calibration_status"] == CALIBRATION_STATUS_ACCEPTED
    assert rc["threshold_source"] == THRESHOLD_SOURCE_ACCEPTED
    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        assert math.isfinite(rc[bfeat]), f"Expected finite {bfeat} when calibrated, got {rc[bfeat]}"
    assert rc["blink_rate_per_min"] == pytest.approx(2.0, abs=1e-6)
    assert rc["possible_yawn_rate_per_min"] == pytest.approx(2.0, abs=1e-6)
    assert rc["head_nod_rate_per_min"] == pytest.approx(2.0, abs=1e-6)

    # Every calibration-independent feature must be bit-for-bit identical calibrated vs uncalibrated
    for cfeat in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        assert rc[cfeat] == pytest.approx(ru[cfeat], abs=1e-12)

    # Verify accepted opening-segment proxy provenance label
    neutral_opening = [_ff(t, ear=0.38, mar=0.02, pitch=-8.0, yaw=1.0, roll=0.0) for t in range(0, 10_250, 250)]
    eval_after = [_ff(t, ear=0.38, mar=0.02, pitch=-8.0, yaw=1.0, roll=0.0) for t in range(10_250, 42_000, 250)]
    proxy_meta: dict[str, Any] = {}
    rows_proxy = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=neutral_opening + eval_after,
        baseline=None,
        ml_config=cfg,
        proxy_calibration_duration_ms=10_000,
        calibration_result_out=proxy_meta,
    )
    assert proxy_meta["state"] == CalibrationState.ACCEPTED.value
    assert len(rows_proxy) == 1
    assert rows_proxy[0]["baseline_calibrated"] is True
    assert rows_proxy[0]["calibration_status"] == CALIBRATION_STATUS_PROXY_ACCEPTED
    assert rows_proxy[0]["threshold_source"] == THRESHOLD_SOURCE_PROXY
    assert math.isfinite(rows_proxy[0]["perclos"])


def test_controlled_synthetic_distributional_formulas_and_shift_scale_invariance() -> None:
    """Verify exact numerical formulas for all V2.1 distributional features plus FPS/shift/scale invariance."""
    base = _baseline(ear=0.40, pitch=0.0)
    cfg = TemporalConfig(window_duration_ms=30_000, min_valid_observation_ms=10_000)

    # Construct 61 frames over [0..30_000] with known varying EAR, MAR, Pitch
    rng = np.random.default_rng(123)
    timestamps = list(range(0, 30_500, 500))
    ear_seq = np.clip(0.32 + 0.08 * np.sin(np.linspace(0, 4 * np.pi, len(timestamps))), 0.12, 0.45)
    mar_seq = np.clip(0.05 + 0.04 * np.cos(np.linspace(0, 3 * np.pi, len(timestamps))), 0.0, 0.25)
    pitch_seq = -5.0 + 6.0 * np.sin(np.linspace(0, 2 * np.pi, len(timestamps))) + rng.normal(0.0, 0.3, len(timestamps))

    frames = [
        _ff(ts, ear=float(e), left_ear=float(e + 0.01), right_ear=float(e - 0.01), mar=float(m), pitch=float(p))
        for ts, e, m, p in zip(timestamps, ear_seq, mar_seq, pitch_seq)
    ]

    pipe = TemporalAnalysisPipeline(baseline=base, config=cfg)
    for f in frames:
        res = pipe.process(f)
    vec = build_feature_vector(res.window_summary, frames, pipeline=pipe, baseline=base, schema_version=FEATURE_SCHEMA_V2_1)

    # Window at now_ms=30_000 strictly covers half-open (cutoff_ms=0, now_ms=30_000] (excludes t=0)
    in_ear = ear_seq[1:]
    in_mar = mar_seq[1:]
    in_pitch = pitch_seq[1:]
    expected_p10, expected_p25, expected_p75, expected_p90 = np.percentile(in_ear, [10.0, 25.0, 75.0, 90.0])
    assert vec.values["avg_ear"] == pytest.approx(float(np.mean(in_ear)), abs=1e-12)
    assert vec.values["left_ear"] == pytest.approx(float(np.mean(in_ear + 0.01)), abs=1e-12)
    assert vec.values["right_ear"] == pytest.approx(float(np.mean(in_ear - 0.01)), abs=1e-12)
    assert vec.values["ear_std"] == pytest.approx(float(np.std(in_ear, ddof=0)), abs=1e-12)
    assert vec.values["ear_iqr"] == pytest.approx(float(expected_p75 - expected_p25), abs=1e-12)
    assert vec.values["ear_p10"] == pytest.approx(float(expected_p10), abs=1e-12)
    assert vec.values["ear_p90"] == pytest.approx(float(expected_p90), abs=1e-12)
    assert vec.values["ear_p10_to_p90_ratio"] == pytest.approx(float(expected_p10 / expected_p90), abs=1e-12)
    assert vec.values["avg_mar"] == pytest.approx(float(np.mean(in_mar)), abs=1e-12)
    assert vec.values["mar_std"] == pytest.approx(float(np.std(in_mar, ddof=0)), abs=1e-12)
    assert vec.values["pitch_std"] == pytest.approx(float(np.std(in_pitch, ddof=0)), abs=1e-12)

    # Shift + scale invariance: scaling EAR by 0.5 preserves ratio; shifting pitch by +15 deg preserves pitch_std
    frames_shifted_scaled = [
        _ff(ts, ear=float(e * 0.5), mar=float(m + 0.15), pitch=float(p + 15.0))
        for ts, e, m, p in zip(timestamps, ear_seq, mar_seq, pitch_seq)
    ]
    pipe2 = TemporalAnalysisPipeline(baseline=None, config=cfg)
    for f in frames_shifted_scaled:
        res2 = pipe2.process(f)
    vec2 = build_feature_vector(res2.window_summary, frames_shifted_scaled, pipeline=pipe2, baseline=None, schema_version=FEATURE_SCHEMA_V2_1)
    assert vec2.values["ear_p10_to_p90_ratio"] == pytest.approx(vec.values["ear_p10_to_p90_ratio"], abs=1e-12)
    assert vec2.values["mar_std"] == pytest.approx(vec.values["mar_std"], abs=1e-12)
    assert vec2.values["pitch_std"] == pytest.approx(vec.values["pitch_std"], abs=1e-12)

    # Array ordering matches FEATURE_NAMES_V2_1 strictly
    arr = vec.to_ordered_array()
    assert arr.shape == (26,)
    np.testing.assert_allclose(arr, np.array([vec.values[n] for n in FEATURE_NAMES_V2_1]), equal_nan=True)

    # FPS invariance check (15 FPS vs 30 FPS on the same continuous analytical signal)
    waves = {}
    for fps, step_ms in ((15, 67), (30, 33)):
        f_wave = [
            _ff(
                ts,
                ear=float(0.32 + 0.08 * math.sin(2 * math.pi * ts / 15_000.0)),
                mar=float(0.05 + 0.04 * abs(math.cos(math.pi * ts / 15_000.0))),
                pitch=float(-5.0 + 6.0 * math.sin(2 * math.pi * ts / 30_000.0)),
            )
            for ts in range(0, 30_001, step_ms)
        ]
        p_wave = TemporalAnalysisPipeline(baseline=None, config=cfg)
        for fw in f_wave:
            rw = p_wave.process(fw)
        waves[fps] = build_feature_vector(
            rw.window_summary, f_wave, pipeline=p_wave, baseline=None, schema_version=FEATURE_SCHEMA_V2_1
        ).values

    for metric in ("ear_std", "ear_iqr", "ear_p10", "ear_p90", "ear_p10_to_p90_ratio", "mar_std", "pitch_std"):
        assert waves[15][metric] == pytest.approx(waves[30][metric], abs=0.005)


def test_v21_nan_inf_denominator_guard_empty_and_insufficient_windows() -> None:
    """Verify invalid/non-finite sanitization, near-zero ratio guard, empty windows, and partial <10s windows."""
    cfg = TemporalConfig(window_duration_ms=30_000, min_valid_observation_ms=10_000)

    # 1. Empty missing-face window -> coverage=0.0, missing_face=100.0, all other 24 features NaN
    pipe_empty = TemporalAnalysisPipeline(baseline=_baseline(), config=cfg)
    empty_frames = [_ff(t, face=False) for t in range(0, 30_500, 500)]
    for f in empty_frames:
        res_empty = pipe_empty.process(f)
    vec_empty = build_feature_vector(
        res_empty.window_summary, empty_frames, pipeline=pipe_empty, baseline=_baseline(), schema_version=FEATURE_SCHEMA_V2_1
    )
    assert vec_empty.values["measurement_coverage_ratio"] == pytest.approx(0.0)
    assert vec_empty.values["missing_face_percentage"] == pytest.approx(100.0)
    for col in FEATURE_NAMES_V2_1:
        if col in {"measurement_coverage_ratio", "missing_face_percentage"}:
            continue
        assert math.isnan(vec_empty.values[col]), f"Expected NaN on empty window for {col}"

    # 2. Insufficient observation (<10s out of 30s) -> distributional & baseline-dependent features NaN
    pipe_short = TemporalAnalysisPipeline(baseline=None, config=cfg)
    short_frames = [_ff(t, ear=0.35, mar=0.03, pitch=-5.0) for t in range(0, 5_500, 500)]
    for f in short_frames:
        res_short = pipe_short.process(f)
    vec_short = build_feature_vector(
        res_short.window_summary, short_frames, pipeline=pipe_short, baseline=None, schema_version=FEATURE_SCHEMA_V2_1
    )
    assert vec_short.values["measurement_coverage_ratio"] == pytest.approx(5_000.0 / 30_000.0, abs=1e-4)
    assert vec_short.values["avg_ear"] == pytest.approx(0.35)
    for col in (
        "ear_std",
        "ear_iqr",
        "ear_p10",
        "ear_p90",
        "ear_p10_to_p90_ratio",
        "mar_std",
        "pitch_std",
        *BASELINE_DEPENDENT_FEATURES_V2_1,
    ):
        assert math.isnan(vec_short.values[col]), f"Expected NaN on insufficient window for {col}"

    # 3. Non-finite values (NaN/Inf), negative EAR/MAR, partial pose, and tiny EAR (<0.01) denominator guard
    frames_noisy = []
    for idx, ts in enumerate(range(0, 30_500, 500)):
        if idx == 5:
            frames_noisy.append(FrameFeatures(ts, True, float("nan"), float("inf"), float("inf"), float("nan"), -5.0, None, 0.0))
        elif idx == 10:
            frames_noisy.append(FrameFeatures(ts, True, -0.1, 0.0, 0.0, -0.05, float("inf"), 0.0, 0.0))
        else:
            # Tiny collapsed EAR 0.004 < MIN_EAR_RATIO_DENOMINATOR (0.01) -> ear_p10_to_p90_ratio must stay NaN
            frames_noisy.append(_ff(ts, ear=0.004, mar=0.02, pitch=-5.0 if idx == 0 else None, yaw=0.0 if idx == 0 else None, roll=0.0 if idx == 0 else None))
    pipe_noisy = TemporalAnalysisPipeline(baseline=None, config=cfg)
    for f in frames_noisy:
        res_noisy = pipe_noisy.process(f)
    vec_noisy = build_feature_vector(
        res_noisy.window_summary, frames_noisy, pipeline=pipe_noisy, baseline=None, schema_version=FEATURE_SCHEMA_V2_1
    )
    assert all(not math.isinf(v) for v in vec_noisy.values.values())
    assert vec_noisy.values["avg_ear"] == pytest.approx(0.004, abs=1e-6)
    assert math.isnan(vec_noisy.values["ear_p10_to_p90_ratio"])
    # Only 1 valid pose frame -> pitch_std must be NaN rather than fake 0.0
    assert math.isnan(vec_noisy.values["pitch_std"])


def test_no_label_leakage_or_future_leakage_and_live_offline_parity(tmp_path: Path) -> None:
    """Features never depend on labels or future frames, and offline extraction matches live pipeline."""
    frames = [
        _ff(t, ear=0.35 + 0.02 * math.sin(t / 1000.0), mar=0.02 + (0.03 if t % 3000 == 0 else 0.0), pitch=-8.0 + 2.0 * math.cos(t / 1500.0))
        for t in range(0, 30_500, 500)
    ]
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1, window_duration_ms=30_000, window_step_ms=30_000)

    s_alert = _sample(tmp_path, name="a.mp4", label="Alert")
    s_drowsy = _sample(tmp_path, name="b.mp4", label="Drowsy")
    rows_a = extract_windows_from_frame_stream(s_alert, frames, baseline=None, ml_config=cfg)
    rows_d = extract_windows_from_frame_stream(s_drowsy, frames, baseline=None, ml_config=cfg)
    for cfeat in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        assert rows_a[0][cfeat] == pytest.approx(rows_d[0][cfeat], abs=1e-12)

    # Future frame leakage check: appending extreme frames after 30_000 cannot affect window at 30_000
    future_frames = frames + [_ff(t, ear=0.05, mar=0.80, pitch=-40.0) for t in range(30_500, 45_500, 500)]
    rows_future = extract_windows_from_frame_stream(s_alert, future_frames, baseline=None, ml_config=cfg)
    for cfeat in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        assert rows_a[0][cfeat] == pytest.approx(rows_future[0][cfeat], abs=1e-12)

    # Live incremental vs offline extraction parity
    live_pipe = TemporalAnalysisPipeline(baseline=None)
    for f in frames:
        live_res = live_pipe.process(f)
    live_vec = build_feature_vector(
        live_res.window_summary, frames, pipeline=live_pipe, baseline=None, schema_version=FEATURE_SCHEMA_V2_1
    )
    for feat in FEATURE_NAMES_V2_1:
        va = rows_a[0][feat]
        vb = live_vec.values[feat]
        if math.isnan(va):
            assert math.isnan(vb)
        else:
            assert va == pytest.approx(vb, abs=1e-12)
    assert rows_a[0]["label_granularity"] == "video_level_weak_label"

    # Metadata columns including calibration_status and threshold_source are blocked from ML inputs
    df_a = pd.DataFrame(rows_a)
    for leak_col in ("calibration_status", "threshold_source", "rule_classifier_state", "participant_id"):
        with pytest.raises(ValueError, match="Data leakage blocked"):
            prepare_unbaseline_dataset(df_a, feature_names=(leak_col, "avg_ear"))


def _synthetic_uncalibrated_v21_dataframe(seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    specs = [
        ("Alert", "ALERT", 0, 0.36, 0.015, 0.34, 0.39, 0.01, 0.6),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 0.30, 0.030, 0.25, 0.35, 0.03, 1.5),
        ("Drowsy", "HIGHLY_DROWSY", 2, 0.23, 0.055, 0.14, 0.31, 0.08, 3.5),
    ]
    for p_idx in range(1, 13):
        pid = f"{p_idx:02d}"
        for src_lbl, tgt_lbl, tgt_id, ear_mu, ear_sd, p10_mu, p90_mu, mar_sd, pitch_sd in specs:
            code = {"Alert": "0", "Low Vigilant": "5", "Drowsy": "10"}[src_lbl]
            sess = f"{pid}_{code}"
            for w_idx in range(4):
                p10 = float(max(0.05, p10_mu + rng.normal(0.0, 0.005)))
                p90 = float(max(p10 + 0.02, p90_mu + rng.normal(0.0, 0.005)))
                row: dict[str, Any] = {
                    "sample_id": f"uta_rldd_{sess}",
                    "participant_id": pid,
                    "session_id": sess,
                    "dataset_name": "UTA-RLDD",
                    "fold_id": 1,
                    "source_label": src_lbl,
                    "target_label": tgt_lbl,
                    "target_id": tgt_id,
                    "label_granularity": "video_level_weak_label",
                    "window_start_ms": w_idx * 30_000,
                    "window_end_ms": (w_idx + 1) * 30_000,
                    "baseline_calibrated": False,
                    "calibration_status": CALIBRATION_STATUS_UNAVAILABLE,
                    "threshold_source": THRESHOLD_SOURCE_UNAVAILABLE,
                    "rule_classifier_state": tgt_lbl,
                    "rule_classifier_confidence": 0.75,
                    "avg_ear": float(ear_mu + rng.normal(0.0, 0.01)),
                    "left_ear": float(ear_mu + 0.01 + rng.normal(0.0, 0.01)),
                    "right_ear": float(ear_mu - 0.01 + rng.normal(0.0, 0.01)),
                    "ear_std": float(max(0.001, ear_sd + rng.normal(0.0, 0.002))),
                    "ear_iqr": float(max(0.001, ear_sd * 1.1 + rng.normal(0.0, 0.002))),
                    "ear_p10": p10,
                    "ear_p90": p90,
                    "ear_p10_to_p90_ratio": float(p10 / p90),
                    "avg_mar": float(0.02 + tgt_id * 0.04 + abs(rng.normal(0.0, 0.005))),
                    "mar_std": float(max(0.001, mar_sd + rng.normal(0.0, 0.003))),
                    "pitch_std": float(max(0.1, pitch_sd + rng.normal(0.0, 0.2))),
                    "measurement_coverage_ratio": 0.96,
                    "missing_face_percentage": 4.0,
                }
                for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
                    row[bfeat] = float("nan")
                rows.append(row)
    return pd.DataFrame(rows, columns=list(METADATA_COLUMNS_V2_1) + list(FEATURE_NAMES_V2_1))


def test_v21_preprocessing_training_and_predictor_sufficiency(tmp_path: Path) -> None:
    """NaN baseline-dependent features never fail uncalibrated V2.1 training, while predictor enforces guards."""
    df_v21 = _synthetic_uncalibrated_v21_dataframe()
    prepared = prepare_unbaseline_dataset(df_v21, feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2_1)
    assert tuple(prepared.X.columns) == CORE_TEMPORAL_FEATURE_NAMES_V2_1
    assert set(prepared.excluded_features) == set(BASELINE_DEPENDENT_FEATURES_V2_1)
    assert prepared.preprocessing_summary["source_feature_count"] == 26
    assert prepared.preprocessing_summary["selected_feature_count"] == 13
    assert prepared.preprocessing_summary["remaining_nan_count_total"] == 0
    assert "perclos" in prepared.preprocessing_summary["present_excluded_baseline_features"]

    # Training runs cleanly in tmp_path without failing on all-NaN PERCLOS/blinks/nods/yawns
    cfg_v21 = MLConfig(
        feature_schema_version=FEATURE_SCHEMA_V2_1,
        models_dir=tmp_path / "models_v21",
        outputs_dir=tmp_path / "outputs_v21",
        n_cv_splits=5,
        random_state=42,
    )
    cv_res = run_grouped_cv_training(
        features_df=df_v21,
        ml_config=cfg_v21,
        feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2_1,
        report_prefix="test_v21_cv",
    )
    assert cv_res.trained_models["logistic_regression"].bundle.feature_schema_version == "2.1"

    pred = MLPredictor.from_saved_model("logistic_regression", models_dir=cfg_v21.models_dir, ml_config=cfg_v21)
    sample_26 = {name: float(df_v21.iloc[0][name]) for name in FEATURE_NAMES_V2_1}
    # All 13 baseline-dependent values are NaN in sample_26, yet calibration-independent V2.1 predicts cleanly
    assert math.isnan(sample_26["perclos"])
    res_ok = pred.predict_from_feature_dict(sample_26)
    assert res_ok.sufficient_data is True
    assert res_ok.predicted_label in {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"}
    assert res_ok.feature_schema_version == "2.1"

    # Live predict_from_window with uncalibrated pipeline succeeds cleanly on calibration-independent V2.1 model
    live_frames = [
        _ff(t, ear=0.35 + 0.02 * math.sin(t / 1000.0), mar=0.02, pitch=-8.0 + 1.0 * math.cos(t / 1000.0))
        for t in range(0, 30_500, 500)
    ]
    live_pipe = TemporalAnalysisPipeline(baseline=None)
    for f in live_frames:
        live_res = live_pipe.process(f)
    win_pred = pred.predict_from_window(live_res.window_summary, live_frames, pipeline=live_pipe, baseline=None)
    assert win_pred.sufficient_data is True
    assert win_pred.feature_schema_version == "2.1"

    # Low coverage returns UNKNOWN
    low_cov = dict(sample_26)
    low_cov["measurement_coverage_ratio"] = 0.20
    res_low = pred.predict_from_feature_dict(low_cov)
    assert res_low.sufficient_data is False
    assert res_low.predicted_label == "UNKNOWN"

    # Missing calibration-independent signal returns UNKNOWN safely
    missing_std = dict(sample_26)
    missing_std["ear_std"] = float("nan")
    res_nan = pred.predict_from_feature_dict(missing_std)
    assert res_nan.sufficient_data is False
    assert res_nan.predicted_label == "UNKNOWN"
    assert "ear_std" in res_nan.reason

    # Full 26-feature calibrated V2.1 bundle rejects uncalibrated PERCLOS=NaN cleanly
    cal_bundle = ModelArtifactBundle(
        model_name="calibrated_v21",
        estimator=pred.bundle.estimator,
        feature_schema_version=FEATURE_SCHEMA_V2_1,
        feature_names=FEATURE_NAMES_V2_1,
        label_mapping=pred.bundle.label_mapping,
        model_metadata={},
        training_dataset_info={},
        evaluation_metrics={"macro_f1": 0.5},
    )
    cal_pred = MLPredictor(cal_bundle)
    res_uncal_26 = cal_pred.predict_from_feature_dict(sample_26)
    assert res_uncal_26.sufficient_data is False
    assert res_uncal_26.predicted_label == "UNKNOWN"
    assert "calibration" in res_uncal_26.reason.lower()

    # Cross-version rejection with V1.0 and V2.0
    with pytest.raises(FeatureSchemaError, match="mismatch"):
        pred.predict_from_feature_dict({name: 0.3 for name in FEATURE_NAMES})
    with pytest.raises(FeatureSchemaError, match="mismatch"):
        pred.predict_from_feature_dict({name: 0.3 for name in FEATURE_NAMES_V2})
    with pytest.raises(ModelArtifactError, match="Feature schema version mismatch"):
        load_model_bundle("logistic_regression", models_dir=cfg_v21.models_dir, expected_schema_version="2.0")


def test_v21_manifest_extraction_writes_provenance_columns_and_metadata(tmp_path: Path) -> None:
    """Manifest extraction under schema 2.1 records provenance columns, metadata counts, and NaN baseline features."""
    from sleepwatch.config import (
        HEAD_POSE_LANDMARK_INDICES,
        LEFT_EYE_EAR_INDICES,
        MOUTH_HORIZONTAL_INDICES,
        MOUTH_VERTICAL_PAIRS,
        RIGHT_EYE_EAR_INDICES,
    )

    sample = _sample(tmp_path, name="0.mov", label="Alert", pid="01")
    pts = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
    pts[1] = LandmarkPoint(0.50, 0.52, -0.04)
    pts[152] = LandmarkPoint(0.50, 0.72, 0.01)
    for lm_i, (px, py) in zip(
        RIGHT_EYE_EAR_INDICES, [(0.40, 0.42), (0.42, 0.415), (0.44, 0.415), (0.46, 0.42), (0.44, 0.425), (0.42, 0.425)]
    ):
        pts[lm_i] = LandmarkPoint(px, py, 0.0)
    for lm_i, (px, py) in zip(
        LEFT_EYE_EAR_INDICES, [(0.54, 0.42), (0.56, 0.415), (0.58, 0.415), (0.60, 0.42), (0.58, 0.425), (0.56, 0.425)]
    ):
        pts[lm_i] = LandmarkPoint(px, py, 0.0)
    pts[HEAD_POSE_LANDMARK_INDICES[2]] = LandmarkPoint(0.40, 0.42, 0.02)
    pts[HEAD_POSE_LANDMARK_INDICES[3]] = LandmarkPoint(0.60, 0.42, 0.02)
    pts[MOUTH_HORIZONTAL_INDICES[0]] = LandmarkPoint(0.44, 0.60, 0.02)
    pts[MOUTH_HORIZONTAL_INDICES[1]] = LandmarkPoint(0.56, 0.60, 0.02)
    for (u, lo), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        pts[u] = LandmarkPoint(px, 0.595, 0.0)
        pts[lo] = LandmarkPoint(px, 0.605, 0.0)

    class _MockVideo:
        def __init__(self, _p: Path) -> None:
            self._bgr = np.zeros((60, 80, 3), dtype=np.uint8)

        def __enter__(self) -> _MockVideo:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def __iter__(self):
            for idx, ts in enumerate(range(0, 31_000, 100)):
                yield VideoFrame(self._bgr, self._bgr, ts, idx, 80, 60)

    class _MockLandmarker:
        def __init__(self, _cfg: Any) -> None:
            pass

        def __enter__(self) -> _MockLandmarker:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def detect_video(self, _rgb: np.ndarray, ts: int) -> FaceLandmarkerOutput:
            # Slight variation across time for non-degenerate std/p10/p90
            local_pts = list(pts)
            dy = 0.002 if (ts % 400 == 0) else 0.0
            local_pts[RIGHT_EYE_EAR_INDICES[1]] = LandmarkPoint(0.42, 0.415 - dy, 0.0)
            local_pts[LEFT_EYE_EAR_INDICES[1]] = LandmarkPoint(0.56, 0.415 - dy, 0.0)
            return FaceLandmarkerOutput(ts, True, 1, [DetectedFace(landmarks=local_pts, blendshapes={})])

    out_csv = tmp_path / "features_v21.csv"
    df, meta = extract_features_from_manifest(
        manifest=DatasetManifest([sample], verify_paths=True),
        ml_config=MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1, window_duration_ms=30_000, window_step_ms=30_000),
        output_csv=out_csv,
        target_fps=15.0,
        video_factory=lambda p: _MockVideo(p),
        landmarker_factory=lambda c: _MockLandmarker(c),
    )
    assert out_csv.is_file()
    meta_path = out_csv.with_suffix(".metadata.json")
    assert meta_path.is_file()
    assert list(df.columns) == list(METADATA_COLUMNS_V2_1) + list(FEATURE_NAMES_V2_1)
    assert len(df) == 1
    assert df.loc[0, "calibration_status"] == CALIBRATION_STATUS_UNAVAILABLE
    assert df.loc[0, "threshold_source"] == THRESHOLD_SOURCE_UNAVAILABLE
    assert df["perclos"].isna().all()
    assert df["ear_std"].notna().all()

    meta_disk = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_disk["feature_schema_version"] == "2.1"
    assert meta_disk["calibration_status_counts"][CALIBRATION_STATUS_UNAVAILABLE] == 1
    assert meta_disk["threshold_source_counts"][THRESHOLD_SOURCE_UNAVAILABLE] == 1
    assert meta_disk["uncalibrated_participant_count"] == 1
    assert meta_disk["calibrated_participant_count"] == 0


def test_v21_observation_aware_validation_and_explicit_proxy_disable(tmp_path: Path) -> None:
    """Verify V2.1 expected vs unexpected missingness validation and explicit proxy-disable guards."""
    from sleepwatch.ml import validate_v21_dataset

    # 1. API guard blocks enabling proxy when disable_proxy_calibration=True
    sample = _sample(tmp_path, name="0.mov", label="Alert", pid="01")
    with pytest.raises(ValueError, match="explicitly disabled"):
        extract_features_from_manifest(
            manifest=DatasetManifest([sample], verify_paths=True),
            ml_config=MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1),
            proxy_calibration_duration_ms=10_000,
            disable_proxy_calibration=True,
        )

    # 2. Valid observation-aware missing values: empty row + insufficient coverage row + low-sample pitch_std row
    df = _synthetic_uncalibrated_v21_dataframe()
    df_mixed = df.iloc[:6].copy().reset_index(drop=True)

    # Row 0: empty window (coverage=0.0, missing_face=100.0, all physiological NaN) -> EXPECTED, must PASS
    df_mixed.loc[0, "measurement_coverage_ratio"] = 0.0
    df_mixed.loc[0, "missing_face_percentage"] = 100.0
    for col in CORE_TEMPORAL_FEATURE_NAMES_V2_1:
        if col not in {"measurement_coverage_ratio", "missing_face_percentage"}:
            df_mixed.loc[0, col] = float("nan")

    # Row 1: insufficient observation (coverage=0.20 < 1/3, means kept, distributional NaN) -> EXPECTED, must PASS
    df_mixed.loc[1, "measurement_coverage_ratio"] = 0.20
    for col in ("ear_std", "ear_iqr", "ear_p10", "ear_p90", "ear_p10_to_p90_ratio", "mar_std", "pitch_std"):
        df_mixed.loc[1, col] = float("nan")

    # Row 2: sufficient observation, <2 pose frames -> pitch_std NaN -> EXPECTED, must PASS
    df_mixed.loc[2, "pitch_std"] = float("nan")

    # Row 3: sufficient observation, collapsed ear_p90 < 0.01 -> ratio NaN -> EXPECTED, must PASS
    df_mixed.loc[3, "ear_p10"] = 0.004
    df_mixed.loc[3, "ear_p90"] = 0.008
    df_mixed.loc[3, "ear_p10_to_p90_ratio"] = float("nan")

    audit_ok = validate_v21_dataset(
        df_mixed,
        require_uncalibrated_provenance=True,
        min_valid_observation_ms=10_000,
        window_duration_ms=30_000,
    )
    assert audit_ok["errors"] == []
    assert audit_ok["passed"] is True
    assert audit_ok["unexpected_missing_total"] == 0
    assert audit_ok["unexpected_non_nan_total"] == 0
    assert audit_ok["expected_missing_total"] > 0
    assert audit_ok["expected_missing_counts"]["pitch_std"] >= 3
    assert audit_ok["expected_missing_counts"]["ear_p10_to_p90_ratio"] == 3

    # 3. Unexpected NaN inside EAR quartet (ear_std NaN while ear_p10/ear_p90 finite) must FAIL
    df_bad_quartet = df_mixed.copy()
    df_bad_quartet.loc[4, "ear_std"] = float("nan")
    audit_bad_q = validate_v21_dataset(df_bad_quartet, require_uncalibrated_provenance=True)
    assert audit_bad_q["passed"] is False
    assert audit_bad_q["unexpected_missing_counts"]["ear_std"] == 1

    # 4. Unexpected NaN in ratio when ear_p90 >= 0.01 must FAIL
    df_bad_ratio = df_mixed.copy()
    df_bad_ratio.loc[4, "ear_p10_to_p90_ratio"] = float("nan")
    audit_bad_r = validate_v21_dataset(df_bad_ratio, require_uncalibrated_provenance=True)
    assert audit_bad_r["passed"] is False
    assert audit_bad_r["unexpected_missing_counts"]["ear_p10_to_p90_ratio"] == 1

    # 5. Any baseline-dependent non-NaN value or +/-Inf or provenance leak must FAIL
    df_bad_fallback = df_mixed.copy()
    df_bad_fallback.loc[4, "perclos"] = 99.0
    audit_bad_fb = validate_v21_dataset(df_bad_fallback, require_uncalibrated_provenance=True)
    assert audit_bad_fb["passed"] is False
    assert audit_bad_fb["baseline_dependent_non_nan_counts"]["perclos"] == 1

    df_bad_inf = df_mixed.copy()
    df_bad_inf.loc[4, "avg_ear"] = float("inf")
    audit_bad_inf = validate_v21_dataset(df_bad_inf, require_uncalibrated_provenance=True)
    assert audit_bad_inf["passed"] is False
    assert audit_bad_inf["infinity_counts"]["avg_ear"] == 1
