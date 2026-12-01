"""Phase 4.1.3 tests for ML feature schema v2.0, FPS-independent coverage, and compatibility."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sleepwatch.calibration import CalibrationBaseline, CalibrationState, run_calibration_on_stream
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    ML_MODELS_DIR,
    MLConfig,
    TemporalConfig,
)
from sleepwatch.dashboard.monitor_service import discover_available_ml_models
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import (
    APPROVED_FEATURE_SCHEMAS,
    CORE_TEMPORAL_FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES_V2,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMAS_BY_VERSION,
    UNBASELINE_EXCLUDED_FEATURES,
    DatasetManifest,
    FeatureSchemaError,
    MLPredictor,
    ManifestSample,
    ModelArtifactBundle,
    ModelArtifactError,
    ZeroBlinkDurationImputer,
    build_feature_vector,
    extract_features_from_manifest,
    extract_windows_from_frame_stream,
    get_feature_extraction_metadata,
    get_feature_schema_spec,
    load_model_bundle,
    prepare_unbaseline_dataset,
    resolve_feature_names,
    run_grouped_cv_training,
    save_model_bundle,
)
from sleepwatch.ml.feature_builder import METADATA_COLUMNS
from sleepwatch.temporal import TemporalAnalysisPipeline, WindowAnalyzer, WindowSummary
from sleepwatch.video_io import VideoFrame


def _sample(tmp_path: Path, name: str = "clip.mp4") -> ManifestSample:
    vid = tmp_path / name
    vid.write_bytes(b"placeholder")
    return ManifestSample(f"s_{name}", "P01", "P01_0", vid, "Alert", "UTA-RLDD", fold_id=1)


def _baseline(ear: float = 0.38, mar: float = 0.01, pitch: float = -8.0, yaw: float = -2.0, roll: float = 1.0) -> CalibrationBaseline:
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


def _run_fps_stream(fps: int, duration_ms: int = 30_000, missing_after_ms: int | None = None) -> list[FrameFeatures]:
    # Exact grid timestamps (rounded ms step, ending cleanly at duration_ms)
    n_frames = int(round((duration_ms / 1000.0) * fps))
    frames: list[FrameFeatures] = []
    for idx in range(n_frames + 1):
        ts = int(round(idx * (1000.0 / fps)))
        face = missing_after_ms is None or ts <= missing_after_ms
        frames.append(_ff(ts, face=face, ear=0.37 if face else None))
    return frames


def test_fps_independent_measurement_coverage(tmp_path: Path) -> None:
    """Test 1: measurement_coverage_ratio stays FPS-invariant across 10/15/30 FPS streams."""
    sample = _sample(tmp_path)
    base = _baseline()
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    coverages_full: dict[int, float] = {}
    coverages_half: dict[int, float] = {}

    for fps in (10, 15, 30):
        rows_full = extract_windows_from_frame_stream(
            sample=sample,
            frame_features_stream=_run_fps_stream(fps, 30_000),
            baseline=base,
            ml_config=cfg,
        )
        assert len(rows_full) == 1
        assert "valid_measurement_count" not in rows_full[0]
        assert "measurement_coverage_ratio" in rows_full[0]
        coverages_full[fps] = rows_full[0]["measurement_coverage_ratio"]

        rows_half = extract_windows_from_frame_stream(
            sample=sample,
            frame_features_stream=_run_fps_stream(fps, 30_000, missing_after_ms=15_000),
            baseline=base,
            ml_config=cfg,
        )
        assert len(rows_half) == 1
        coverages_half[fps] = rows_half[0]["measurement_coverage_ratio"]

    # Full 30s observed across 10, 15, 30 FPS yields identical 1.0 coverage
    assert all(c == pytest.approx(1.0, abs=1e-4) for c in coverages_full.values())
    # Half-face-detected window yields identical ~0.50 coverage across 10, 15, 30 FPS
    assert all(c == pytest.approx(0.50, abs=0.01) for c in coverages_half.values())


def test_irregular_timestamp_and_gap_burst_handling(tmp_path: Path) -> None:
    """Test 2: Irregular VFR timestamps and frame-drop gaps integrate coverage cleanly without bursts."""
    sample = _sample(tmp_path)
    base = _baseline()
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    # Simulate irregular 16..80ms VFR cadence PLUS a 3,000 ms missing-frame gap [12_000 .. 15_000]
    timestamps = [0]
    t = 0
    step_pattern = [32, 48, 64, 33, 81, 45, 59]
    idx = 0
    while t < 30_000:
        if 11_980 <= t < 12_060:
            t = 15_000  # 3s gap > max_frame_gap_ms (1,000 ms)
            timestamps.append(t)
            continue
        t = min(30_000, t + step_pattern[idx % len(step_pattern)])
        timestamps.append(t)
        idx += 1

    frames = [_ff(ts, ear=0.37) for ts in timestamps]
    rows = extract_windows_from_frame_stream(sample=sample, frame_features_stream=frames, baseline=base, ml_config=cfg)
    assert len(rows) == 1
    row = rows[0]
    # ~27s validly observed out of 30s -> ~0.90 coverage; missing_face_percentage stays 0.0 for tracked intervals
    assert row["measurement_coverage_ratio"] == pytest.approx(27_000.0 / 30_000.0, abs=0.015)
    assert row["missing_face_percentage"] == pytest.approx(0.0, abs=1e-6)

    # Also test _iter_video_frame_features target_fps=15.0 gap-burst fix via mock video_factory
    from sleepwatch.config import HEAD_POSE_LANDMARK_INDICES, LEFT_EYE_EAR_INDICES, MOUTH_HORIZONTAL_INDICES, MOUTH_VERTICAL_PAIRS, RIGHT_EYE_EAR_INDICES

    pts = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
    pts[1] = LandmarkPoint(0.50, 0.52, -0.04)
    pts[152] = LandmarkPoint(0.50, 0.72, 0.01)
    for lm_i, (px, py) in zip(RIGHT_EYE_EAR_INDICES, [(0.40, 0.42), (0.42, 0.408), (0.44, 0.408), (0.46, 0.42), (0.44, 0.432), (0.42, 0.432)]):
        pts[lm_i] = LandmarkPoint(px, py, 0.0)
    for lm_i, (px, py) in zip(LEFT_EYE_EAR_INDICES, [(0.54, 0.42), (0.56, 0.408), (0.58, 0.408), (0.60, 0.42), (0.58, 0.432), (0.56, 0.432)]):
        pts[lm_i] = LandmarkPoint(px, py, 0.0)
    pts[HEAD_POSE_LANDMARK_INDICES[2]] = LandmarkPoint(0.40, 0.42, 0.02)
    pts[HEAD_POSE_LANDMARK_INDICES[3]] = LandmarkPoint(0.60, 0.42, 0.02)
    pts[MOUTH_HORIZONTAL_INDICES[0]] = LandmarkPoint(0.44, 0.60, 0.02)
    pts[MOUTH_HORIZONTAL_INDICES[1]] = LandmarkPoint(0.56, 0.60, 0.02)
    for (u, lo), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        pts[u] = LandmarkPoint(px, 0.595, 0.0)
        pts[lo] = LandmarkPoint(px, 0.605, 0.0)

    gap_ts = list(range(0, 300, 33)) + list(range(3_000, 3_600, 33))
    detected_ts: list[int] = []

    class _GapVideo:
        def __init__(self, _p: Path) -> None:
            self._bgr = np.zeros((60, 80, 3), dtype=np.uint8)

        def __enter__(self) -> _GapVideo:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def __iter__(self):
            for i, ts in enumerate(gap_ts):
                yield VideoFrame(self._bgr, self._bgr, ts, i, 80, 60)

    class _CountingLandmarker:
        def __init__(self, _cfg: Any) -> None:
            pass

        def __enter__(self) -> _CountingLandmarker:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def detect_video(self, _rgb: np.ndarray, ts: int) -> FaceLandmarkerOutput:
            detected_ts.append(ts)
            return FaceLandmarkerOutput(ts, True, 1, [DetectedFace(landmarks=pts, blendshapes={})])

    extract_features_from_manifest(
        manifest=DatasetManifest([sample], verify_paths=True),
        ml_config=cfg,
        target_fps=15.0,
        video_factory=lambda p: _GapVideo(p),
        landmarker_factory=lambda c: _CountingLandmarker(c),
    )
    post_gap_ts = [t for t in detected_ts if t >= 3_000]
    assert len(post_gap_ts) >= 2
    post_gap_dts = np.diff(post_gap_ts)
    # Without the gap-burst fix, post-gap frames burst through every 33ms; with fix, spacing stays ~66ms
    assert np.all(post_gap_dts >= 60), f"Gap burst detected in downsampled timestamps: {post_gap_ts}"


def test_empty_and_insufficient_measurement_windows_v2() -> None:
    """Test 3: Empty and unobserved windows yield coverage=0.0 and NaN behavioral features (never drowsiness)."""
    cfg = TemporalConfig(window_duration_ms=30_000, min_valid_observation_ms=10_000)
    base = _baseline()
    pipe = TemporalAnalysisPipeline(baseline=base, config=cfg)

    # Window filled exclusively with missing-face observations
    history = [_ff(t, face=False) for t in range(0, 30_500, 500)]
    for f in history:
        res = pipe.process(f)

    vec = build_feature_vector(
        summary=res.window_summary,
        frame_history=history,
        pipeline=pipe,
        baseline=base,
        schema_version=FEATURE_SCHEMA_V2,
    )
    assert vec.feature_names == FEATURE_NAMES_V2
    assert vec.values["measurement_coverage_ratio"] == pytest.approx(0.0)
    assert vec.values["missing_face_percentage"] == pytest.approx(100.0)

    # Every behavioral/physiological feature MUST be NaN (never 0.0 drowsiness or 0 blinks)
    for col in FEATURE_NAMES_V2:
        if col in {"measurement_coverage_ratio", "missing_face_percentage"}:
            continue
        assert math.isnan(vec.values[col]), f"Expected NaN for unobserved feature {col}, got {vec.values[col]}"

    # Partial <10s window leaves perclos & event rates as NaN while reporting accurate partial coverage
    pipe_short = TemporalAnalysisPipeline(baseline=base, config=cfg)
    short_frames = [_ff(t, ear=0.37) for t in range(0, 5_500, 500)]
    for f in short_frames:
        short_res = pipe_short.process(f)
    vec_short = build_feature_vector(
        short_res.window_summary,
        short_frames,
        pipeline=pipe_short,
        baseline=base,
        schema_version=FEATURE_SCHEMA_V2,
    )
    assert vec_short.values["measurement_coverage_ratio"] == pytest.approx(5_000.0 / 30_000.0, abs=1e-4)
    assert math.isnan(vec_short.values["perclos"])
    assert math.isnan(vec_short.values["blink_rate_per_min"])
    assert math.isnan(vec_short.values["possible_yawn_rate_per_min"])
    assert math.isnan(vec_short.values["head_nod_rate_per_min"])


def test_duplicate_frame_prevention(tmp_path: Path) -> None:
    """Test 4: Duplicate-timestamp frames are safely deduplicated across stream, vector, and calibration."""
    sample = _sample(tmp_path)
    base = _baseline()
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    clean_frames = [_ff(t, ear=0.36) for t in range(0, 30_500, 500)]
    dup_frames: list[FrameFeatures] = []
    for f in clean_frames:
        dup_frames.append(f)
        if f.timestamp_ms in (2_000, 10_000, 20_000, 30_000):
            # Inject duplicate timestamp frames (must NOT crash TemporalTracker or inflate counts)
            dup_frames.append(_ff(f.timestamp_ms, ear=0.10))

    rows_clean = extract_windows_from_frame_stream(sample, clean_frames, baseline=base, ml_config=cfg)
    rows_dup = extract_windows_from_frame_stream(sample, dup_frames, baseline=base, ml_config=cfg)
    assert len(rows_clean) == len(rows_dup) == 1
    for feat in FEATURE_NAMES_V2:
        v1 = rows_clean[0][feat]
        v2 = rows_dup[0][feat]
        if math.isnan(v1):
            assert math.isnan(v2)
        else:
            assert v1 == pytest.approx(v2, abs=1e-12)

    # Also verify duplicate frames inside direct build_feature_vector & calibration stream
    cal_dup = run_calibration_on_stream(dup_frames, target_duration_sec=10.0, min_samples=15, max_timestamp_ms=10_000)
    cal_clean = run_calibration_on_stream(clean_frames, target_duration_sec=10.0, min_samples=15, max_timestamp_ms=10_000)
    assert cal_dup.accepted_count == cal_clean.accepted_count
    assert cal_dup.baseline is not None and cal_clean.baseline is not None
    assert cal_dup.baseline.ear == cal_clean.baseline.ear


def test_missing_baseline_behavior_and_unbaseline_separation(tmp_path: Path) -> None:
    """Test 5: Missing or rejected baseline preserves NaN relative_* features without zero substitution."""
    sample = _sample(tmp_path)
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    # Case A: Explicitly uncalibrated stream
    frames = [_ff(t, ear=0.35, mar=0.02, pitch=-8.0, yaw=1.0, roll=-1.0) for t in range(0, 31_000, 500)]
    rows = extract_windows_from_frame_stream(sample, frames, baseline=None, ml_config=cfg)
    assert len(rows) == 1
    assert rows[0]["baseline_calibrated"] is False
    for rel_col in UNBASELINE_EXCLUDED_FEATURES:
        assert math.isnan(rows[0][rel_col])
    assert rows[0]["avg_ear"] == pytest.approx(0.35)
    assert rows[0]["measurement_coverage_ratio"] == pytest.approx(1.0)

    # Case B: Opening-segment proxy rejected (eyes closed in opening 10s, open afterward) stays NaN
    closed_opening = [_ff(t, ear=0.14) for t in range(0, 10_250, 250)]
    open_after = [_ff(t, ear=0.36) for t in range(10_250, 42_000, 250)]
    proxy_meta: dict[str, Any] = {}
    rows_rejected = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=closed_opening + open_after,
        baseline=None,
        ml_config=cfg,
        proxy_calibration_duration_ms=10_000,
        calibration_result_out=proxy_meta,
    )
    assert proxy_meta["state"] == CalibrationState.REJECTED.value
    assert len(rows_rejected) == 1
    assert rows_rejected[0]["baseline_calibrated"] is False
    for rel_col in UNBASELINE_EXCLUDED_FEATURES:
        assert math.isnan(rows_rejected[0][rel_col])


def test_baseline_dependent_feature_handling_and_formulas(tmp_path: Path) -> None:
    """Test 6: Accepted baseline populates relative_* accurately while core v2 schema excludes them."""
    assert set(CORE_TEMPORAL_FEATURE_NAMES_V2).isdisjoint(set(UNBASELINE_EXCLUDED_FEATURES))
    assert set(CORE_TEMPORAL_FEATURE_NAMES_V2).isdisjoint(set(METADATA_COLUMNS))
    assert len(CORE_TEMPORAL_FEATURE_NAMES_V2) == 14
    assert len(FEATURE_NAMES_V2) == 19

    sample = _sample(tmp_path)
    base = _baseline(ear=0.40, mar=0.01, pitch=-10.0, yaw=2.0, roll=-1.0)
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    frames = [
        _ff(t, ear=0.32, mar=0.05, pitch=-16.0, yaw=5.0, roll=-3.0)
        for t in range(0, 30_500, 500)
    ]
    rows = extract_windows_from_frame_stream(sample, frames, baseline=base, ml_config=cfg)
    assert len(rows) == 1
    r = rows[0]
    assert r["baseline_calibrated"] is True
    assert r["relative_ear_to_baseline"] == pytest.approx(0.32 / 0.40, abs=1e-6)
    assert r["relative_mar_to_baseline"] == pytest.approx(0.05 - 0.01, abs=1e-6)
    assert r["relative_pitch_deg"] == pytest.approx(-16.0 - (-10.0), abs=1e-6)
    assert r["relative_yaw_deg"] == pytest.approx(5.0 - 2.0, abs=1e-6)
    assert r["relative_roll_deg"] == pytest.approx(-3.0 - (-1.0), abs=1e-6)


def test_feature_order_consistency_and_schema_specs(tmp_path: Path) -> None:
    """Test 7: Canonical feature order matches across vector, array, extraction metadata, and specs."""
    assert len(FEATURE_NAMES) == 22
    assert len(CORE_TEMPORAL_FEATURE_NAMES) == 17
    assert resolve_feature_names(FEATURE_SCHEMA_V1, include_baseline_features=True) == FEATURE_NAMES
    assert resolve_feature_names(FEATURE_SCHEMA_V1, include_baseline_features=False) == CORE_TEMPORAL_FEATURE_NAMES
    assert resolve_feature_names(FEATURE_SCHEMA_V2, include_baseline_features=True) == FEATURE_NAMES_V2
    assert resolve_feature_names(FEATURE_SCHEMA_V2, include_baseline_features=False) == CORE_TEMPORAL_FEATURE_NAMES_V2

    spec = get_feature_schema_spec(FEATURE_SCHEMA_V2)
    assert spec["schema_version"] == "2.0"
    assert spec["feature_count_full"] == 19
    assert spec["feature_count_core"] == 14
    assert spec["full_feature_names"] == list(FEATURE_NAMES_V2)
    assert spec["core_feature_names"] == list(CORE_TEMPORAL_FEATURE_NAMES_V2)
    assert "valid_measurement_count" in spec["removed_from_v1"]

    meta_v2 = get_feature_extraction_metadata(
        ml_config=MLConfig(feature_schema_version=FEATURE_SCHEMA_V2),
        target_fps=15.0,
    )
    assert meta_v2["feature_schema_version"] == "2.0"
    assert meta_v2["feature_names"] == list(FEATURE_NAMES_V2)
    assert meta_v2["feature_count"] == 19
    assert meta_v2["target_fps"] == 15.0
    assert meta_v2["sampling_policy"]["recommended_target_fps"] == 15.0

    # Array ordering matches exact tuple order
    base = _baseline()
    pipe = TemporalAnalysisPipeline(baseline=base)
    frames = [_ff(t, ear=0.36, left_ear=0.38, right_ear=0.34) for t in range(0, 30_500, 500)]
    for f in frames:
        res = pipe.process(f)
    vec = build_feature_vector(res.window_summary, frames, pipeline=pipe, baseline=base, schema_version=FEATURE_SCHEMA_V2)
    assert vec.feature_names == FEATURE_NAMES_V2
    assert tuple(vec.values.keys()) == FEATURE_NAMES_V2
    arr = vec.to_ordered_array()
    assert arr.shape == (19,)
    np.testing.assert_allclose(
        arr,
        np.array([vec.values[name] for name in FEATURE_NAMES_V2], dtype=np.float64),
        equal_nan=True,
    )


def _synthetic_v2_dataframe(seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    class_specs = [
        ("Alert", "ALERT", 0, 5, 0.37, 3.0, 0.02),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 5, 0.30, 20.0, 0.10),
        ("Drowsy", "HIGHLY_DROWSY", 2, 5, 0.22, 42.0, 0.24),
    ]
    for p_idx in range(1, 13):
        pid = f"{p_idx:02d}"
        for src_lbl, tgt_lbl, tgt_id, n_win, ear_mu, perclos_mu, mar_mu in class_specs:
            src_code = {"Alert": "0", "Low Vigilant": "5", "Drowsy": "10"}[src_lbl]
            sess = f"{pid}_{src_code}"
            for w_idx in range(n_win):
                has_blink = w_idx % 2 == 1
                blink_rate = float(4.0 + tgt_id * 2.0) if has_blink else 0.0
                blink_dur = float(150.0 + tgt_id * 80.0 + rng.normal(0.0, 8.0)) if has_blink else float("nan")
                rows.append(
                    {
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
                        "rule_classifier_state": tgt_lbl,
                        "rule_classifier_confidence": 0.75,
                        "avg_ear": float(ear_mu + rng.normal(0.0, 0.01)),
                        "left_ear": float(ear_mu + 0.01 + rng.normal(0.0, 0.01)),
                        "right_ear": float(ear_mu - 0.01 + rng.normal(0.0, 0.01)),
                        "relative_ear_to_baseline": float("nan"),
                        "perclos": float(np.clip(perclos_mu + rng.normal(0.0, 3.0), 0.0, 100.0)),
                        "blink_rate_per_min": blink_rate,
                        "avg_blink_duration_ms": blink_dur,
                        "prolonged_closure_count": int(tgt_id),
                        "max_eye_closure_duration_ms": float(140.0 + tgt_id * 500.0),
                        "avg_mar": float(max(0.0, mar_mu + rng.normal(0.0, 0.01))),
                        "relative_mar_to_baseline": float("nan"),
                        "possible_yawn_rate_per_min": float(tgt_id),
                        "relative_pitch_deg": float("nan"),
                        "relative_yaw_deg": float("nan"),
                        "relative_roll_deg": float("nan"),
                        "head_nod_rate_per_min": float(tgt_id * 1.5),
                        "active_head_down_ms": float(tgt_id * 600.0),
                        "measurement_coverage_ratio": 0.95,
                        "missing_face_percentage": 5.0,
                    }
                )
    return pd.DataFrame(rows)


def test_schema_version_compatibility_and_inference_guards(tmp_path: Path) -> None:
    """Test 8: Existing v1.0 models remain compatible while v2.0 models validate and block cross-version mismatches."""
    # 1. Existing Phase 4 v1.0 models remain discoverable and unchanged
    discovered = discover_available_ml_models(ML_MODELS_DIR)
    assert "logistic_regression" in discovered and "random_forest" in discovered
    v1_pred = MLPredictor.from_saved_model("logistic_regression", models_dir=ML_MODELS_DIR)
    assert v1_pred.bundle.feature_schema_version == "1.0"
    assert v1_pred.bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES

    # 2. Train synthetic v2.0 models (in tmp_path) cleanly with ZeroBlinkDurationImputer on blink_rate_per_min
    df_v2 = _synthetic_v2_dataframe()
    prepared_v2 = prepare_unbaseline_dataset(df_v2, feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2)
    assert prepared_v2.preprocessing_summary["source_feature_count"] == 19
    assert prepared_v2.preprocessing_summary["selected_feature_count"] == 14
    assert prepared_v2.preprocessing_summary["remaining_nan_count_total"] == 0

    cfg_v2 = MLConfig(
        feature_schema_version=FEATURE_SCHEMA_V2,
        models_dir=tmp_path / "models_v2",
        outputs_dir=tmp_path / "outputs_v2",
        n_cv_splits=5,
        random_state=42,
    )
    cv_res = run_grouped_cv_training(
        features_df=df_v2,
        ml_config=cfg_v2,
        feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2,
        report_prefix="test_v2_cv",
    )
    assert cv_res.trained_models["logistic_regression"].bundle.feature_schema_version == "2.0"

    # Load v2 model with v2 config -> works, and accepts 19-feature v2 live dict with zero blinks (avg_blink_duration_ms=NaN)
    v2_pred = MLPredictor.from_saved_model("logistic_regression", models_dir=cfg_v2.models_dir, ml_config=cfg_v2)
    sample_19 = {name: float(df_v2.iloc[0][name]) for name in FEATURE_NAMES_V2}
    res_ok = v2_pred.predict_from_feature_dict(sample_19)
    assert res_ok.sufficient_data is True
    assert res_ok.feature_schema_version == "2.0"

    # Cross-version mismatch checks:
    # a) Passing v1.0 22-feature dict into v2.0 predictor raises FeatureSchemaError
    sample_22 = {name: 0.3 for name in FEATURE_NAMES}
    with pytest.raises(FeatureSchemaError, match="mismatch"):
        v2_pred.predict_from_feature_dict(sample_22)

    # b) Passing v2.0 19-feature dict into v1.0 predictor raises FeatureSchemaError
    with pytest.raises(FeatureSchemaError, match="mismatch"):
        v1_pred.predict_from_feature_dict(sample_19)

    # c) Loading v2.0 model while expecting v1.0 raises ModelArtifactError
    with pytest.raises(ModelArtifactError, match="Feature schema version mismatch"):
        load_model_bundle("logistic_regression", models_dir=cfg_v2.models_dir, expected_schema_version="1.0")

    # d) Saving mismatched v1.0 feature names under v2.0 version fails cleanly
    with pytest.raises(ModelArtifactError, match="approved schema for version '2.0'"):
        save_model_bundle(
            ModelArtifactBundle(
                model_name="bad_mix",
                estimator=v2_pred.bundle.estimator,
                feature_schema_version="2.0",
                feature_names=CORE_TEMPORAL_FEATURE_NAMES,
                label_mapping=v2_pred.bundle.label_mapping,
                model_metadata={},
                training_dataset_info={},
                evaluation_metrics={"macro_f1": 0.5},
            ),
            models_dir=tmp_path / "models_bad",
        )

    # e) Insufficient coverage in v2.0 returns UNKNOWN (no false drowsiness prediction)
    low_cov = dict(sample_19)
    low_cov["measurement_coverage_ratio"] = 0.20
    low_res = v2_pred.predict_from_feature_dict(low_cov)
    assert low_res.sufficient_data is False
    assert low_res.predicted_label == "UNKNOWN"


def test_offline_and_live_v2_feature_consistency(tmp_path: Path) -> None:
    """Test 9: Offline manifest extraction and step-by-step live pipeline produce identical v2.0 vectors."""
    sample = _sample(tmp_path)
    base = _baseline(ear=0.40, mar=0.01, pitch=0.0, yaw=0.0, roll=0.0)
    ml_cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    # Stream with asymmetric left/right EAR, 1 blink (200ms), 1 yawn (2000ms), and 1 head nod (1000ms)
    timestamps = sorted(set(list(range(0, 30_500, 500)) + [5_200]))
    frames: list[FrameFeatures] = []
    for ts in timestamps:
        le = 0.14 if ts == 5_000 else 0.41
        re = 0.14 if ts == 5_000 else 0.35  # deliberate asymmetry: |L - R| = 0.06
        mar = 0.42 if 10_000 <= ts <= 11_500 else 0.02
        pitch = -18.0 if 20_000 <= ts < 21_000 else 0.0
        frames.append(_ff(ts, left_ear=le, right_ear=re, mar=mar, pitch=pitch))

    # Offline extraction
    offline_rows = extract_windows_from_frame_stream(sample, frames, baseline=base, ml_config=ml_cfg)
    assert len(offline_rows) == 1
    off_row = offline_rows[0]

    # Live incremental pipeline + build_feature_vector
    live_pipe = TemporalAnalysisPipeline(baseline=base)
    for f in frames:
        live_res = live_pipe.process(f)
    live_vec = build_feature_vector(
        summary=live_res.window_summary,
        frame_history=frames,
        pipeline=live_pipe,
        baseline=base,
        schema_version=FEATURE_SCHEMA_V2,
    )

    # Exact parity across all 19 features + asymmetry preservation
    assert off_row["left_ear"] > off_row["right_ear"] + 0.05
    for feat in FEATURE_NAMES_V2:
        assert off_row[feat] == pytest.approx(live_vec.values[feat], abs=1e-12)


def test_v2_features_strictly_respect_window_boundaries(tmp_path: Path) -> None:
    """Test 10: Boundary-crossing episodes in v2.0 remain clipped to [window_start, window_end] without double-counting."""
    sample = _sample(tmp_path)
    base = _baseline(ear=0.40, pitch=0.0)
    cfg = MLConfig(feature_schema_version=FEATURE_SCHEMA_V2, window_duration_ms=30_000, window_step_ms=30_000)

    # 90s continuous closure & head-down [10_000 .. 100_000), plus 1 boundary-ending nod at 30_000 earlier? Keep simple & clean:
    frames = [
        _ff(
            t,
            ear=(0.14 if 10_000 <= t < 100_000 else 0.38),
            pitch=(-18.0 if 10_000 <= t < 100_000 else 0.0),
        )
        for t in range(0, 120_500, 500)
    ]
    rows = extract_windows_from_frame_stream(sample, frames, baseline=base, ml_config=cfg)
    assert len(rows) == 4
    expected_ms = [20_000.0, 30_000.0, 30_000.0, 10_000.0]
    for idx, row in enumerate(rows):
        assert 0.0 <= row["measurement_coverage_ratio"] <= 1.0
        assert 0.0 <= row["perclos"] <= 100.0
        assert 0.0 <= row["max_eye_closure_duration_ms"] <= 30_000.0
        assert 0.0 <= row["active_head_down_ms"] <= 30_000.0
        assert row["max_eye_closure_duration_ms"] == pytest.approx(expected_ms[idx])

    assert sum(r["max_eye_closure_duration_ms"] for r in rows) == pytest.approx(90_000.0)
    assert sum(r["prolonged_closure_count"] for r in rows) == 1
    assert rows[-1]["prolonged_closure_count"] == 1
