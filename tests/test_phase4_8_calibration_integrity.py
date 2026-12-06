"""Phase 4.1.8 regression tests for calibration state integrity, progress, diagnostics, and semantic parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from sleepwatch.calibration import (
    CalibrationProgress,
    CalibrationState,
    NeutralCalibrator,
)
from sleepwatch.config import (
    DEFAULT_CALIBRATION_DURATION_SEC,
    CalibrationQualityConfig,
    MLConfig,
)
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import (
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_V2_1,
    ManifestSample,
    MLPredictor,
    ModelArtifactBundle,
    build_feature_vector,
    extract_windows_from_frame_stream,
    get_label_mapping_metadata,
)
from sleepwatch.temporal import TemporalAnalysisPipeline


def _ff(
    ts: int,
    *,
    ear: float = 0.36,
    mar: float = 0.015,
    pitch: float = -8.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    face: bool = True,
) -> FrameFeatures:
    if not face:
        return FrameFeatures(ts, False, None, None, None, None, None, None, None)
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=True,
        left_ear=ear,
        right_ear=ear,
        average_ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )


# ---------------------------------------------------------------------------
# Phase F guard — calibration thresholds must remain unmodified
# ---------------------------------------------------------------------------


def test_calibration_thresholds_remain_unmodified_in_phase48() -> None:
    q = CalibrationQualityConfig()
    assert DEFAULT_CALIBRATION_DURATION_SEC == 6.0
    assert q.min_ear == pytest.approx(0.18)
    assert q.max_ear_std == pytest.approx(0.06)
    assert q.max_ear_iqr == pytest.approx(0.08)
    assert q.ear_outlier_min_band == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Phase B — Rejected-frame reference contamination & recovery
# ---------------------------------------------------------------------------


def test_rejected_closed_eye_and_partial_reopen_do_not_corrupt_accepted_reference() -> None:
    """Rejected closed eyes never overwrite accepted EAR anchor; clean recovery accepts immediately while half-open blocks."""
    cal = NeutralCalibrator(target_duration_sec=5.0, min_samples=3, min_duration_sec=0.5)
    cal.start(0)

    # Frame 0ms: valid neutral baseline (0.36) -> accepted
    assert cal.add_sample(_ff(0, ear=0.36)) is True
    # Frame 100ms: blink onset (0.24, delta=-0.12 > 0.08) -> rejected
    assert cal.add_sample(_ff(100, ear=0.24)) is False
    # Frame 200ms: deep closed eye (0.12 < 0.18) -> rejected
    assert cal.add_sample(_ff(200, ear=0.12)) is False
    # Frame 300ms: partial reopening (0.19 >= 0.18, delta from 0.12 = 0.07 <= 0.08,
    # YET delta from true accepted anchor 0.36 = 0.17 > 0.08!) -> must stay REJECTED
    assert cal.add_sample(_ff(300, ear=0.19)) is False
    # Frame 400ms: full recovery back to 0.36 (delta from anchor 0.36 = 0.0) -> must ACCEPT cleanly
    assert cal.add_sample(_ff(400, ear=0.36)) is True
    assert cal.accepted_count == 2
    assert cal.rejected_count == 3


def test_rejected_pose_jump_cannot_smuggle_further_pose_drift() -> None:
    """A rejected pose jump must never serve as stepping stone for another drifted frame."""
    cal = NeutralCalibrator(
        target_duration_sec=5.0,
        min_samples=3,
        quality_config=CalibrationQualityConfig(max_pose_delta_deg=8.0),
    )
    cal.start(0)

    assert cal.add_sample(_ff(0, yaw=0.0)) is True
    # Jump +11 deg -> rejected; anchor stays 0.0 deg
    assert cal.add_sample(_ff(100, yaw=11.0)) is False
    # Jump to +17 deg (only +6 deg from rejected 11.0, YET +17 deg from anchor 0.0!) -> MUST BE REJECTED
    assert cal.add_sample(_ff(200, yaw=17.0)) is False
    assert cal.accepted_count == 1
    assert cal.rejected_count == 2


def test_recovery_after_consecutive_mixed_invalid_and_missing_frames() -> None:
    """Multiple consecutive missing/incomplete/NaN/open-mouth rejections recover cleanly on neutral return."""
    cal = NeutralCalibrator(target_duration_sec=5.0, min_samples=4, min_duration_sec=0.5)
    cal.start(0)

    assert cal.add_sample(_ff(0, ear=0.35, mar=0.01)) is True
    assert cal.add_sample(_ff(100, face=False)) is False
    assert cal.add_sample(FrameFeatures(200, True, 0.35, 0.35, 0.35, None, -8.0, 0.0, 0.0)) is False
    assert cal.add_sample(_ff(300, ear=float("nan"))) is False
    assert cal.add_sample(_ff(350, mar=0.28)) is False  # open mouth rejected
    # Valid recovery within 500ms of t=0ms -> accepted anchor (0.35, 0.01) preserved!
    assert cal.add_sample(_ff(400, ear=0.35, mar=0.01)) is True
    assert cal.add_sample(_ff(800, ear=0.35, mar=0.01)) is True
    assert cal.add_sample(_ff(1200, ear=0.35, mar=0.01)) is True

    res = cal.evaluate()
    assert res.state == CalibrationState.ACCEPTED
    assert res.baseline is not None
    assert res.baseline.ear == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# Phase C — Multi-dimensional calibration progress semantics & timestamp safety
# ---------------------------------------------------------------------------


def test_progress_distinguishes_burst_samples_elapsed_time_pause_and_quality_failure() -> None:
    """progress_ratio & progress_status must never reach 1.0 on 1s bursts or conflate progress with acceptance."""
    cal = NeutralCalibrator(target_duration_sec=10.0, min_duration_sec=4.0, min_samples=20)
    p0: CalibrationProgress = cal.progress_status()
    assert p0.state == CalibrationState.NOT_STARTED
    assert p0.overall_progress_ratio == 0.0
    assert p0.can_evaluate is False
    assert p0.quality_passed is None

    cal.start(0)
    # 20 valid frames in 0.76s burst -> sample_progress=1.0, yet time_progress=0.076 -> overall=0.076 & cannot evaluate!
    for i in range(20):
        assert cal.add_sample(_ff(i * 40)) is True

    p_burst = cal.progress_status()
    assert p_burst.sample_progress_ratio == pytest.approx(1.0)
    assert p_burst.time_progress_ratio == pytest.approx(0.076, abs=1e-4)
    assert p_burst.overall_progress_ratio == pytest.approx(0.076, abs=1e-4)
    assert cal.progress_ratio() == pytest.approx(0.076, abs=1e-4)
    assert p_burst.meets_min_samples is True
    assert p_burst.meets_min_duration is False
    assert p_burst.can_evaluate is False
    assert p_burst.quality_passed is None

    # Sampling pauses until t=5000ms -> elapsed/time progress advances when polled, samples unchanged
    p_pause = cal.progress_status(current_timestamp_ms=5000)
    assert p_pause.time_progress_ratio == pytest.approx(0.5)
    assert p_pause.meets_min_duration is True
    assert p_pause.can_evaluate is True
    assert p_pause.overall_progress_ratio == pytest.approx(0.5)

    # Complete target duration (10.0s) with unstable slow pose drift so quality FAILS despite 100% progress
    cal_bad = NeutralCalibrator(
        target_duration_sec=10.0,
        min_duration_sec=4.0,
        min_samples=10,
        quality_config=CalibrationQualityConfig(max_pose_std_deg=3.0),
    )
    cal_bad.start(0)
    for idx in range(11):
        yaw = -15.0 if idx % 2 == 0 else 15.0
        cal_bad.add_sample(_ff(idx * 1000, yaw=yaw))  # 1000ms apart (>500ms gap) -> accepted per frame
    p_ready = cal_bad.progress_status()
    assert p_ready.overall_progress_ratio == pytest.approx(1.0)
    assert p_ready.can_evaluate is True
    assert p_ready.quality_passed is None  # Still unverified until evaluate()!

    res = cal_bad.evaluate()
    assert res.state == CalibrationState.REJECTED
    p_after = cal_bad.progress_status()
    assert p_after.state == CalibrationState.REJECTED
    assert p_after.quality_passed is False


def test_duplicate_negative_and_out_of_order_timestamps_rejected_cleanly() -> None:
    """Duplicate or backwards timestamps never inflate accepted_count or rewind elapsed_seconds."""
    cal = NeutralCalibrator(target_duration_sec=5.0, min_duration_sec=2.0, min_samples=3)
    cal.start(1000)

    assert cal.add_sample(_ff(1000)) is True
    assert cal.add_sample(_ff(1000)) is False  # exact duplicate
    assert cal.add_sample(_ff(900)) is False  # backwards < start
    assert cal.add_sample(_ff(3500)) is True
    assert cal.add_sample(_ff(2000)) is False  # backwards < latest (3500)
    assert cal.add_sample(_ff(-100)) is False  # negative timestamp
    assert cal.accepted_count == 2
    assert cal.elapsed_seconds() == pytest.approx(2.5)
    assert cal.rejection_counts["Duplicate or non-increasing timestamp"] == 1
    assert cal.rejection_counts["Invalid or non-monotonic timestamp"] == 3


# ---------------------------------------------------------------------------
# Phase D — Independent rejection diagnostics (including max_pose_iqr_deg)
# ---------------------------------------------------------------------------


def test_pose_iqr_and_stability_rejection_diagnostics_are_independently_identifiable() -> None:
    """Verify pose IQR rejection appears explicitly in both reason string and quality_metrics['failed_checks']."""
    # Construct bimodal yaw values that pass max_pose_std_deg (~7.5 deg <= 8.0) yet FAIL max_pose_iqr_deg (~15.0 > 10.0)
    cal = NeutralCalibrator(
        target_duration_sec=6.0,
        min_duration_sec=2.0,
        min_samples=10,
        quality_config=CalibrationQualityConfig(
            max_pose_std_deg=9.0,
            max_pose_iqr_deg=10.0,
            max_ear_std=0.06,
            max_ear_iqr=0.08,
        ),
    )
    cal.start(0)
    yaws = [-8.0] * 6 + [8.0] * 6  # std=8.0 (<=9.0), IQR=16.0 (>10.0), >500ms apart so no delta reject
    for idx, yv in enumerate(yaws):
        assert cal.add_sample(_ff(idx * 600, yaw=yv)) is True

    res = cal.evaluate()
    assert res.state == CalibrationState.REJECTED
    assert "max_pose_iqr_deg" in res.quality_metrics["failed_checks"]
    assert "max_pose_std_deg" not in res.quality_metrics["failed_checks"]
    assert "pose iqr=" in res.reason
    assert res.quality_metrics["max_pose_iqr_deg"] == pytest.approx(16.0)

    # Coverage / min_acceptance_ratio failure records failed_checks cleanly
    cal_cov = NeutralCalibrator(
        target_duration_sec=5.0,
        min_duration_sec=1.0,
        min_samples=4,
        quality_config=CalibrationQualityConfig(min_acceptance_ratio=0.5),
    )
    cal_cov.start(0)
    for i in range(4):
        cal_cov.add_sample(_ff(i * 600))
    for i in range(4, 16):
        cal_cov.add_sample(_ff(i * 600, face=False))
    res_cov = cal_cov.evaluate()
    assert res_cov.state == CalibrationState.INSUFFICIENT_DATA
    assert "min_acceptance_ratio" in res_cov.quality_metrics["failed_checks"]
    assert "face_coverage" in res_cov.quality_metrics["failed_checks"]


# ---------------------------------------------------------------------------
# Phase E — Live vs Offline Feature Semantic Parity (Yaw/Roll Signed vs Abs)
# ---------------------------------------------------------------------------


def test_yaw_roll_signed_parity_and_symmetric_oscillation_contract(tmp_path: Path) -> None:
    """Confirm live MLPredictor and offline extraction agree identically on signed relative yaw/roll and symmetric cancellation."""
    base_cal = NeutralCalibrator(target_duration_sec=5.0, min_duration_sec=1.0, min_samples=4)
    base_cal.start(0)
    for i in range(5):
        base_cal.add_sample(_ff(i * 600, ear=0.38, mar=0.01, pitch=-10.0, yaw=2.0, roll=-1.0))
    baseline = base_cal.build_baseline()

    # Negative and asymmetric pose stream: yaw=2-6=-4, roll=-1+4=+3 => relative_yaw=-6, relative_roll=+4
    frames_asym = [
        _ff(t, ear=0.35, mar=0.02, pitch=-14.0, yaw=-4.0, roll=3.0)
        for t in range(0, 30_500, 500)
    ]

    # Symmetric +/-15 deg oscillation around baseline (yaw=2+-15, roll=-1+-15):
    # Signed relative_yaw_deg/relative_roll_deg cancel to 0.0, while WindowSummary.mean_abs_* == 15.0
    frames_sym = [
        _ff(
            t,
            ear=0.35,
            mar=0.02,
            pitch=-10.0,
            yaw=2.0 + (15.0 if idx % 2 == 0 else -15.0),
            roll=-1.0 + (-15.0 if idx % 2 == 0 else 15.0),
        )
        for idx, t in enumerate(range(0, 30_500, 500))
    ]
    # Remove boundary duplicate count asymmetry so equal half counts exist inside (0, 30000]
    assert sum(1 for f in frames_sym if 0 < f.timestamp_ms <= 30_000) == 60

    for schema in (FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V2_1):
        vid = tmp_path / f"v_{schema}.mp4"
        vid.write_bytes(b"placeholder")
        sample = ManifestSample("s1", "P01", "P01_0", vid, "Alert", "UTA-RLDD", fold_id=1)

        # 1. Negative/asymmetric parity: offline vs live build_feature_vector
        offline_asym = extract_windows_from_frame_stream(
            sample=sample,
            frame_features_stream=frames_asym,
            baseline=baseline,
            ml_config=MLConfig(feature_schema_version=schema, window_duration_ms=30_000, window_step_ms=30_000),
        )
        pipe = TemporalAnalysisPipeline(baseline=baseline)
        for f in frames_asym:
            res_live = pipe.process(f)
        live_vec_asym = build_feature_vector(
            summary=res_live.window_summary,
            frame_history=frames_asym,
            pipeline=pipe,
            baseline=baseline,
            schema_version=schema,
        )
        assert offline_asym[0]["relative_yaw_deg"] == pytest.approx(-6.0, abs=1e-6)
        assert offline_asym[0]["relative_roll_deg"] == pytest.approx(+4.0, abs=1e-6)
        assert live_vec_asym.values["relative_yaw_deg"] == pytest.approx(offline_asym[0]["relative_yaw_deg"], abs=1e-9)
        assert live_vec_asym.values["relative_roll_deg"] == pytest.approx(offline_asym[0]["relative_roll_deg"], abs=1e-9)

        # 2. Symmetric oscillation: offline vs live both cancel signed mean to 0.0, while WindowSummary tracks abs=15.0
        offline_sym = extract_windows_from_frame_stream(
            sample=sample,
            frame_features_stream=frames_sym,
            baseline=baseline,
            ml_config=MLConfig(feature_schema_version=schema, window_duration_ms=30_000, window_step_ms=30_000),
        )
        pipe_sym = TemporalAnalysisPipeline(baseline=baseline)
        for f in frames_sym:
            res_sym = pipe_sym.process(f)
        live_vec_sym = build_feature_vector(
            summary=res_sym.window_summary,
            frame_history=frames_sym,
            pipeline=pipe_sym,
            baseline=baseline,
            schema_version=schema,
        )
        assert offline_sym[0]["relative_yaw_deg"] == pytest.approx(0.0, abs=1e-6)
        assert offline_sym[0]["relative_roll_deg"] == pytest.approx(0.0, abs=1e-6)
        assert live_vec_sym.values["relative_yaw_deg"] == pytest.approx(0.0, abs=1e-6)
        assert live_vec_sym.values["relative_roll_deg"] == pytest.approx(0.0, abs=1e-6)
        assert res_sym.window_summary.mean_abs_yaw_deviation_deg == pytest.approx(15.0, abs=1e-6)
        assert res_sym.window_summary.mean_abs_roll_deviation_deg == pytest.approx(15.0, abs=1e-6)

    # 3. Verify live MLPredictor.predict_from_window sees the identical signed vector
    class _SpyEstimator(DummyClassifier):
        def __init__(self) -> None:
            super().__init__(strategy="constant", constant="ALERT")
            self.last_input: Any = None

        def predict(self, X: Any) -> Any:
            self.last_input = X.copy()
            return super().predict(X)

        def predict_proba(self, X: Any) -> Any:
            self.last_input = X.copy()
            return super().predict_proba(X)

    spy = _SpyEstimator()
    spy.fit(
        pd.DataFrame(
            [[0.0] * len(FEATURE_NAMES_V2_1)] * 3,
            columns=list(FEATURE_NAMES_V2_1),
        ),
        ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"],
    )
    bundle = ModelArtifactBundle(
        model_name="spy_v21",
        estimator=spy,
        feature_schema_version=FEATURE_SCHEMA_V2_1,
        feature_names=FEATURE_NAMES_V2_1,
        label_mapping=get_label_mapping_metadata("UTA-RLDD"),
        model_metadata={},
        training_dataset_info={},
        evaluation_metrics={},
    )
    predictor = MLPredictor(bundle)
    pipe_pred = TemporalAnalysisPipeline(baseline=baseline)
    for f in frames_asym:
        res_pred = pipe_pred.process(f)
    pred_out = predictor.predict_from_window(res_pred.window_summary, frames_asym, pipeline=pipe_pred, baseline=baseline)
    assert pred_out.sufficient_data is True
    assert float(spy.last_input.loc[0, "relative_yaw_deg"]) == pytest.approx(-6.0, abs=1e-6)
    assert float(spy.last_input.loc[0, "relative_roll_deg"]) == pytest.approx(+4.0, abs=1e-6)
