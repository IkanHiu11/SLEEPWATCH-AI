"""Phase 4.1.2 tests for Personal Baseline Calibration state, quality gates, and parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sleepwatch.calibration import (
    CalibrationBaseline,
    CalibrationError,
    CalibrationState,
    NeutralCalibrator,
    load_calibration,
    run_calibration_on_stream,
    save_calibration,
)
from sleepwatch.config import CALIBRATION_SCHEMA_VERSION, CalibrationQualityConfig, MLConfig
from sleepwatch.dashboard.monitor_service import inspect_calibration_status
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import ManifestSample, build_feature_vector, extract_windows_from_frame_stream
from sleepwatch.temporal import TemporalAnalysisPipeline


def _neutral_frame(
    ts: int,
    ear: float = 0.36,
    mar: float = 0.015,
    pitch: float = -8.0,
    yaw: float = -1.0,
    roll: float = 0.5,
    face: bool = True,
    left_ear: float | None = None,
    right_ear: float | None = None,
) -> FrameFeatures:
    if not face:
        return FrameFeatures(ts, False, None, None, None, None, None, None, None)
    le = ear if left_ear is None else left_ear
    re = ear if right_ear is None else right_ear
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=True,
        left_ear=le,
        right_ear=re,
        average_ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )


def test_successful_neutral_calibration_state_percentiles_and_confidence() -> None:
    """Test 1: Stable neutral sequence yields ACCEPTED state, medians, quantiles, and confidence."""
    calibrator = NeutralCalibrator(target_duration_sec=6.0, min_samples=15, min_duration_sec=4.0)
    assert calibrator.state == CalibrationState.NOT_STARTED

    calibrator.start(start_timestamp_ms=0)
    assert calibrator.state == CalibrationState.COLLECTING

    for i in range(25):
        jitter = ((i % 3) - 1) * 0.005
        assert calibrator.add_sample(
            _neutral_frame(
                i * 250,
                ear=0.35 + jitter,
                mar=0.012 + abs(jitter) * 0.2,
                pitch=-9.0 + (i % 3) * 0.3,
                yaw=-2.0 + (i % 2) * 0.4,
                roll=1.0,
            )
        ) is True

    res = calibrator.evaluate()
    assert res.state == CalibrationState.ACCEPTED
    assert res.baseline is not None
    assert 0.5 < res.confidence <= 1.0
    assert res.baseline.ear == pytest.approx(0.35, abs=0.01)
    assert res.baseline.mar == pytest.approx(0.012, abs=0.005)
    assert res.baseline.pitch == pytest.approx(-8.7, abs=0.5)
    assert res.baseline.percentiles is not None
    assert "ear" in res.baseline.percentiles
    assert res.baseline.percentiles["ear"]["p25"] <= res.baseline.ear <= res.baseline.percentiles["ear"]["p75"]
    assert res.baseline.quality_status == CalibrationState.ACCEPTED.value
    built = calibrator.build_baseline()
    assert built.ear == res.baseline.ear
    assert built.mar == res.baseline.mar
    assert built.pitch == res.baseline.pitch
    assert built.yaw == res.baseline.yaw
    assert built.roll == res.baseline.roll
    assert built.sample_count == res.baseline.sample_count
    assert built.confidence == res.baseline.confidence


def test_insufficient_calibration_observations_and_short_duration() -> None:
    """Test 2: Too few samples or shorter duration than min_duration_sec returns INSUFFICIENT_DATA."""
    # Case A: Few valid samples (< min_samples)
    c_few = NeutralCalibrator(target_duration_sec=6.0, min_samples=20, min_duration_sec=3.0)
    c_few.start(0)
    for i in range(10):
        c_few.add_sample(_neutral_frame(i * 400))
    res_few = c_few.evaluate()
    assert res_few.state == CalibrationState.INSUFFICIENT_DATA
    assert res_few.baseline is None
    assert res_few.confidence == 0.0

    # Case B: Enough burst frames in 1.0s (< min_duration_sec = 4.0s)
    c_short = NeutralCalibrator(target_duration_sec=6.0, min_samples=15, min_duration_sec=4.0)
    c_short.start(0)
    for i in range(25):
        c_short.add_sample(_neutral_frame(i * 40))  # 25 frames in 0.96s
    res_short = c_short.evaluate()
    assert res_short.state == CalibrationState.INSUFFICIENT_DATA
    assert res_short.baseline is None
    assert "below minimum" in res_short.reason


def test_unstable_head_pose_rejected() -> None:
    """Test 3: Excessive head turns, rapid pose jerks, or high pose std/IQR yield REJECTED."""
    cal = NeutralCalibrator(
        target_duration_sec=6.0,
        min_samples=10,
        min_duration_sec=3.0,
        quality_config=CalibrationQualityConfig(max_pose_std_deg=4.0, max_pose_iqr_deg=5.0),
    )
    cal.start(0)
    # Slow oscillations every 600ms (> max_delta_gap_ms=500ms) with +-12 deg yaw swing -> fails std/iqr
    for i in range(16):
        yaw = 12.0 if i % 2 == 0 else -12.0
        cal.add_sample(_neutral_frame(i * 600, yaw=yaw))

    res = cal.evaluate()
    assert res.state == CalibrationState.REJECTED
    assert res.baseline is None
    assert "unstable" in res.reason.lower()

    # Rapid head jerk inside 200ms rejected per frame leaving too few samples
    cal_jerk = NeutralCalibrator(target_duration_sec=6.0, min_samples=10, min_duration_sec=2.0)
    cal_jerk.start(0)
    for i in range(20):
        cal_jerk.add_sample(_neutral_frame(i * 200, pitch=(-15.0 if i % 2 == 0 else 5.0)))
    res_jerk = cal_jerk.evaluate()
    assert res_jerk.state == CalibrationState.REJECTED
    assert res_jerk.baseline is None


def test_closed_eyes_and_low_ear_session_rejected_never_fabricated() -> None:
    """Test 4: Persistently closed or low-EAR eye sequences are REJECTED instead of using 0.21 fallback."""
    cal = NeutralCalibrator(target_duration_sec=6.0, min_samples=15, min_duration_sec=3.0)
    cal.start(0)
    for i in range(25):
        cal.add_sample(_neutral_frame(i * 250, ear=0.14))  # Below min_ear=0.18

    res = cal.evaluate()
    assert res.state == CalibrationState.REJECTED
    assert res.baseline is None
    assert res.accepted_count == 0
    assert res.rejected_count == 25
    assert "Eyes closed" in res.reason
    with pytest.raises(CalibrationError, match="only 0 accepted"):
        cal.build_baseline()


def test_invalid_and_missing_face_measurements_rejected() -> None:
    """Test 5: Missing faces, incomplete attributes, and NaN/Inf values are rejected cleanly."""
    cal = NeutralCalibrator(target_duration_sec=6.0, min_samples=10, min_duration_sec=2.0)
    cal.start(0)
    for i in range(10):
        assert cal.add_sample(_neutral_frame(i * 300, face=False)) is False
    assert cal.add_sample(FrameFeatures(3300, True, 0.35, 0.35, 0.35, None, -5.0, 0.0, 0.0)) is False
    assert cal.add_sample(_neutral_frame(3600, ear=float("nan"))) is False
    assert cal.add_sample(_neutral_frame(3900, pitch=float("inf"))) is False

    res = cal.evaluate()
    assert res.state == CalibrationState.INSUFFICIENT_DATA
    assert res.baseline is None
    assert res.accepted_count == 0
    assert res.face_detected_count == 3


def test_mad_outlier_rejection_cleans_glitches() -> None:
    """Test 6: Statistical MAD filter trims isolated high spikes without losing steady neutral baseline."""
    cal = NeutralCalibrator(
        target_duration_sec=12.0,
        min_samples=15,
        min_duration_sec=4.0,
        quality_config=CalibrationQualityConfig(
            max_ear_delta=0.25,
            max_mar_delta=0.20,
            max_pose_delta_deg=25.0,
        ),
    )
    cal.start(0)
    # 20 clean neutral frames around ear=0.34, pitch=-8.0 plus 2 glitched spikes (600ms apart)
    for i in range(22):
        if i in (7, 15):
            cal.add_sample(_neutral_frame(i * 600, ear=0.58, mar=0.13, pitch=20.0))
        else:
            cal.add_sample(_neutral_frame(i * 600, ear=0.34, mar=0.01, pitch=-8.0))

    res = cal.evaluate()
    assert res.state == CalibrationState.ACCEPTED
    assert res.baseline is not None
    assert res.outlier_rejected_count == 2
    assert res.accepted_count == 20
    assert res.baseline.ear == pytest.approx(0.34, abs=1e-6)
    assert res.baseline.pitch == pytest.approx(-8.0, abs=1e-6)


def test_missing_baseline_behavior_preserves_nans_and_explicit_status(tmp_path: Path) -> None:
    """Test 7: Missing/invalid baseline preserves NaN relative_* features and explicit fallback state."""
    frames = [_neutral_frame(i * 500, ear=0.32, mar=0.02, pitch=-8.0) for i in range(62)]
    pipe = TemporalAnalysisPipeline(baseline=None)
    for f in frames:
        last_res = pipe.process(f)

    vec = build_feature_vector(last_res.window_summary, frames, pipeline=pipe, baseline=None)
    assert vec.baseline_calibrated is False
    for rel_col in (
        "relative_ear_to_baseline",
        "relative_mar_to_baseline",
        "relative_pitch_deg",
        "relative_yaw_deg",
        "relative_roll_deg",
    ):
        assert math.isnan(vec.values[rel_col])

    # Dashboard status checker reports NOT_STARTED when missing and REJECTED when corrupt
    missing_status = inspect_calibration_status(tmp_path / "missing.json")
    assert missing_status.loaded is False
    assert missing_status.state == CalibrationState.NOT_STARTED.value
    assert "fallback" in missing_status.message.lower()

    corrupt_path = tmp_path / "bad.json"
    corrupt_path.write_text('{"version": "1.0"}', encoding="utf-8")
    bad_status = inspect_calibration_status(corrupt_path)
    assert bad_status.loaded is False
    assert bad_status.state == CalibrationState.REJECTED.value


def test_baseline_serialization_and_legacy_roundtrip(tmp_path: Path) -> None:
    """Test 8: Enhanced baseline JSON round-trips cleanly AND legacy 1.0 JSON still loads."""
    cal = NeutralCalibrator(
        target_duration_sec=6.0,
        min_samples=12,
        min_duration_sec=3.0,
        calibration_source="uta_rldd_opening_proxy",
    )
    cal.start(0)
    for i in range(15):
        cal.add_sample(_neutral_frame(i * 300, ear=0.37, mar=0.01, pitch=-12.0, yaw=-3.0, roll=2.0))
    baseline = cal.build_baseline()

    saved_path = save_calibration(baseline, tmp_path / "proxy_calib.json")
    loaded = load_calibration(saved_path)
    assert loaded == baseline
    assert loaded.calibration_source == "uta_rldd_opening_proxy"
    assert loaded.confidence == baseline.confidence
    assert loaded.percentiles is not None

    # Legacy minimal 1.0 JSON without calibration_source/percentiles/confidence
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "version": CALIBRATION_SCHEMA_VERSION,
                "calibrated_at_utc": "2026-11-18T00:00:00+00:00",
                "sample_count": 40,
                "rejected_count": 2,
                "duration_seconds": 6.0,
                "baseline": {"ear": 0.37, "mar": 0.005, "pitch": -14.0, "yaw": -5.0, "roll": 3.0},
            }
        ),
        encoding="utf-8",
    )
    legacy_loaded = load_calibration(legacy_path)
    assert legacy_loaded.ear == pytest.approx(0.37)
    assert legacy_loaded.quality_status == CalibrationState.ACCEPTED.value

    # Invalid quality_status blocked on load
    tampered = tmp_path / "tampered.json"
    raw = json.loads(saved_path.read_text(encoding="utf-8"))
    raw["quality_status"] = "REJECTED"
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CalibrationError, match="quality_status"):
        load_calibration(tampered)


def test_offline_and_live_calibration_parity(tmp_path: Path) -> None:
    """Test 9: Shared NeutralCalibrator, run_calibration_on_stream, and offline extractor match identically."""
    vid = tmp_path / "parity.mp4"
    vid.write_bytes(b"placeholder")
    sample = ManifestSample("s_par", "P01", "P01_0", vid, "Alert", "UTA-RLDD", fold_id=1)

    # First 10s neutral (ear=0.38, mar=0.01, pitch=-10), followed by 35s post-cal alert/drowsy frames
    frames: list[FrameFeatures] = []
    for t in range(0, 46_000, 250):
        if t <= 10_000:
            frames.append(_neutral_frame(t, ear=0.38, mar=0.01, pitch=-10.0, yaw=1.0, roll=-1.0))
        else:
            frames.append(_neutral_frame(t, ear=0.304, mar=0.05, pitch=-15.0, yaw=1.0, roll=-1.0))

    # 1. Live step-by-step calibrator on [0, 10_000]
    live_cal = NeutralCalibrator(target_duration_sec=10.0, min_samples=20, min_duration_sec=5.0)
    live_cal.start(0)
    for f in frames:
        if f.timestamp_ms > 10_000:
            break
        live_cal.add_sample(f)
    live_base = live_cal.build_baseline()

    # 2. Shared stream calibration API on full stream with max_timestamp_ms=10_000
    stream_res = run_calibration_on_stream(
        frames,
        target_duration_sec=10.0,
        min_samples=20,
        min_duration_sec=5.0,
        max_timestamp_ms=10_000,
    )
    assert stream_res.state == CalibrationState.ACCEPTED
    assert stream_res.baseline is not None
    assert stream_res.baseline.ear == pytest.approx(live_base.ear)
    assert stream_res.baseline.mar == pytest.approx(live_base.mar)
    assert stream_res.baseline.pitch == pytest.approx(live_base.pitch)

    # 3. Offline extract_windows_from_frame_stream with proxy calibration matches exact live relative features
    proxy_meta: dict = {}
    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
        proxy_calibration_duration_ms=10_000,
        proxy_calibration_min_samples=20,
        proxy_calibration_min_duration_sec=5.0,
        calibration_result_out=proxy_meta,
    )
    assert proxy_meta["state"] == "ACCEPTED"
    assert len(rows) == 1
    assert rows[0]["baseline_calibrated"] is True
    assert rows[0]["window_start_ms"] >= 10_250  # Strictly excludes all calibration frames!
    assert rows[0]["relative_ear_to_baseline"] == pytest.approx(0.304 / 0.38, abs=1e-4)
    assert rows[0]["relative_mar_to_baseline"] == pytest.approx(0.05 - 0.01, abs=1e-4)
    assert rows[0]["relative_pitch_deg"] == pytest.approx(-15.0 - (-10.0), abs=1e-4)


def test_no_future_frame_leakage_and_rejected_proxy_stays_uncalibrated(tmp_path: Path) -> None:
    """Test 10: Post-calibration frames cannot alter baseline, and failed proxy remains uncalibrated."""
    vid = tmp_path / "noleak.mp4"
    vid.write_bytes(b"placeholder")
    sample = ManifestSample("s_leak", "P01", "P01_10", vid, "Drowsy", "UTA-RLDD", fold_id=1)

    opening = [_neutral_frame(t, ear=0.36, mar=0.01, pitch=-6.0) for t in range(0, 10_250, 250)]
    future_clean = [_neutral_frame(t, ear=0.36, mar=0.01, pitch=-6.0) for t in range(10_250, 45_000, 250)]
    future_poisoned = [_neutral_frame(t, ear=0.12, mar=0.55, pitch=-32.0, yaw=40.0) for t in range(10_250, 45_000, 250)]

    res_a = run_calibration_on_stream(opening + future_clean, target_duration_sec=10.0, min_samples=20, max_timestamp_ms=10_000)
    res_b = run_calibration_on_stream(opening + future_poisoned, target_duration_sec=10.0, min_samples=20, max_timestamp_ms=10_000)
    assert res_a.baseline is not None and res_b.baseline is not None
    assert res_a.baseline.ear == res_b.baseline.ear
    assert res_a.baseline.mar == res_b.baseline.mar
    assert res_a.baseline.pitch == res_b.baseline.pitch

    # Failed opening proxy (eyes closed in opening 10s, open afterwards) stays UNCALIBRATED (not recovered from future!)
    failed_opening = [_neutral_frame(t, ear=0.14, mar=0.01, pitch=-6.0) for t in range(0, 10_250, 250)]
    meta_fail: dict = {}
    rows_fail = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=failed_opening + future_clean,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
        proxy_calibration_duration_ms=10_000,
        proxy_calibration_min_samples=20,
        proxy_calibration_min_duration_sec=5.0,
        calibration_result_out=meta_fail,
    )
    assert meta_fail["state"] == CalibrationState.REJECTED.value
    assert meta_fail["baseline"] is None
    assert len(rows_fail) == 1
    assert rows_fail[0]["baseline_calibrated"] is False
    assert math.isnan(rows_fail[0]["relative_ear_to_baseline"])
