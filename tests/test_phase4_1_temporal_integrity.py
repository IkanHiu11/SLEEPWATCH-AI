"""Phase 4.1.1 tests verifying window-bounded temporal durations and exact boundary handling."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.classification import AlertnessState
from sleepwatch.config import CALIBRATION_SCHEMA_VERSION, MLConfig, TemporalConfig
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import DatasetManifest, ManifestSample, build_feature_vector, extract_windows_from_frame_stream
from sleepwatch.temporal import (
    TemporalAnalysisPipeline,
    TemporalTracker,
    WindowAnalyzer,
    BlinkDetector,
    YawnDetector,
    HeadNodDetector,
)


def _baseline(ear: float = 0.40, mar: float = 0.01, pitch: float = 0.0) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-25T00:00:00+00:00",
        sample_count=50,
        duration_seconds=6.0,
        ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=0.0,
        roll=0.0,
    )


def _ff(
    ts: int,
    face: bool = True,
    ear: float | None = 0.38,
    mar: float | None = 0.02,
    pitch: float | None = 0.0,
    yaw: float | None = 0.0,
    roll: float | None = 0.0,
) -> FrameFeatures:
    return FrameFeatures(
        timestamp_ms=ts,
        face_detected=face,
        left_ear=ear,
        right_ear=ear,
        average_ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )


def _sample_dummy(tmp_path: Path) -> ManifestSample:
    vid = tmp_path / "dummy.mp4"
    vid.write_bytes(b"placeholder")
    return ManifestSample("s_temp", "P01", "P01_0", vid, "Alert", "UTA-RLDD", fold_id=1)


def _build_stream_with_overrides(
    end_ms: int,
    step_ms: int = 500,
    ear_fn=None,
    mar_fn=None,
    pitch_fn=None,
    face_fn=None,
) -> list[FrameFeatures]:
    frames: list[FrameFeatures] = []
    for t in range(0, end_ms + 1, step_ms):
        face = True if face_fn is None else bool(face_fn(t))
        ear = (0.38 if ear_fn is None else ear_fn(t)) if face else None
        mar = (0.02 if mar_fn is None else mar_fn(t)) if face else None
        pitch = (0.0 if pitch_fn is None else pitch_fn(t)) if face else None
        frames.append(_ff(t, face=face, ear=ear, mar=mar, pitch=pitch))
    return frames


def test_normal_events_entirely_within_single_window(tmp_path: Path) -> None:
    """Test 1: Normal blink, yawn, and head nod wholly inside W1 do not leak into W2."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(ear=0.40, mar=0.01, pitch=0.0)
    # Use custom frame grid so blink is 180ms (10_000..10_180), yawn 2s (15_000..17_000), nod 800ms (20_000..20_800)
    timestamps = sorted(set(list(range(0, 60_500, 500)) + [10_180, 20_800]))
    frames: list[FrameFeatures] = []
    for t in timestamps:
        ear = 0.14 if t == 10_000 else 0.38
        mar = 0.45 if 15_000 <= t <= 16_500 else 0.02
        pitch = -18.0 if 20_000 <= t <= 20_500 else 0.0
        frames.append(_ff(t, ear=ear, mar=mar, pitch=pitch))

    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows) == 2
    w1, w2 = rows[0], rows[1]

    assert w1["window_start_ms"] == 0 and w1["window_end_ms"] == 30_000
    assert w1["blink_count"] == 1
    assert w1["avg_blink_duration_ms"] == pytest.approx(180.0)
    assert w1["possible_yawn_count"] == 1
    assert w1["head_nod_count"] == 1
    assert w1["max_eye_closure_duration_ms"] == pytest.approx(180.0)
    assert w1["active_head_down_ms"] == pytest.approx(0.0)

    assert w2["window_start_ms"] == 30_000 and w2["window_end_ms"] == 60_000
    assert w2["blink_count"] == 0
    assert math.isnan(w2["avg_blink_duration_ms"])
    assert w2["possible_yawn_count"] == 0
    assert w2["head_nod_count"] == 0
    assert w2["max_eye_closure_duration_ms"] == pytest.approx(0.0)
    assert w2["active_head_down_ms"] == pytest.approx(0.0)


def test_eye_closure_crossing_window_boundary(tmp_path: Path) -> None:
    """Test 2: Closure starting in W1 and ending in W2 preserves detection without cross-window duration leak."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(ear=0.40)

    # 2A: Prolonged closure [28_500 .. 31_500) -> 1500ms in W1, 1500ms in W2 (total 3000ms)
    frames_prolonged = _build_stream_with_overrides(
        end_ms=90_000,
        step_ms=500,
        ear_fn=lambda t: 0.14 if 28_500 <= t < 31_500 else 0.38,
    )
    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames_prolonged,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows) == 3
    w1, w2, w3 = rows

    # W1 ends at 30_000 while closure is ongoing: 1500ms attributed to W1
    # Note: interval PERCLOS integrates curr < threshold over (t_{i-1}, t_i], so 4 closed curr frames
    # in W1 (28_500..30_000) yield 2_000 / 30_000 = 6.6667% and 2 in W2 (30_500, 31_000) yield 3.3333%
    # (sum = 3_000ms closed out of 60_000ms).
    assert w1["prolonged_closure_count"] == 0
    assert w1["max_eye_closure_duration_ms"] == pytest.approx(1_500.0)
    assert w1["perclos"] == pytest.approx(2_000.0 / 30_000.0 * 100.0, abs=1e-6)

    # W2 captures completion (1500ms after 30_000) without attributing W1's 1500ms!
    assert w2["prolonged_closure_count"] == 1
    assert w2["max_eye_closure_duration_ms"] == pytest.approx(1_500.0)
    assert w2["perclos"] == pytest.approx(1_000.0 / 30_000.0 * 100.0, abs=1e-6)
    assert (w1["perclos"] + w2["perclos"]) == pytest.approx(10.0, abs=1e-6)
    assert w2["max_eye_closure_duration_ms"] <= 30_000.0

    # W3 has zero leakage from the closed episode
    assert w3["prolonged_closure_count"] == 0
    assert w3["max_eye_closure_duration_ms"] == pytest.approx(0.0)

    # 2B: Normal blink crossing boundary [29_900 .. 30_100) (200ms)
    timestamps = sorted(set(list(range(0, 60_500, 500)) + [29_900, 30_100]))
    frames_blink = [_ff(t, ear=(0.14 if 29_900 <= t < 30_100 else 0.38)) for t in timestamps]
    rows_blink = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames_blink,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows_blink) == 2
    assert rows_blink[0]["blink_count"] == 0
    assert rows_blink[0]["max_eye_closure_duration_ms"] == pytest.approx(100.0)
    assert rows_blink[1]["blink_count"] == 1  # Event continuity preserved!
    assert rows_blink[1]["avg_blink_duration_ms"] == pytest.approx(200.0)
    assert rows_blink[1]["max_eye_closure_duration_ms"] == pytest.approx(100.0)


def test_head_down_and_head_nod_crossing_window_boundary(tmp_path: Path) -> None:
    """Test 3: Head-nod recovery across boundary keeps count intact while active_head_down_ms stays bounded."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(pitch=0.0)

    # 3A: Head nod cycle starting at 29_000 and recovering at 31_500 (2500ms total)
    frames_nod = _build_stream_with_overrides(
        end_ms=90_000,
        step_ms=500,
        pitch_fn=lambda t: -18.0 if 29_000 <= t < 31_500 else 0.0,
    )
    rows_nod = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames_nod,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows_nod) == 3
    w1, w2, w3 = rows_nod
    assert w1["head_nod_count"] == 0
    assert w1["active_head_down_ms"] == pytest.approx(1_000.0)
    assert w2["head_nod_count"] == 1  # Continuity preserved across 30_000 boundary
    assert w2["active_head_down_ms"] == pytest.approx(0.0)
    assert w3["head_nod_count"] == 0

    # 3B: Continuous downward posture [20_000 .. 90_000] bounded strictly <= 30_000ms per window
    frames_hold = _build_stream_with_overrides(
        end_ms=90_000,
        step_ms=500,
        pitch_fn=lambda t: -18.0 if t >= 20_000 else 0.0,
    )
    rows_hold = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames_hold,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows_hold) == 3
    assert rows_hold[0]["active_head_down_ms"] == pytest.approx(10_000.0)
    assert rows_hold[1]["active_head_down_ms"] == pytest.approx(30_000.0)  # Was 40_000 before fix
    assert rows_hold[2]["active_head_down_ms"] == pytest.approx(30_000.0)  # Was 70_000 before fix


def test_consecutive_windows_no_double_counting_or_frame_overlap(tmp_path: Path) -> None:
    """Test 4: Adjacent non-overlapping 30s windows partition frames, intervals, and yawns cleanly."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(ear=0.40, mar=0.01, pitch=0.0)

    # Inject:
    # - 1 blink in W1 at 10_000..10_200 (extra timestamp 10_200)
    # - 1 ongoing yawn starting 28_000, triggering at 29_500 (W1), closing at 31_500 (crosses boundary!)
    # - 1 blink in W3 at 75_000..75_200
    timestamps = sorted(set(list(range(0, 120_500, 500)) + [10_200, 75_200]))
    frames: list[FrameFeatures] = []
    for t in timestamps:
        ear = 0.14 if (t == 10_000 or t == 75_000) else 0.38
        mar = 0.45 if 28_000 <= t < 31_500 else 0.02
        frames.append(_ff(t, ear=ear, mar=mar))

    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows) == 4

    # Base 500ms step => exact 60 intervals/frames per 30_000ms window (+1 only where extra mid-step event frame exists)
    assert rows[0]["valid_observation_ms"] == pytest.approx(30_000.0)
    assert rows[1]["valid_observation_ms"] == pytest.approx(30_000.0)
    assert rows[2]["valid_observation_ms"] == pytest.approx(30_000.0)
    assert rows[3]["valid_observation_ms"] == pytest.approx(30_000.0)
    assert rows[1]["valid_measurement_count"] == pytest.approx(60.0)
    assert rows[3]["valid_measurement_count"] == pytest.approx(60.0)

    # Exactly 2 total blinks and 1 total yawn across all 4 windows (no double-counting!)
    assert sum(r["blink_count"] for r in rows) == 2
    assert sum(r["possible_yawn_count"] for r in rows) == 1
    assert rows[0]["possible_yawn_count"] == 1  # triggered at 29_500 in W1
    assert rows[1]["possible_yawn_count"] == 0  # NOT double-counted in W2 despite closing at 31_500


def test_empty_missing_and_gap_measurement_intervals() -> None:
    """Test 5: Empty, missing-face, and stale-gap windows produce safe, bounded/NaN metrics."""
    cfg = TemporalConfig(window_duration_ms=30_000, min_valid_observation_ms=10_000, max_frame_gap_ms=1_000)
    base = _baseline(ear=0.40)

    # Empty pipeline history snapshot via standalone analyzer
    analyzer = WindowAnalyzer(baseline=base, config=cfg)
    tracker = TemporalTracker(max_history_ms=60_000, max_frame_gap_ms=1_000)
    bd = BlinkDetector(baseline=base, config=cfg)
    yd = YawnDetector(baseline=base, config=cfg)
    hd = HeadNodDetector(baseline=base, config=cfg)
    empty_state_b = bd.update(_ff(0, face=False, ear=None, mar=None, pitch=None, yaw=None, roll=None))  # type: ignore[arg-type]
    assert empty_state_b.active_closure_duration_ms == 0

    # Pipeline: closed eyes & head down in W1 [0..29_500], then face missing [30_000..60_000]
    pipeline = TemporalAnalysisPipeline(baseline=base, config=cfg)
    history: list[FrameFeatures] = []
    res_end_w2 = None
    for t in range(0, 60_500, 500):
        if t < 30_000:
            f = _ff(t, face=True, ear=0.14, pitch=-18.0)
        else:
            f = _ff(t, face=False, ear=None, mar=None, pitch=None, yaw=None, roll=None)
        history.append(f)
        res_end_w2 = pipeline.process(f)

    assert res_end_w2 is not None
    w2_summary = res_end_w2.window_summary
    assert w2_summary.valid_observation_ms == 0
    assert w2_summary.perclos is None
    assert w2_summary.active_closure_duration_ms == 0
    assert w2_summary.active_head_down_ms == 0
    assert res_end_w2.classification.state == AlertnessState.UNKNOWN

    vec = build_feature_vector(w2_summary, history, pipeline=pipeline, baseline=base)
    assert math.isnan(vec.values["max_eye_closure_duration_ms"])
    assert math.isnan(vec.values["perclos"])
    assert vec.values["valid_measurement_count"] == pytest.approx(0.0)
    assert vec.values["active_head_down_ms"] == pytest.approx(0.0)


def test_events_completing_at_exact_window_boundaries(tmp_path: Path) -> None:
    """Test 6: Events ending at exact t = 30_000ms belong only to (0, 30_000], never (30_000, 60_000]."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(ear=0.40, mar=0.01, pitch=0.0)

    # Exact boundary events at t = 30_000:
    # - Blink: closes 29_800, reopens at exact 30_000 (200ms)
    # - Prolonged closure earlier in W1 ending at exact 20_000 (19_000..20_000)
    # - Wait: verify exact end == 30_000 for blink, nod, yawn trigger separately across detectors AND stream!
    timestamps = sorted(set(list(range(0, 60_500, 500)) + [29_800]))
    frames: list[FrameFeatures] = []
    for t in timestamps:
        # Blink 29_800 .. <30_000 (opens at exact 30_000)
        ear = 0.14 if 29_800 <= t < 30_000 else 0.38
        # Head nod 29_000 .. <30_000 (recovers at exact 30_000, duration 1000ms)
        pitch = -18.0 if 29_000 <= t < 30_000 else 0.0
        # Yawn starts 28_500 -> hits 1500ms trigger at exact 30_000, closes at 30_500
        mar = 0.45 if 28_500 <= t <= 30_000 else 0.02
        frames.append(_ff(t, ear=ear, mar=mar, pitch=pitch))

    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows) == 2
    w1, w2 = rows[0], rows[1]

    # Counted in W1
    assert w1["blink_count"] == 1
    assert w1["head_nod_count"] == 1
    assert w1["possible_yawn_count"] == 1

    # Zero double-counting in W2
    assert w2["blink_count"] == 0
    assert w2["head_nod_count"] == 0
    assert w2["possible_yawn_count"] == 0

    # Also test prolonged closure ending at exact t = 30_000 (28_500 .. 30_000)
    frames_prol = _build_stream_with_overrides(
        end_ms=60_000,
        step_ms=500,
        ear_fn=lambda t: 0.14 if 28_500 <= t < 30_000 else 0.38,
    )
    rows_prol = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames_prol,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert rows_prol[0]["prolonged_closure_count"] == 1
    assert rows_prol[0]["max_eye_closure_duration_ms"] == pytest.approx(1_500.0)
    assert rows_prol[1]["prolonged_closure_count"] == 0
    assert rows_prol[1]["max_eye_closure_duration_ms"] == pytest.approx(0.0)


def test_long_duration_events_bounded_across_many_windows(tmp_path: Path) -> None:
    """Test 7: Long 120s continuous closure and head-down episode never exceed 30s per window."""
    sample = _sample_dummy(tmp_path)
    base = _baseline(ear=0.40, pitch=0.0)

    # Closed [5_000 .. 125_000) and head down [5_000 .. 125_000), then open/recovered [125_000 .. 150_000]
    frames = _build_stream_with_overrides(
        end_ms=150_000,
        step_ms=500,
        ear_fn=lambda t: 0.14 if 5_000 <= t < 125_000 else 0.38,
        pitch_fn=lambda t: -18.0 if 5_000 <= t < 125_000 else 0.0,
    )
    rows = extract_windows_from_frame_stream(
        sample=sample,
        frame_features_stream=frames,
        baseline=base,
        ml_config=MLConfig(window_duration_ms=30_000, window_step_ms=30_000),
    )
    assert len(rows) == 5

    expected_closures = [25_000.0, 30_000.0, 30_000.0, 30_000.0, 5_000.0]
    expected_head_downs = [25_000.0, 30_000.0, 30_000.0, 30_000.0, 0.0]

    for idx, row in enumerate(rows):
        assert 0.0 <= row["max_eye_closure_duration_ms"] <= 30_000.0
        assert 0.0 <= row["active_head_down_ms"] <= 30_000.0
        assert row["max_eye_closure_duration_ms"] == pytest.approx(expected_closures[idx])
        assert row["active_head_down_ms"] == pytest.approx(expected_head_downs[idx])

    # Conservation of closure duration across all 5 disjoint windows: 25 + 30 + 30 + 30 + 5 = 120s
    assert sum(r["max_eye_closure_duration_ms"] for r in rows) == pytest.approx(120_000.0)
    assert sum(r["prolonged_closure_count"] for r in rows) == 1
    assert rows[-1]["prolonged_closure_count"] == 1
