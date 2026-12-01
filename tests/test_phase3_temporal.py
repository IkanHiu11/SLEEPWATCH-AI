"""Automated unit and integration tests for Phase 3 temporal analysis (no webcam required)."""

from __future__ import annotations

import pytest

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.classification import AlertnessState, RuleClassifier
from sleepwatch.config import CALIBRATION_SCHEMA_VERSION, TemporalConfig
from sleepwatch.features import FrameFeatures
from sleepwatch.temporal import (
    BlinkDetector,
    HeadNodDetector,
    TemporalAnalysisPipeline,
    TemporalTracker,
    TrackedSample,
    WindowSummary,
    YawnDetector,
    calculate_perclos,
)


def _baseline(ear: float = 0.38, mar: float = 0.01, pitch: float = -12.0) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-17T00:00:00+00:00",
        sample_count=50,
        duration_seconds=6.0,
        ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=0.0,
        roll=0.0,
    )


def _sample(
    ts: int,
    face: bool = True,
    ear: float | None = 0.38,
    mar: float | None = 0.01,
    pitch: float | None = -12.0,
    yaw: float | None = 0.0,
    roll: float | None = 0.0,
) -> TrackedSample:
    return TrackedSample.from_frame_features(
        FrameFeatures(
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
    )


def _features(
    ts: int,
    face: bool = True,
    ear: float | None = 0.38,
    mar: float | None = 0.01,
    pitch: float | None = -12.0,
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


def test_temporal_tracker_sanitizes_invalid_and_bounds_history() -> None:
    tracker = TemporalTracker(max_history_ms=5_000, max_frame_gap_ms=1_000, max_samples=50)
    s1 = tracker.add(_features(0, face=True, ear=0.35, mar=float("nan"), pitch=float("inf")))
    assert s1.average_ear == 0.35
    assert s1.mar is None
    assert s1.pitch is None and s1.yaw is None and s1.roll is None

    with pytest.raises(ValueError, match="strictly increase"):
        tracker.add(_features(0))

    # Advance past max_history_ms -> old sample pruned cleanly
    for ts in range(1_000, 8_000, 500):
        tracker.add(_features(ts))
    assert tracker.sample_count < 16
    window_samples = tracker.get_window_samples(window_ms=3_000)
    assert all(s.timestamp_ms >= 3_500 for s in window_samples)


def test_blink_detector_normal_blink_duration_and_cooldown() -> None:
    base = _baseline(ear=0.40)  # close threshold = 0.40 * 0.62 = 0.248, reopen = 0.272
    detector = BlinkDetector(baseline=base)

    # Open -> close at t=1000 -> reopen at t=1180 => 180ms blink
    assert detector.update(_sample(900, ear=0.39)).eyes_closed is False
    st_close = detector.update(_sample(1000, ear=0.14))
    assert st_close.eyes_closed is True
    st_mid = detector.update(_sample(1100, ear=0.12))
    assert st_mid.active_closure_duration_ms == 100
    st_open = detector.update(_sample(1180, ear=0.39))
    assert st_open.eyes_closed is False
    assert st_open.new_blink is not None
    assert st_open.new_blink.start_timestamp_ms == 1000
    assert st_open.new_blink.end_timestamp_ms == 1180
    assert st_open.new_blink.duration_ms == 180

    # Immediate double-bounce inside min_inter_blink_ms (100ms) must NOT count again
    detector.update(_sample(1220, ear=0.15))
    bounce = detector.update(_sample(1320, ear=0.39))
    assert bounce.new_blink is None

    # Another legitimate blink well after cooldown counts
    detector.update(_sample(1500, ear=0.15))
    second = detector.update(_sample(1660, ear=0.39))
    assert second.new_blink is not None
    assert len(detector.get_blinks_in_window(5_000, 2_000)) == 2


def test_blink_detector_prolonged_closure_and_missing_face_safety() -> None:
    base = _baseline(ear=0.40)
    detector = BlinkDetector(baseline=base)

    # Prolonged closure: t=1000 to t=2000 (1000ms >= 800ms)
    detector.update(_sample(900, ear=0.38))
    detector.update(_sample(1000, ear=0.12))
    mid = detector.update(_sample(1900, ear=0.11))
    assert mid.is_prolonged_closure is True
    end = detector.update(_sample(2000, ear=0.38))
    assert end.new_blink is None
    assert end.new_prolonged_closure is not None
    assert end.new_prolonged_closure.duration_ms == 1000

    # Missing-face interruption must abort active closure and NOT record blink/closure
    detector.update(_sample(3000, ear=0.12))
    interrupted = detector.update(_sample(3900, face=False, ear=None, mar=None, pitch=None, yaw=None, roll=None))
    assert interrupted.eyes_closed is False
    assert interrupted.active_closure_duration_ms == 0
    assert interrupted.new_prolonged_closure is None
    assert len(detector.get_prolonged_closures_in_window(10_000, 4_000)) == 1


def test_perclos_time_based_calculation_and_missing_face_exclusion() -> None:
    # Uneven FPS timestamps:
    # 0..6000ms (6000ms) open (0.38)
    # 6000..10000ms (4000ms) closed (0.12)
    # 10000..15000ms (5000ms) face MISSING -> completely excluded!
    # 15000..21000ms (6000ms) open (0.38)
    # Total valid observation = 6000 + 4000 + 6000 = 16000ms? Wait:
    # Interval (10000->15000) has face=False at 15000 (excluded), and (15000->16000) has prev=False (excluded)!
    # Let's build exact clean segments at 1000ms ticks for exact hand verification:
    samples = []
    # Open 0..8000ms -> 8000ms valid open
    for t in range(0, 9_000, 1_000):
        samples.append(_sample(t, face=True, ear=0.38))
    # Closed 9000..12000ms -> 4000ms valid closed (8->9, 9->10, 10->11, 11->12)
    for t in range(9_000, 13_000, 1_000):
        samples.append(_sample(t, face=True, ear=0.12))
    # Missing face 13000..16000ms -> excluded completely
    for t in range(13_000, 17_000, 1_000):
        samples.append(_sample(t, face=False, ear=None, mar=None, pitch=None, yaw=None, roll=None))
    # Open 17000..21000ms -> 17->18, 18->19, 19->20, 20->21 = 4000ms valid open
    for t in range(17_000, 22_000, 1_000):
        samples.append(_sample(t, face=True, ear=0.38))

    # Total valid observation = 8000 + 4000 + 4000 = 16000ms; closed = 4000ms => 25.0%
    res = calculate_perclos(
        samples,
        ear_close_threshold=0.25,
        window_duration_ms=30_000,
        min_valid_observation_ms=10_000,
        max_frame_gap_ms=1_500,
        current_timestamp_ms=21_000,
    )
    assert res.sufficient_data is True
    assert res.valid_observation_ms == 16_000
    assert res.closed_eye_ms == 4_000
    assert res.perclos_percent == pytest.approx(25.0, abs=1e-6)

    # Insufficient valid observation (<10_000ms) -> None
    short_res = calculate_perclos(
        samples[:5],  # only 4_000ms valid
        ear_close_threshold=0.25,
        window_duration_ms=30_000,
        min_valid_observation_ms=10_000,
        max_frame_gap_ms=1_500,
        current_timestamp_ms=4_000,
    )
    assert short_res.sufficient_data is False
    assert short_res.perclos_percent is None


def test_yawn_detector_duration_single_event_and_cooldown() -> None:
    base = _baseline(mar=0.01)  # threshold = 0.29
    detector = YawnDetector(
        baseline=base,
        config=TemporalConfig(yawn_min_duration_ms=1_500, yawn_cooldown_ms=3_000),
    )

    # Brief talking bursts (< 1.5s) must NOT trigger possible yawn
    detector.update(_sample(0, mar=0.02))
    detector.update(_sample(500, mar=0.45))
    detector.update(_sample(1_000, mar=0.45))
    detector.update(_sample(1_200, mar=0.45))  # 700ms open
    detector.update(_sample(1_500, mar=0.05))  # mouth closed
    assert len(detector.get_possible_yawns_in_window(10_000, 1_500)) == 0

    # Sustained yawn from 2000..4200ms -> counts as ONE possible yawn, not multiple
    detector.update(_sample(2_000, mar=0.45))
    detector.update(_sample(2_500, mar=0.48))
    detector.update(_sample(3_000, mar=0.50))
    st_mid = detector.update(_sample(3_600, mar=0.52))
    assert st_mid.new_possible_yawn is not None
    st_cont = detector.update(_sample(4_000, mar=0.50))
    assert st_cont.new_possible_yawn is None
    detector.update(_sample(4_200, mar=0.05))  # end at 4200ms -> cooldown until 7200ms

    yawns = detector.get_possible_yawns_in_window(10_000, 4_500)
    assert len(yawns) == 1
    assert yawns[0].start_timestamp_ms == 2_000
    assert yawns[0].end_timestamp_ms == 4_200
    assert yawns[0].duration_ms == 2_200
    assert yawns[0].peak_mar == pytest.approx(0.52)

    # Reopening inside cooldown (until 7200ms) is suppressed
    detector.update(_sample(5_000, mar=0.45))
    detector.update(_sample(5_500, mar=0.45))
    detector.update(_sample(6_000, mar=0.45))
    detector.update(_sample(6_800, mar=0.45))
    assert len(detector.get_possible_yawns_in_window(10_000, 7_000)) == 1

    # Stale frame gap (> max_frame_gap_ms=1000) resets candidate instead of counting fake duration
    detector.update(_sample(8_000, mar=0.45))
    st_gap = detector.update(_sample(9_800, mar=0.45))
    assert st_gap.new_possible_yawn is None
    assert st_gap.active_open_duration_ms == 0


def test_head_nod_detector_relative_pitch_and_recovery() -> None:
    # Neutral seated pitch is -13.6 deg -> nod drop threshold = -25.6 deg, recovery = -19.6 deg
    base = _baseline(pitch=-13.6)
    detector = HeadNodDetector(baseline=base)

    # Small normal pitch variation (-18 deg, only -4.4 delta) -> ignored
    assert detector.update(_sample(0, pitch=-13.6)).is_head_down is False
    assert detector.update(_sample(500, pitch=-18.0)).is_head_down is False

    # Extreme sideways yaw -> unreliable pose ignored
    unreliable = detector.update(_sample(800, pitch=-32.0, yaw=55.0))
    assert unreliable.pose_reliable is False
    assert unreliable.is_head_down is False

    # True downward head nod: drops to -28 deg (-14.4 delta) at t=1000, recovers to -15 deg at t=1700
    down = detector.update(_sample(1_000, pitch=-28.0))
    assert down.is_head_down is True
    assert down.pitch_delta_deg == pytest.approx(-14.4, abs=1e-6)
    detector.update(_sample(1_400, pitch=-30.0))
    rec = detector.update(_sample(1_700, pitch=-15.0))
    assert rec.is_head_down is False
    assert rec.new_head_nod is not None
    assert rec.new_head_nod.duration_ms == 700
    assert rec.new_head_nod.min_pitch_delta_deg == pytest.approx(-16.4, abs=1e-6)
    assert len(detector.get_head_nods_in_window(10_000, 2_000)) == 1


def test_window_analyzer_rolling_aggregation_and_missing_data() -> None:
    cfg = TemporalConfig(window_duration_ms=10_000, min_valid_observation_ms=4_000, max_frame_gap_ms=1_000)
    base = _baseline(ear=0.40, mar=0.01, pitch=-10.0)
    pipeline = TemporalAnalysisPipeline(baseline=base, config=cfg)

    # Run 0..15000ms: one yawn early (t=1000..3000) that rolls OUT by t=15000!
    res = None
    for t in range(0, 15_500, 500):
        mar = 0.45 if 1_000 <= t <= 2_500 else 0.01
        res = pipeline.process(_features(t, face=True, ear=0.40, mar=mar, pitch=-10.0))
    assert res is not None
    assert res.window_summary.possible_yawn_count == 0  # rolled out of 10s window [5000..15000]
    assert res.window_summary.average_ear == pytest.approx(0.40)
    assert res.window_summary.missing_face_percentage == pytest.approx(0.0)


def test_rule_classifier_all_states_unknown_and_hysteresis() -> None:
    cfg = TemporalConfig(
        min_valid_observation_ms=10_000,
        escalation_persistence_ms=1_000,
        recovery_persistence_ms=2_000,
        possible_sleep_persistence_ms=0,
    )
    classifier = RuleClassifier(config=cfg)

    def make_summary(
        ts: int,
        perclos: float | None = 2.0,
        valid_ms: int = 20_000,
        missing_pct: float = 0.0,
        since_face: int = 0,
        active_close_ms: int = 0,
        prolonged_count: int = 0,
        yawns: int = 0,
        nods: int = 0,
        avg_blink_ms: float | None = 150.0,
    ) -> WindowSummary:
        return WindowSummary(
            timestamp_ms=ts,
            window_duration_ms=30_000,
            average_ear=0.35,
            average_mar=0.02,
            perclos=perclos,
            blink_count=5,
            blink_rate_per_min=15.0,
            average_blink_duration_ms=avg_blink_ms,
            prolonged_closure_count=prolonged_count,
            active_closure_duration_ms=active_close_ms,
            possible_yawn_count=yawns,
            head_nod_count=nods,
            active_head_down_ms=0,
            mean_pitch_deviation_deg=0.0,
            mean_abs_yaw_deviation_deg=0.0,
            mean_abs_roll_deviation_deg=0.0,
            valid_observation_ms=valid_ms,
            missing_face_ms=0,
            missing_face_percentage=missing_pct,
            time_since_last_face_ms=since_face,
        )

    # 1. Insufficient observation -> UNKNOWN
    r_unk = classifier.classify(make_summary(ts=2_000, perclos=None, valid_ms=2_000))
    assert r_unk.state == AlertnessState.UNKNOWN

    # 2. Sufficient alert observation -> ALERT
    r_alert = classifier.classify(make_summary(ts=10_000, perclos=3.0))
    assert r_alert.state == AlertnessState.ALERT

    # 3. Hysteresis: brief 500ms SLIGHTLY_DROWSY spike stays ALERT, then transitions after >= 1000ms
    r_blip = classifier.classify(make_summary(ts=11_000, perclos=18.0))
    assert r_blip.raw_candidate_state == AlertnessState.SLIGHTLY_DROWSY
    assert r_blip.state == AlertnessState.ALERT  # stabilized!

    r_slight = classifier.classify(make_summary(ts=12_100, perclos=18.0))
    assert r_slight.state == AlertnessState.SLIGHTLY_DROWSY

    # 4. Escalate to HIGHLY_DROWSY after persistence >= 1000ms
    assert classifier.classify(make_summary(ts=13_000, perclos=35.0, prolonged_count=2)).state == AlertnessState.SLIGHTLY_DROWSY
    r_high = classifier.classify(make_summary(ts=14_100, perclos=35.0, prolonged_count=2))
    assert r_high.state == AlertnessState.HIGHLY_DROWSY

    # 5. Single short closed-eye frame (active_close_ms=40ms) NEVER triggers POSSIBLE_SLEEP
    r_one_frame = classifier.classify(make_summary(ts=15_000, perclos=5.0, active_close_ms=40))
    assert r_one_frame.raw_candidate_state != AlertnessState.POSSIBLE_SLEEP
    assert r_one_frame.state != AlertnessState.POSSIBLE_SLEEP

    # 6. Sustained eye closure >= 2.5s -> POSSIBLE_SLEEP
    r_sleep = classifier.classify(make_summary(ts=18_000, perclos=35.0, active_close_ms=2_600))
    assert r_sleep.state == AlertnessState.POSSIBLE_SLEEP
    assert "Continuous eye closure" in r_sleep.explanation

    # 7. Missing face too long -> returns to UNKNOWN instead of keeping POSSIBLE_SLEEP
    r_lost = classifier.classify(make_summary(ts=22_000, since_face=4_000, missing_pct=60.0))
    assert r_lost.state == AlertnessState.UNKNOWN


def test_pipeline_end_to_end_synthetic_progression() -> None:
    base = _baseline(ear=0.40, mar=0.01, pitch=-10.0)
    pipeline = TemporalAnalysisPipeline(baseline=base)

    # First 5s (500ms steps): insufficient observation (<10s) -> UNKNOWN
    for t in range(0, 5_500, 500):
        res = pipeline.process(_features(t, ear=0.40, mar=0.01, pitch=-10.0))
        assert res.classification.state == AlertnessState.UNKNOWN

    # Up to 12s alert with one normal 160ms blink at 10500..10660 -> ALERT
    for t in range(6_000, 10_500, 500):
        pipeline.process(_features(t, ear=0.40))
    pipeline.process(_features(10_500, ear=0.14))
    res_alert = pipeline.process(_features(10_660, ear=0.40))
    for t in range(11_000, 13_000, 500):
        res_alert = pipeline.process(_features(t, ear=0.40))
    assert res_alert.window_summary.blink_count == 1
    assert res_alert.classification.state == AlertnessState.ALERT

    # Single closed frame at 13_200 must stay ALERT (never POSSIBLE_SLEEP)
    res_single_closed = pipeline.process(_features(13_200, ear=0.12))
    assert res_single_closed.classification.state == AlertnessState.ALERT
    pipeline.process(_features(13_350, ear=0.40))

    # Sustained eye closure from 14_000 to 16_700 (2.7s) -> POSSIBLE_SLEEP
    for t in range(14_000, 17_000, 300):
        res_sleep = pipeline.process(_features(t, ear=0.12))
    assert res_sleep.classification.state == AlertnessState.POSSIBLE_SLEEP
