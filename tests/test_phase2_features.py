"""Automated unit tests for Phase 2 geometric features and calibration (no webcam required)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sleepwatch.calibration import (
    CalibrationBaseline,
    CalibrationError,
    NeutralCalibrator,
    finalize_calibration,
    load_calibration,
    save_calibration,
)
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    CalibrationQualityConfig,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import (
    FeatureExtractor,
    FrameFeatures,
    calculate_ear,
    calculate_eye_features,
    calculate_mar,
    calculate_mouth_features,
    estimate_head_pose,
)
from sleepwatch.features.head_pose import CANONICAL_3D_FACE_MODEL


def _blank_landmarks(count: int = 478) -> list[LandmarkPoint]:
    return [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(count)]


def _set_point(landmarks: list[LandmarkPoint], index: int, x: float, y: float, z: float = 0.0) -> None:
    landmarks[index] = LandmarkPoint(x=x, y=y, z=z)


def _populate_synthetic_eye(
    landmarks: list[LandmarkPoint],
    indices: tuple[int, int, int, int, int, int],
    cx: float,
    cy: float,
    half_width: float,
    half_height: float,
) -> None:
    """Populate 6 eye points with exact horizontal=2*half_width and verticals=2*half_height."""
    p1, p2, p3, p4, p5, p6 = indices
    _set_point(landmarks, p1, cx - half_width, cy)
    _set_point(landmarks, p2, cx - half_width * 0.4, cy - half_height)
    _set_point(landmarks, p3, cx + half_width * 0.4, cy - half_height)
    _set_point(landmarks, p4, cx + half_width, cy)
    _set_point(landmarks, p5, cx + half_width * 0.4, cy + half_height)
    _set_point(landmarks, p6, cx - half_width * 0.4, cy + half_height)


def _populate_synthetic_mouth(
    landmarks: list[LandmarkPoint],
    cx: float = 0.5,
    cy: float = 0.7,
    half_width: float = 0.1,
    half_height: float = 0.05,
) -> None:
    """Populate mouth corners and 3 inner-lip vertical pairs with exact MAR = half_height / half_width."""
    _set_point(landmarks, 61, cx - half_width, cy)
    _set_point(landmarks, 291, cx + half_width, cy)
    _set_point(landmarks, 82, cx - half_width * 0.3, cy - half_height)
    _set_point(landmarks, 87, cx - half_width * 0.3, cy + half_height)
    _set_point(landmarks, 13, cx, cy - half_height)
    _set_point(landmarks, 14, cx, cy + half_height)
    _set_point(landmarks, 312, cx + half_width * 0.3, cy - half_height)
    _set_point(landmarks, 317, cx + half_width * 0.3, cy + half_height)


def _populate_projected_head_pose(
    landmarks: list[LandmarkPoint],
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    width: int = 640,
    height: int = 480,
) -> None:
    """Project CANONICAL_3D_FACE_MODEL at known Euler angles into normalized landmarks."""
    # Compose R = Rz(roll) @ Ry(yaw) @ Rx(pitch) matching _rotation_matrix_to_euler_degrees
    rx, ry, rz = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    Rx = np.array(
        [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]],
        dtype=np.float64,
    )
    Ry = np.array(
        [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]],
        dtype=np.float64,
    )
    Rz = np.array(
        [[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    rot_mat = Rz @ Ry @ Rx
    rvec, _ = cv2.Rodrigues(rot_mat)
    tvec = np.array([[0.0], [0.0], [1800.0]], dtype=np.float64)
    cam = np.array(
        [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(CANONICAL_3D_FACE_MODEL, rvec, tvec, cam, np.zeros((4, 1)))
    pts = projected.reshape(-1, 2)
    for lm_idx, (px, py) in zip(HEAD_POSE_LANDMARK_INDICES, pts):
        _set_point(landmarks, lm_idx, float(px) / width, float(py) / height)


def test_calculate_ear_known_coordinates_and_left_right_average() -> None:
    landmarks = _blank_landmarks()
    # Right eye open: width=0.10, height=0.03 -> EAR = 0.30
    _populate_synthetic_eye(landmarks, RIGHT_EYE_EAR_INDICES, cx=0.35, cy=0.40, half_width=0.05, half_height=0.015)
    # Left eye half-closed: width=0.10, height=0.01 -> EAR = 0.10
    _populate_synthetic_eye(landmarks, LEFT_EYE_EAR_INDICES, cx=0.65, cy=0.40, half_width=0.05, half_height=0.005)

    right_ear = calculate_ear(landmarks, RIGHT_EYE_EAR_INDICES)
    left_ear = calculate_ear(landmarks, LEFT_EYE_EAR_INDICES)
    assert right_ear == pytest.approx(0.30, abs=1e-6)
    assert left_ear == pytest.approx(0.10, abs=1e-6)

    eye_feats = calculate_eye_features(landmarks)
    assert eye_feats.valid is True
    assert eye_feats.right_ear == pytest.approx(0.30, abs=1e-6)
    assert eye_feats.left_ear == pytest.approx(0.10, abs=1e-6)
    assert eye_feats.average_ear == pytest.approx(0.20, abs=1e-6)


def test_ear_invalid_landmarks_and_zero_distance() -> None:
    assert calculate_ear([]) is None
    assert calculate_ear([LandmarkPoint(0.1, 0.2, 0.0)] * 10) is None

    # Zero horizontal distance between corners 33 and 133
    landmarks = _blank_landmarks()
    _populate_synthetic_eye(landmarks, RIGHT_EYE_EAR_INDICES, cx=0.5, cy=0.5, half_width=0.0, half_height=0.02)
    assert calculate_ear(landmarks, RIGHT_EYE_EAR_INDICES) is None

    # NaN coordinate
    landmarks_nan = _blank_landmarks()
    _populate_synthetic_eye(landmarks_nan, RIGHT_EYE_EAR_INDICES, cx=0.4, cy=0.4, half_width=0.05, half_height=0.015)
    _set_point(landmarks_nan, 160, float("nan"), 0.4)
    assert calculate_ear(landmarks_nan, RIGHT_EYE_EAR_INDICES) is None

    with pytest.raises(ValueError, match="6 landmark indices"):
        calculate_ear(landmarks, eye_indices=(1, 2, 3))


def test_calculate_mar_known_coordinates_and_zero_width_handling() -> None:
    landmarks = _blank_landmarks()
    # Closed mouth (height = 0) -> MAR = 0.0
    _populate_synthetic_mouth(landmarks, half_width=0.10, half_height=0.0)
    assert calculate_mar(landmarks) == pytest.approx(0.0, abs=1e-6)

    # Wide open mouth: width=0.20, height=0.12 -> MAR = 0.60
    _populate_synthetic_mouth(landmarks, half_width=0.10, half_height=0.06)
    mouth_feats = calculate_mouth_features(landmarks)
    assert mouth_feats.valid is True
    assert mouth_feats.mar == pytest.approx(0.60, abs=1e-6)

    # Zero mouth width -> None safely
    _populate_synthetic_mouth(landmarks, half_width=0.0, half_height=0.05)
    zero_feats = calculate_mouth_features(landmarks)
    assert zero_feats.valid is False
    assert zero_feats.mar is None

    # Empty / short landmarks -> None safely
    assert calculate_mar([]) is None
    assert calculate_mar(_blank_landmarks(50)) is None


@pytest.mark.parametrize(
    ("target_pitch", "target_yaw", "target_roll"),
    [
        (0.0, 0.0, 0.0),
        (-20.0, 0.0, 0.0),
        (15.0, -22.0, 12.0),
    ],
)
def test_estimate_head_pose_synthetic_angles(
    target_pitch: float,
    target_yaw: float,
    target_roll: float,
) -> None:
    landmarks = _blank_landmarks()
    _populate_projected_head_pose(landmarks, target_pitch, target_yaw, target_roll, width=640, height=480)
    pose = estimate_head_pose(landmarks, frame_width=640, frame_height=480)
    assert pose.valid is True
    assert pose.pitch == pytest.approx(target_pitch, abs=0.5)
    assert pose.yaw == pytest.approx(target_yaw, abs=0.5)
    assert pose.roll == pytest.approx(target_roll, abs=0.5)


def test_estimate_head_pose_failure_handling() -> None:
    with pytest.raises(ValueError, match="positive"):
        estimate_head_pose(_blank_landmarks(), frame_width=0, frame_height=480)

    empty_pose = estimate_head_pose([], frame_width=640, frame_height=480)
    assert empty_pose.valid is False
    assert empty_pose.pitch is None and empty_pose.yaw is None and empty_pose.roll is None

    # Collapsed identical landmarks -> degenerate_points
    collapsed = _blank_landmarks()
    res = estimate_head_pose(collapsed, frame_width=640, frame_height=480)
    assert res.valid is False
    assert res.reason == "degenerate_points"
    assert res.pitch is None

    # NaN coordinate
    _populate_projected_head_pose(collapsed, 0.0, 0.0, 0.0)
    _set_point(collapsed, 1, float("nan"), 0.5)
    res_nan = estimate_head_pose(collapsed, frame_width=640, frame_height=480)
    assert res_nan.valid is False
    assert res_nan.pitch is None


def test_calibration_median_rejects_blinks_and_invalid_frames(tmp_path: Path) -> None:
    calibrator = NeutralCalibrator(target_duration_sec=5.0, min_samples=5)
    calibrator.start(start_timestamp_ms=1000)

    # Missing face frame should be rejected and counted
    assert calibrator.add_sample(
        FrameFeatures(1100, False, None, None, None, None, None, None, None)
    ) is False

    # Partial invalid frame should be rejected and counted
    assert calibrator.add_sample(
        FrameFeatures(1200, True, 0.30, 0.30, 0.30, 0.05, None, 0.0, 0.0)
    ) is False

    # 5 neutral samples + 2 closed-eye blink frames -> blinks must now be REJECTED
    samples = [
        (1300, 0.30, 0.02, -2.0, 1.0, 0.5, True),
        (2000, 0.31, 0.03, -1.5, 1.2, 0.4, True),
        (3000, 0.08, 0.02, -2.0, 1.0, 0.5, False),  # closed eyes -> rejected
        (4000, 0.29, 0.02, -2.5, 0.8, 0.6, True),
        (5000, 0.30, 0.03, -2.0, 1.1, 0.5, True),
        (5500, 0.09, 0.02, -2.0, 1.0, 0.5, False),  # closed eyes -> rejected
        (6200, 0.30, 0.02, -1.8, 1.0, 0.5, True),
    ]
    for ts, ear, mar, pitch, yaw, roll, expected_accept in samples:
        accepted = calibrator.add_sample(
            FrameFeatures(ts, True, ear, ear, ear, mar, pitch, yaw, roll)
        )
        assert accepted is expected_accept

    assert calibrator.accepted_count == 5
    assert calibrator.rejected_count == 4
    assert calibrator.total_evaluated_count == 9
    assert calibrator.progress_ratio() == pytest.approx(1.0)
    assert calibrator.is_duration_complete(6200) is True

    baseline = calibrator.build_baseline()
    assert baseline.version == CALIBRATION_SCHEMA_VERSION
    assert baseline.sample_count == 5
    assert baseline.rejected_count == 4
    assert baseline.ear == pytest.approx(0.30, abs=1e-6)
    assert baseline.mar == pytest.approx(0.02, abs=1e-6)
    assert baseline.pitch == pytest.approx(-2.0, abs=1e-6)
    assert baseline.yaw == pytest.approx(1.0, abs=1e-6)
    assert baseline.roll == pytest.approx(0.5, abs=1e-6)

    # Save & load round-trip without storing any images
    out_file = save_calibration(baseline, tmp_path / "calib.json")
    raw_json = json.loads(out_file.read_text(encoding="utf-8"))
    assert "image" not in raw_json and "frame" not in raw_json

    loaded = load_calibration(out_file)
    assert loaded == baseline


def test_calibration_rejects_closed_eyes_open_mouth_and_non_finite() -> None:
    calibrator = NeutralCalibrator(target_duration_sec=5.0, min_samples=3)
    calibrator.start(start_timestamp_ms=0)

    # 1. Valid neutral sample with realistic laptop pitch (-13.6 deg) and mild eye asymmetry
    assert calibrator.add_sample(
        FrameFeatures(100, True, 0.25, 0.33, 0.29, 0.01, -13.6, -3.3, -2.9)
    ) is True
    assert calibrator.last_rejection_reason is None

    # 2. Closed eyes (like Attempt 2 EAR=0.146) -> rejected
    assert calibrator.add_sample(
        FrameFeatures(700, True, 0.146, 0.146, 0.146, 0.008, -13.0, -3.0, -2.0)
    ) is False
    assert calibrator.last_rejection_reason is not None
    assert "Eyes closed" in calibrator.last_rejection_reason

    # 3. Single-eye wink -> rejected
    assert calibrator.add_sample(
        FrameFeatures(1300, True, 0.08, 0.35, 0.215, 0.01, -13.0, -3.0, -2.0)
    ) is False
    assert "Eyes closed" in (calibrator.last_rejection_reason or "")

    # 4. Open mouth (like Attempts 3 & 4 MAR=0.225) -> rejected
    assert calibrator.add_sample(
        FrameFeatures(1900, True, 0.40, 0.40, 0.40, 0.225, -13.0, -3.0, -2.0)
    ) is False
    assert "Mouth open" in (calibrator.last_rejection_reason or "")

    # 5. Non-finite (NaN / inf) measurements -> rejected
    assert calibrator.add_sample(
        FrameFeatures(2500, True, float("nan"), 0.35, 0.35, 0.01, -13.0, -3.0, -2.0)
    ) is False
    assert "non-finite" in (calibrator.last_rejection_reason or "").lower()

    assert calibrator.add_sample(
        FrameFeatures(3100, True, 0.35, 0.35, 0.35, float("inf"), -13.0, -3.0, -2.0)
    ) is False

    # 6. Head turned sharply away -> rejected
    assert calibrator.add_sample(
        FrameFeatures(3700, True, 0.35, 0.35, 0.35, 0.01, -10.0, 32.0, 0.0)
    ) is False
    assert "Look straight" in (calibrator.last_rejection_reason or "")

    assert calibrator.accepted_count == 1
    assert calibrator.rejected_count == 6


def test_calibration_rejects_instability_and_resets_counters() -> None:
    calibrator = NeutralCalibrator(
        target_duration_sec=5.0,
        min_samples=3,
        quality_config=CalibrationQualityConfig(max_ear_delta=0.05, max_ear_std=0.04),
    )
    calibrator.start(start_timestamp_ms=0)

    # Frame-to-frame jump > 0.05 within 100ms -> spike rejected
    assert calibrator.add_sample(
        FrameFeatures(100, True, 0.38, 0.38, 0.38, 0.01, -10.0, 0.0, 0.0)
    ) is True
    assert calibrator.add_sample(
        FrameFeatures(150, True, 0.26, 0.26, 0.26, 0.01, -10.0, 0.0, 0.0)
    ) is False
    assert "Unstable" in (calibrator.last_rejection_reason or "")

    # Restarting calibration clears previous accepted/rejected counts cleanly
    calibrator.start(start_timestamp_ms=2000)
    assert calibrator.accepted_count == 0
    assert calibrator.rejected_count == 0
    assert calibrator.last_rejection_reason is None

    # Slow drift (>600ms apart so frame-delta check passes, but session std > 0.04 fails)
    for ts, ear in ((2000, 0.22), (2700, 0.30), (3400, 0.42), (4100, 0.23)):
        assert calibrator.add_sample(
            FrameFeatures(ts, True, ear, ear, ear, 0.01, -10.0, 0.0, 0.0)
        ) is True

    with pytest.raises(CalibrationError, match="unstable"):
        calibrator.build_baseline()


def test_calibration_only_saves_on_success(tmp_path: Path) -> None:
    out_path = tmp_path / "neutral_baseline.json"
    calibrator = NeutralCalibrator(target_duration_sec=5.0, min_samples=5)
    calibrator.start(start_timestamp_ms=0)

    # Feed only closed-eye and open-mouth samples (0 accepted)
    for i in range(6):
        calibrator.add_sample(
            FrameFeatures(i * 1000, True, 0.14, 0.14, 0.14, 0.22, -10.0, 0.0, 0.0)
        )

    with pytest.raises(CalibrationError, match="only 0 accepted"):
        finalize_calibration(calibrator, out_path)
    assert not out_path.exists()

    # Now run a valid calibration -> JSON should be written
    calibrator.start(start_timestamp_ms=10000)
    for i in range(6):
        calibrator.add_sample(
            FrameFeatures(10000 + i * 1000, True, 0.39, 0.39, 0.39, 0.008, -12.0, -2.0, -1.0)
        )
    assert calibrator.progress_ratio() == pytest.approx(1.0)
    saved_baseline = finalize_calibration(calibrator, out_path)
    assert out_path.exists()
    assert load_calibration(out_path) == saved_baseline


def test_calibration_quality_config_validation() -> None:
    with pytest.raises(ValueError, match="min_ear"):
        CalibrationQualityConfig(min_ear=0.0)
    with pytest.raises(ValueError, match="min_single_eye_ear"):
        CalibrationQualityConfig(min_ear=0.20, min_single_eye_ear=0.25)
    with pytest.raises(ValueError, match="max_mar"):
        CalibrationQualityConfig(max_mar=0.0)


def test_calibration_insufficient_samples_and_validation_errors(tmp_path: Path) -> None:
    calibrator = NeutralCalibrator(target_duration_sec=5.0, min_samples=10)
    calibrator.start(start_timestamp_ms=0)
    calibrator.add_sample(FrameFeatures(1000, True, 0.30, 0.30, 0.30, 0.02, 0.0, 0.0, 0.0))

    with pytest.raises(CalibrationError, match="only 1 accepted neutral samples"):
        calibrator.build_baseline()

    bad_json = tmp_path / "bad_calib.json"
    bad_json.write_text('{"version": "1.0"}', encoding="utf-8")
    with pytest.raises(CalibrationError, match="missing required fields"):
        load_calibration(bad_json)

    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CalibrationError, match="not valid JSON"):
        load_calibration(corrupt_json)

    with pytest.raises(CalibrationError, match="EAR must be > 0"):
        CalibrationBaseline(
            version=CALIBRATION_SCHEMA_VERSION,
            calibrated_at_utc="2026-11-17T00:00:00+00:00",
            sample_count=30,
            duration_seconds=6.0,
            ear=0.0,
            mar=0.02,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
        )


def test_feature_extractor_integration_and_missing_face() -> None:
    extractor = FeatureExtractor()

    missing_detection = FaceLandmarkerOutput(
        timestamp_ms=100,
        face_detected=False,
        num_faces=0,
        faces=[],
    )
    missing_feats = extractor.extract(missing_detection, frame_width=640, frame_height=480)
    assert missing_feats.face_detected is False
    assert missing_feats.is_complete is False
    assert missing_feats.left_ear is None
    assert missing_feats.right_ear is None
    assert missing_feats.average_ear is None
    assert missing_feats.mar is None
    assert missing_feats.pitch is None
    assert missing_feats.yaw is None
    assert missing_feats.roll is None

    # Populate a geometrically consistent 478-landmark synthetic face:
    # First project the 6 head pose points (1, 152, 33, 263, 61, 291), then place
    # the remaining eye & inner-lip points relative to the projected corners.
    landmarks = _blank_landmarks()
    _populate_projected_head_pose(landmarks, pitch_deg=-10.0, yaw_deg=5.0, roll_deg=2.0)

    p33 = landmarks[33]
    eye_w = 0.08
    eye_half_h = 0.012
    _set_point(landmarks, 133, p33.x + eye_w, p33.y)
    _set_point(landmarks, 160, p33.x + eye_w * 0.3, p33.y - eye_half_h)
    _set_point(landmarks, 158, p33.x + eye_w * 0.7, p33.y - eye_half_h)
    _set_point(landmarks, 153, p33.x + eye_w * 0.7, p33.y + eye_half_h)
    _set_point(landmarks, 144, p33.x + eye_w * 0.3, p33.y + eye_half_h)

    p263 = landmarks[263]
    _set_point(landmarks, 362, p263.x - eye_w, p263.y)
    _set_point(landmarks, 385, p263.x - eye_w * 0.7, p263.y - eye_half_h)
    _set_point(landmarks, 387, p263.x - eye_w * 0.3, p263.y - eye_half_h)
    _set_point(landmarks, 373, p263.x - eye_w * 0.3, p263.y + eye_half_h)
    _set_point(landmarks, 380, p263.x - eye_w * 0.7, p263.y + eye_half_h)

    p61, p291 = landmarks[61], landmarks[291]
    mouth_cx = (p61.x + p291.x) / 2.0
    mouth_cy = (p61.y + p291.y) / 2.0
    mouth_w = math.hypot(p291.x - p61.x, p291.y - p61.y)
    mouth_half_h = 0.125 * mouth_w  # vertical = 0.25 * mouth_w -> MAR = 0.25
    _set_point(landmarks, 82, mouth_cx - 0.02, mouth_cy - mouth_half_h)
    _set_point(landmarks, 87, mouth_cx - 0.02, mouth_cy + mouth_half_h)
    _set_point(landmarks, 13, mouth_cx, mouth_cy - mouth_half_h)
    _set_point(landmarks, 14, mouth_cx, mouth_cy + mouth_half_h)
    _set_point(landmarks, 312, mouth_cx + 0.02, mouth_cy - mouth_half_h)
    _set_point(landmarks, 317, mouth_cx + 0.02, mouth_cy + mouth_half_h)

    valid_detection = FaceLandmarkerOutput(
        timestamp_ms=250,
        face_detected=True,
        num_faces=1,
        faces=[DetectedFace(landmarks=landmarks, blendshapes={"eyeBlinkLeft": 0.05})],
    )
    feats = extractor.extract(valid_detection, frame_width=640, frame_height=480)
    assert feats.timestamp_ms == 250
    assert feats.face_detected is True
    assert feats.is_complete is True
    assert feats.average_ear == pytest.approx(0.30, abs=1e-6)
    assert feats.mar == pytest.approx(0.25, abs=1e-6)
    assert feats.pitch == pytest.approx(-10.0, abs=0.5)
    assert feats.yaw == pytest.approx(5.0, abs=0.5)
    assert feats.roll == pytest.approx(2.0, abs=0.5)
