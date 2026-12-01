"""Live webcam demonstration for SLEEPWATCH AI Phase 2 (EAR, MAR, Head Pose & Calibration)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.calibration import (
    CalibrationBaseline,
    CalibrationError,
    NeutralCalibrator,
    finalize_calibration,
)
from sleepwatch.config import (
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_CALIBRATION_MIN_SAMPLES,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CAMERA_INDEX,
    SleepWatchConfig,
    VideoConfig,
)
from sleepwatch.face_landmarker import FaceLandmarkerWrapper, draw_face_landmarks
from sleepwatch.features import FeatureExtractor, FrameFeatures
from sleepwatch.video_io import VideoInput

WINDOW_NAME = "SLEEPWATCH AI - Phase 2 Geometric Features & Calibration"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display real-time EAR, MAR, head pose, and run neutral-face calibration."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Webcam device index (default: {DEFAULT_CAMERA_INDEX})",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional recorded video file instead of live webcam.",
    )
    parser.add_argument(
        "--calibration-output",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to save calibration JSON (default: {DEFAULT_CALIBRATION_PATH})",
    )
    parser.add_argument(
        "--calibration-seconds",
        type=float,
        default=DEFAULT_CALIBRATION_DURATION_SEC,
        help=f"Calibration collection duration in seconds (default: {DEFAULT_CALIBRATION_DURATION_SEC})",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_CALIBRATION_MIN_SAMPLES,
        help=f"Minimum accepted frames required for calibration (default: {DEFAULT_CALIBRATION_MIN_SAMPLES})",
    )
    return parser.parse_args()


def _fmt_float(value: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    return f"{value:{fmt}}{suffix}" if value is not None else "N/A"


def _draw_overlay(
    frame,
    fps: float,
    features: FrameFeatures,
    calibrator: NeutralCalibrator,
    baseline: CalibrationBaseline | None,
    calibration_error: str | None,
) -> None:
    """Draw geometric measurements and calibration progress without any drowsiness labels."""
    cv2.rectangle(frame, (8, 8), (520, 315), (20, 20, 20), -1)

    status_text = "Face: DETECTED" if features.face_detected else "Face: NOT DETECTED"
    status_color = (0, 220, 0) if features.face_detected else (0, 0, 255)
    cv2.putText(frame, f"FPS: {fps:5.1f}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    cv2.putText(frame, status_text, (165, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2)

    cv2.putText(
        frame,
        f"Left EAR : {_fmt_float(features.left_ear)} | Right EAR: {_fmt_float(features.right_ear)}",
        (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
    )
    cv2.putText(
        frame,
        f"Avg EAR  : {_fmt_float(features.average_ear)} | MAR: {_fmt_float(features.mar)}",
        (18, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (180, 255, 200),
        1,
    )
    cv2.putText(
        frame,
        (
            f"Pitch: {_fmt_float(features.pitch, '+.1f', ' deg')} | "
            f"Yaw: {_fmt_float(features.yaw, '+.1f', ' deg')} | "
            f"Roll: {_fmt_float(features.roll, '+.1f', ' deg')}"
        ),
        (18, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 220, 170),
        1,
    )

    if calibrator.is_active:
        remaining = calibrator.remaining_seconds(features.timestamp_ms)
        sample_progress = calibrator.sample_progress_ratio()
        cv2.putText(
            frame,
            "CALIBRATING - Keep neutral face:",
            (18, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            "- Eyes naturally open  - Mouth closed",
            (18, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 245, 255),
            1,
        )
        cv2.putText(
            frame,
            "- Look directly at camera  - Head steady",
            (18, 174),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 245, 255),
            1,
        )
        cv2.putText(
            frame,
            (
                f"Accepted: {calibrator.accepted_count}/{calibrator.min_samples}+ | "
                f"Rejected: {calibrator.rejected_count} | {remaining:.1f}s left"
            ),
            (18, 198),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 255),
            1,
        )

        bar_x, bar_y, bar_w, bar_h = 18, 208, 460, 14
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
        fill_w = int(bar_w * sample_progress)
        bar_color = (0, 220, 100) if calibrator.accepted_count >= calibrator.min_samples else (0, 220, 220)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

        if calibrator.last_rejection_reason is not None:
            cv2.putText(
                frame,
                f"Rejected: {calibrator.last_rejection_reason}",
                (18, 244),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (80, 140, 255),
                1,
            )
        else:
            cv2.putText(
                frame,
                "Status: Accepting neutral sample",
                (18, 244),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (120, 255, 120),
                1,
            )
    elif calibration_error is not None:
        cv2.putText(
            frame,
            "Calibration REJECTED (file not saved):",
            (18, 142),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (80, 80, 255),
            1,
        )
        cv2.putText(
            frame,
            calibration_error[:62],
            (18, 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (170, 170, 255),
            1,
        )
        cv2.putText(
            frame,
            "Keep eyes open, mouth closed, look at camera & press C.",
            (18, 194),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 0),
            1,
        )
    elif baseline is not None:
        cv2.putText(
            frame,
            f"Baseline Saved (accepted={baseline.sample_count}, rejected={baseline.rejected_count}):",
            (18, 142),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 255, 120),
            1,
        )
        cv2.putText(
            frame,
            f"  Median EAR: {baseline.ear:.3f} | Median MAR: {baseline.mar:.3f}",
            (18, 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 255, 220),
            1,
        )
        cv2.putText(
            frame,
            f"  Pitch: {baseline.pitch:+.1f} | Yaw: {baseline.yaw:+.1f} | Roll: {baseline.roll:+.1f} deg",
            (18, 194),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 255, 220),
            1,
        )
        cv2.putText(
            frame,
            "Press C anytime to recalibrate.",
            (18, 224),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (200, 230, 200),
            1,
        )
    else:
        cv2.putText(
            frame,
            "Calibration: Not run yet.",
            (18, 142),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            frame,
            "Eyes open, mouth closed, look at camera & press C.",
            (18, 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 0),
            1,
        )

    cv2.putText(
        frame,
        "Controls: C = Calibrate Neutral Face | Q / ESC = Quit",
        (18, 296),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 0),
        1,
    )


def main() -> int:
    args = parse_args()
    source: int | Path = args.video if args.video is not None else args.camera_index
    config = SleepWatchConfig(video=VideoConfig(source=source))

    extractor = FeatureExtractor()
    calibrator = NeutralCalibrator(
        target_duration_sec=args.calibration_seconds,
        min_samples=args.min_samples,
        quality_config=config.calibration_quality,
    )
    baseline: CalibrationBaseline | None = None
    calibration_error: str | None = None

    total_frames = 0
    detected_frames = 0
    valid_feature_frames = 0
    smoothed_fps = 0.0
    prev_tick = time.perf_counter()
    start_tick = prev_tick

    print(f"Opening video source: {config.video.source}")
    print("Controls: Press C to start neutral calibration | Press Q or ESC to quit.")

    try:
        with (
            VideoInput(
                source=config.video.source,
                width=config.video.frame_width,
                height=config.video.frame_height,
            ) as video,
            FaceLandmarkerWrapper(config.landmarker) as landmarker,
        ):
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

            for frame in video:
                total_frames += 1
                now_tick = time.perf_counter()
                dt = now_tick - prev_tick
                prev_tick = now_tick
                instant_fps = (1.0 / dt) if dt > 0 else 0.0
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.85 * smoothed_fps + 0.15 * instant_fps)
                )

                detection = landmarker.detect_video(frame.rgb_frame, frame.timestamp_ms)
                features = extractor.extract(
                    detection,
                    frame_width=frame.width,
                    frame_height=frame.height,
                )

                if features.face_detected:
                    detected_frames += 1
                if features.is_complete:
                    valid_feature_frames += 1

                if calibrator.is_active:
                    calibrator.add_sample(features)
                    if calibrator.is_duration_complete(features.timestamp_ms):
                        try:
                            baseline = finalize_calibration(
                                calibrator,
                                args.calibration_output,
                            )
                            calibration_error = None
                            print(
                                "\n[CALIBRATION OK] Saved neutral baseline to: "
                                f"{args.calibration_output}\n"
                                f"  Accepted: {baseline.sample_count} | "
                                f"Rejected: {baseline.rejected_count} | "
                                f"Duration: {baseline.duration_seconds:.1f}s\n"
                                f"  Median EAR: {baseline.ear:.3f}, Median MAR: {baseline.mar:.3f}\n"
                                f"  Median Pitch: {baseline.pitch:+.1f} deg, "
                                f"Yaw: {baseline.yaw:+.1f} deg, Roll: {baseline.roll:+.1f} deg"
                            )
                        except CalibrationError as exc:
                            calibration_error = str(exc)
                            breakdown = calibrator.rejection_counts
                            calibrator.reset()
                            print(f"\n[CALIBRATION FAILED] {calibration_error}")
                            if breakdown:
                                print(f"  Rejection breakdown: {breakdown}")

                display_frame = draw_face_landmarks(
                    frame.bgr_frame,
                    detection,
                    draw_tesselation=False,
                    draw_contours=True,
                    draw_irises=True,
                )
                _draw_overlay(
                    display_frame,
                    fps=smoothed_fps,
                    features=features,
                    calibrator=calibrator,
                    baseline=baseline,
                    calibration_error=calibration_error,
                )

                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("c"), ord("C")):
                    calibration_error = None
                    calibrator.start(start_timestamp_ms=frame.timestamp_ms)
                    print(
                        f"\n[CALIBRATION STARTED] Keep eyes open, mouth closed, "
                        f"look at camera for {calibrator.target_duration_sec:.1f}s..."
                    )
                elif key in (ord("q"), ord("Q"), 27):
                    print("Exit key pressed. Closing...")
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("Window closed by user. Releasing resources...")
                    break
    finally:
        cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start_tick, 1e-6)
    print("\n=== Phase 2 Feature & Calibration Summary ===")
    print(f"Frames processed       : {total_frames}")
    print(f"Average FPS            : {total_frames / elapsed:.1f}")
    print(f"Frames face detected   : {detected_frames}")
    print(f"Frames complete metrics: {valid_feature_frames}")
    if baseline is not None:
        print(
            f"Saved baseline         : EAR={baseline.ear:.3f}, MAR={baseline.mar:.3f}, "
            f"Pitch={baseline.pitch:+.1f}, Yaw={baseline.yaw:+.1f}, Roll={baseline.roll:+.1f} "
            f"(accepted={baseline.sample_count}, rejected={baseline.rejected_count})"
        )
    else:
        print("Saved baseline         : None (calibration not completed)")
    print("Resources released cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
