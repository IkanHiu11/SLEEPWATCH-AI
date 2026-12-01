"""Live webcam demonstration for SLEEPWATCH AI Phase 3 (Temporal Analysis & Rule Classifier)."""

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

from sleepwatch.calibration import CalibrationBaseline, CalibrationError, load_calibration
from sleepwatch.classification import AlertnessState
from sleepwatch.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CAMERA_INDEX,
    SleepWatchConfig,
    VideoConfig,
)
from sleepwatch.face_landmarker import FaceLandmarkerWrapper, draw_face_landmarks
from sleepwatch.features import FeatureExtractor
from sleepwatch.temporal import TemporalAnalysisPipeline, TemporalPipelineResult
from sleepwatch.video_io import VideoInput

WINDOW_NAME = "SLEEPWATCH AI - Phase 3 Temporal Alertness Monitor"

_STATE_COLORS_BGR: dict[AlertnessState, tuple[int, int, int]] = {
    AlertnessState.ALERT: (0, 220, 0),
    AlertnessState.SLIGHTLY_DROWSY: (0, 220, 255),
    AlertnessState.HIGHLY_DROWSY: (0, 140, 255),
    AlertnessState.POSSIBLE_SLEEP: (0, 0, 255),
    AlertnessState.UNKNOWN: (180, 180, 180),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time temporal window analysis and rule-based alertness classification."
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
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to neutral calibration JSON (default: {DEFAULT_CALIBRATION_PATH})",
    )
    parser.add_argument(
        "--require-calibration",
        action="store_true",
        help="Exit with an error if the calibration JSON file cannot be loaded.",
    )
    return parser.parse_args()


def _fmt_float(value: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    return f"{value:{fmt}}{suffix}" if value is not None else "N/A"


def _load_optional_baseline(path: Path, required: bool) -> CalibrationBaseline | None:
    try:
        baseline = load_calibration(path)
        print(
            f"[OK] Loaded neutral calibration from {path}\n"
            f"     Baseline EAR={baseline.ear:.3f}, MAR={baseline.mar:.3f}, "
            f"Pitch={baseline.pitch:+.1f} deg, Yaw={baseline.yaw:+.1f} deg"
        )
        return baseline
    except (FileNotFoundError, CalibrationError) as exc:
        if required:
            raise
        print(
            f"[WARN] Could not load calibration ({exc}). "
            "Using default uncalibrated fallback thresholds."
        )
        return None


def _draw_overlay(
    frame,
    fps: float,
    result: TemporalPipelineResult,
    is_calibrated: bool,
) -> None:
    """Draw Phase 3 temporal metrics, alertness state, and evidence explanation."""
    feats = result.features
    summary = result.window_summary
    cls = result.classification
    state_color = _STATE_COLORS_BGR[cls.state]

    cv2.rectangle(frame, (8, 8), (632, 265), (20, 20, 20), -1)

    face_text = "Face: DETECTED" if feats.face_detected else "Face: NOT DETECTED"
    face_color = (0, 220, 0) if feats.face_detected else (0, 0, 255)
    calib_text = "Calibrated" if is_calibrated else "Uncalibrated"
    cv2.putText(frame, f"FPS: {fps:5.1f}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, face_text, (145, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, face_color, 2)
    cv2.putText(frame, calib_text, (430, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 255), 1)

    # Alertness state banner
    cv2.putText(
        frame,
        f"State: {cls.state.value}",
        (18, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        state_color,
        2,
    )
    if cls.state != AlertnessState.UNKNOWN:
        cv2.putText(
            frame,
            f"Rule confidence: {cls.confidence:.2f}",
            (390, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 210, 210),
            1,
        )

    # Frame geometric metrics
    cv2.putText(
        frame,
        f"EAR: {_fmt_float(feats.average_ear)} | MAR: {_fmt_float(feats.mar)}",
        (18, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 255, 210),
        1,
    )
    cv2.putText(
        frame,
        (
            f"Pitch: {_fmt_float(feats.pitch, '+.1f', 'd')} | "
            f"Yaw: {_fmt_float(feats.yaw, '+.1f', 'd')} | "
            f"Roll: {_fmt_float(feats.roll, '+.1f', 'd')}"
        ),
        (260, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 220, 175),
        1,
    )

    # Rolling window indicators
    perclos_str = f"{summary.perclos:.1f}%" if summary.perclos is not None else "N/A"
    win_s = summary.window_duration_ms / 1000.0
    obs_s = summary.valid_observation_ms / 1000.0
    cv2.putText(
        frame,
        (
            f"PERCLOS ({win_s:.0f}s): {perclos_str} | "
            f"Valid Obs: {obs_s:.1f}s | Missing: {summary.missing_face_percentage:.0f}%"
        ),
        (18, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 235, 235),
        1,
    )
    cv2.putText(
        frame,
        (
            f"Blinks: {summary.blink_count} | "
            f"Possible Yawns: {summary.possible_yawn_count} | "
            f"Head Nods: {summary.head_nod_count}"
        ),
        (18, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 235, 235),
        1,
    )
    cv2.putText(
        frame,
        (
            f"Active Eye Closure: {summary.active_closure_duration_ms / 1000.0:.2f}s | "
            f"Prolonged Closures: {summary.prolonged_closure_count}"
        ),
        (18, 174),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 215, 215),
        1,
    )

    # Evidence explanation
    cv2.putText(
        frame,
        f"Evidence: {cls.explanation[:68]}",
        (18, 204),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 190),
        1,
    )
    if len(cls.explanation) > 68:
        cv2.putText(
            frame,
            f"          {cls.explanation[68:136]}",
            (18, 224),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 190),
            1,
        )

    cv2.putText(
        frame,
        "Non-medical alertness estimate | Press Q or ESC to quit",
        (18, 252),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 210, 255),
        1,
    )


def main() -> int:
    args = parse_args()
    baseline = _load_optional_baseline(args.calibration, required=args.require_calibration)
    source: int | Path = args.video if args.video is not None else args.camera_index
    config = SleepWatchConfig(video=VideoConfig(source=source))

    extractor = FeatureExtractor()
    pipeline = TemporalAnalysisPipeline(baseline=baseline, config=config.temporal)

    total_frames = 0
    smoothed_fps = 0.0
    prev_tick = time.perf_counter()
    start_tick = prev_tick
    last_result: TemporalPipelineResult | None = None

    print(f"Opening video source: {config.video.source}")
    print("Note: Initial ~10s gathers observation window before leaving UNKNOWN state.")
    print("Press Q or ESC to quit.")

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
                last_result = pipeline.process(features)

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
                    result=last_result,
                    is_calibrated=(baseline is not None),
                )

                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("Exit key pressed. Closing...")
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("Window closed by user. Releasing resources...")
                    break
    finally:
        cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start_tick, 1e-6)
    print("\n=== Phase 3 Temporal Analysis Summary ===")
    print(f"Frames processed : {total_frames}")
    print(f"Average FPS      : {total_frames / elapsed:.1f}")
    if last_result is not None:
        s = last_result.window_summary
        c = last_result.classification
        perclos_disp = f"{s.perclos:.1f}%" if s.perclos is not None else "N/A"
        print(f"Final State      : {c.state.value} ({c.explanation})")
        print(
            f"Final Window     : PERCLOS={perclos_disp}, Blinks={s.blink_count}, "
            f"Possible Yawns={s.possible_yawn_count}, Head Nods={s.head_nod_count}"
        )
    print("Resources released cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
