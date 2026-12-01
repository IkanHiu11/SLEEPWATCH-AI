"""Live webcam demonstration for SLEEPWATCH AI Phase 1 (Face Landmarker overlay)."""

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

from sleepwatch.config import DEFAULT_CAMERA_INDEX, SleepWatchConfig, VideoConfig
from sleepwatch.face_landmarker import FaceLandmarkerWrapper, draw_face_landmarks
from sleepwatch.video_io import VideoInput

WINDOW_NAME = "SLEEPWATCH AI - Phase 1 Face Landmarker Demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time MediaPipe Face Landmarker overlay on the webcam."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Webcam device index (default: {DEFAULT_CAMERA_INDEX})",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional auto-exit timeout in seconds (useful for automated checks).",
    )
    return parser.parse_args()


def _draw_hud(
    frame,
    fps: float,
    face_detected: bool,
    landmark_count: int,
    has_matrix: bool,
    blendshapes: dict[str, float],
    display_keys: tuple[str, ...],
) -> None:
    """Draw status text, FPS, and raw blendshape readouts onto the frame."""
    status_text = "Face: DETECTED" if face_detected else "Face: NOT DETECTED"
    status_color = (0, 220, 0) if face_detected else (0, 0, 255)

    cv2.rectangle(frame, (8, 8), (390, 175), (20, 20, 20), -1)
    cv2.putText(frame, f"FPS: {fps:5.1f}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, status_text, (165, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    if face_detected:
        matrix_label = "4x4 OK" if has_matrix else "N/A"
        cv2.putText(
            frame,
            f"Landmarks: {landmark_count} | Pose Matrix: {matrix_label}",
            (18, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (210, 210, 210),
            1,
        )
        cv2.putText(
            frame,
            "Raw Blendshapes (NOT drowsiness prob):",
            (18, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 220, 255),
            1,
        )
        y_offset = 102
        for name in display_keys:
            score = blendshapes.get(name, 0.0)
            cv2.putText(
                frame,
                f"  {name}: {score:.2f}",
                (18, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 230, 230),
                1,
            )
            y_offset += 20
    else:
        cv2.putText(
            frame,
            "Move face into camera view...",
            (18, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 255),
            1,
        )

    cv2.putText(
        frame,
        "Press Q or ESC to quit",
        (10, frame.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
    )


def main() -> int:
    args = parse_args()
    config = SleepWatchConfig(video=VideoConfig(source=args.camera_index))

    total_frames = 0
    detected_frames = 0
    blendshape_frames = 0
    matrix_frames = 0
    smoothed_fps = 0.0
    prev_tick = time.perf_counter()
    start_tick = prev_tick

    print(f"Opening webcam index {config.video.source} ({config.video.frame_width}x{config.video.frame_height})...")
    print("Press Q or ESC in the video window to exit.")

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
                smoothed_fps = instant_fps if smoothed_fps == 0.0 else (0.85 * smoothed_fps + 0.15 * instant_fps)

                detection = landmarker.detect_video(frame.rgb_frame, frame.timestamp_ms)
                display_frame = draw_face_landmarks(frame.bgr_frame, detection)

                primary = detection.primary_face
                if primary is not None:
                    detected_frames += 1
                    if primary.blendshapes:
                        blendshape_frames += 1
                    if primary.transformation_matrix is not None:
                        matrix_frames += 1
                    _draw_hud(
                        display_frame,
                        fps=smoothed_fps,
                        face_detected=True,
                        landmark_count=len(primary.landmarks),
                        has_matrix=primary.transformation_matrix is not None,
                        blendshapes=primary.blendshapes,
                        display_keys=config.display_blendshapes,
                    )
                else:
                    _draw_hud(
                        display_frame,
                        fps=smoothed_fps,
                        face_detected=False,
                        landmark_count=0,
                        has_matrix=False,
                        blendshapes={},
                        display_keys=config.display_blendshapes,
                    )

                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("Exit key pressed. Closing webcam...")
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("Window closed by user. Releasing webcam...")
                    break
                if args.max_seconds is not None and (now_tick - start_tick) >= args.max_seconds:
                    print(f"Reached max duration ({args.max_seconds}s). Closing webcam...")
                    break
    finally:
        cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start_tick, 1e-6)
    print("\n=== Phase 1 Webcam Demo Summary ===")
    print(f"Frames processed     : {total_frames}")
    print(f"Average FPS          : {total_frames / elapsed:.1f}")
    print(f"Frames face detected : {detected_frames}")
    print(f"Frames w/ blendshapes: {blendshape_frames}")
    print(f"Frames w/ pose matrix: {matrix_frames}")
    print("Camera released and windows closed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
