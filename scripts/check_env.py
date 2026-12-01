"""Verify the Python 3.11 environment, dependencies, and MediaPipe Face Landmarker model."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"


def check_python() -> bool:
    """Confirm the script is running under Python 3.11 inside the project."""
    major, minor = sys.version_info[:2]
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.splitlines()[0]}")
    if (major, minor) != (3, 11):
        print(f"[FAIL] Expected Python 3.11, but got {major}.{minor}.")
        return False

    in_venv = sys.prefix != sys.base_prefix
    if not in_venv:
        print("[WARN] Not running inside a virtual environment (.venv).")
    else:
        print(f"[OK] Running inside virtual environment: {sys.prefix}")
    return True


def check_packages() -> bool:
    """Verify core library imports and ensure OpenCV packages do not conflict."""
    ok = True
    packages = [
        ("mediapipe", "mediapipe"),
        ("cv2", "opencv"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("matplotlib", "matplotlib"),
        ("pytest", "pytest"),
    ]

    for import_name, label in packages:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK] {label:<14}: {version}")
        except Exception as exc:  # pragma: no cover - environment diagnostic
            print(f"[FAIL] Could not import {label} ({import_name}): {exc}")
            ok = False

    installed_opencv = []
    for dist_name in (
        "opencv-python",
        "opencv-contrib-python",
        "opencv-python-headless",
        "opencv-contrib-python-headless",
    ):
        try:
            ver = metadata.version(dist_name)
            installed_opencv.append(f"{dist_name}=={ver}")
        except metadata.PackageNotFoundError:
            pass

    print(f"OpenCV distributions: {', '.join(installed_opencv) if installed_opencv else 'none'}")
    if len(installed_opencv) > 1:
        print(
            "[FAIL] Multiple OpenCV packages detected! Uninstall conflicting packages "
            "and keep only opencv-contrib-python."
        )
        ok = False
    elif len(installed_opencv) == 1:
        print("[OK] Single OpenCV distribution installed (no cv2 namespace conflict).")
    else:
        print("[FAIL] No OpenCV distribution metadata found.")
        ok = False

    return ok


def check_mediapipe_model(model_path: Path) -> bool:
    """Verify MediaPipe FaceLandmarker loads the .task bundle and runs on a test image."""
    if not model_path.exists():
        print(f"[FAIL] Model file not found: {model_path}")
        print("       Run: python scripts/download_model.py")
        return False

    size = model_path.stat().st_size
    print(f"[OK] Found model file: {model_path} ({size:,} bytes)")

    try:
        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))

        image_options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        with vision.FaceLandmarker.create_from_options(image_options) as landmarker:
            dummy_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
            result = landmarker.detect(mp_image)
            print(
                "[OK] MediaPipe FaceLandmarker (IMAGE mode) loaded and ran smoke frame "
                f"(faces detected on blank image: {len(result.face_landmarks)})."
            )

        video_options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        with vision.FaceLandmarker.create_from_options(video_options) as video_landmarker:
            dummy_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
            video_result = video_landmarker.detect_for_video(mp_image, 0)
            print(
                "[OK] MediaPipe FaceLandmarker (VIDEO mode) loaded and ran smoke frame "
                f"(faces detected on blank image: {len(video_result.face_landmarks)})."
            )
        return True
    except Exception as exc:  # pragma: no cover - environment diagnostic
        print(f"[FAIL] MediaPipe FaceLandmarker initialization/inference failed: {exc}")
        return False


def check_webcam(camera_index: int) -> bool:
    """Try opening the webcam and reading one frame."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            print(f"[WARN] Could not open webcam at index {camera_index}.")
            return False
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[WARN] Webcam {camera_index} opened, but failed to capture a frame.")
            return False
        h, w = frame.shape[:2]
        print(f"[OK] Webcam {camera_index} captured a frame ({w}x{h}).")
        return True
    finally:
        cap.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SLEEPWATCH AI environment.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to face_landmarker.task (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--check-webcam",
        action="store_true",
        help="Attempt to open the default webcam (index 0) and read one frame.",
    )
    parser.add_argument(
        "--require-webcam",
        action="store_true",
        help="Fail with non-zero exit code if the webcam probe fails.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index to probe (default: 0).",
    )
    args = parser.parse_args()

    print("=== SLEEPWATCH AI Phase 0 Environment Check ===")
    py_ok = check_python()
    pkg_ok = check_packages()
    model_ok = check_mediapipe_model(args.model)

    webcam_ok = True
    if args.check_webcam or args.require_webcam:
        webcam_ok = check_webcam(args.camera_index)

    all_ok = py_ok and pkg_ok and model_ok and (webcam_ok or not args.require_webcam)
    print("=" * 47)
    if all_ok:
        print("RESULT: PASS — Phase 0 environment verified.")
        return 0
    print("RESULT: FAIL — Please fix the items marked [FAIL] above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
