"""Launch the SLEEPWATCH AI Phase 5 local web dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import (
    DEFAULT_CAMERA_INDEX,
    OUTPUTS_DIR,
    ML_MODELS_DIR,
    SESSIONS_DIR,
    SleepWatchConfig,
    VideoConfig,
)
from sleepwatch.dashboard import MonitoringService, SleepWatchDashboardServer


def ensure_runtime_readiness(config: SleepWatchConfig) -> list[str]:
    """Ensure required directories, packages, and MediaPipe model files exist before startup."""
    issues: list[str] = []

    for directory in (
        SESSIONS_DIR,
        config.dashboard.sessions_dir,
        OUTPUTS_DIR / "calibration",
        ML_MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    for pkg_name in ("mediapipe", "cv2", "numpy"):
        try:
            __import__(pkg_name)
        except Exception as exc:
            issues.append(f"Missing required runtime package '{pkg_name}': {exc}")

    model_path = Path(config.landmarker.model_path)
    if not model_path.is_file():
        issues.append(
            f"MediaPipe Face Landmarker model missing at {model_path}. "
            "Run `python scripts/download_model.py` first."
        )
    elif model_path.stat().st_size < 1_000_000:
        issues.append(
            f"MediaPipe Face Landmarker model looks incomplete at {model_path} "
            f"({model_path.stat().st_size} bytes). Re-run `python scripts/download_model.py --force`."
        )

    return issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the local SLEEPWATCH AI Dashboard & Session Analytics UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8050, help="Bind port (default: 8050).")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Initial webcam index (default: {DEFAULT_CAMERA_INDEX}).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the dashboard in your default browser.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify directories, runtime dependencies, and model paths, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = SleepWatchConfig(video=VideoConfig(source=args.camera_index))

    issues = ensure_runtime_readiness(config)
    if issues:
        print("[ERROR] SLEEPWATCH AI pre-flight readiness check failed:")
        for issue in issues:
            print(f"  - {issue}")
        return 1

    if args.check_only:
        print("==============================================")
        print("  SLEEPWATCH AI — Pre-Flight Check Passed")
        print("==============================================")
        print(f"Model path    : {config.landmarker.model_path}")
        print(f"Sessions dir  : {config.dashboard.sessions_dir}")
        return 0

    service = MonitoringService(config=config)
    try:
        server = SleepWatchDashboardServer(service=service, host=args.host, port=args.port)
    except OSError as exc:
        print(
            f"[ERROR] Could not bind dashboard server on {args.host}:{args.port}: {exc}\n"
            "Close any running SLEEPWATCH AI instance or retry with `--port 8055`."
        )
        return 1

    print("==============================================")
    print("  SLEEPWATCH AI — Phase 5 Local Dashboard")
    print("==============================================")
    print(f"URL           : {server.url}")
    print(f"Camera index  : {args.camera_index}")
    print(f"Sessions dir  : {config.dashboard.sessions_dir}")
    print("Inference     : Rule-Based (Primary); ML optional if trained model exists")
    print("Privacy       : 100% local processing; no raw video saved or uploaded")
    print("Press Ctrl+C to stop the dashboard and release resources.\n")

    if not args.no_browser:
        webbrowser.open(server.url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SLEEPWATCH AI dashboard...")
    finally:
        server.shutdown()
        print("Dashboard stopped and camera resources released cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
