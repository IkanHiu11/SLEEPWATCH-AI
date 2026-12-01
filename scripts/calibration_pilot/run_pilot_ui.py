"""Launch the isolated Phase 4.1.9 Calibration Pilot Acquisition local web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for path_item in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

from sleepwatch.config import FaceLandmarkerConfig

from scripts.calibration_pilot.capture import PilotAcquisitionService
from scripts.calibration_pilot.models import DEFAULT_PILOT_MIN_UI_PORT, NON_CLINICAL_PILOT_NOTICE
from scripts.calibration_pilot.server import PilotAcquisitionServer
from scripts.calibration_pilot.storage import DEFAULT_PILOT_OUTPUT_DIR


def ensure_pilot_readiness(pilot_dir: Path, landmarker_config: FaceLandmarkerConfig | None = None) -> list[str]:
    """Verify required directories, packages, and MediaPipe model without touching production calibration."""
    issues: list[str] = []
    Path(pilot_dir).mkdir(parents=True, exist_ok=True)
    for pkg_name in ("mediapipe", "cv2", "numpy"):
        try:
            __import__(pkg_name)
        except Exception as exc:
            issues.append(f"Missing runtime dependency '{pkg_name}': {exc}")

    cfg = landmarker_config or FaceLandmarkerConfig()
    if not Path(cfg.model_path).is_file():
        issues.append(
            f"MediaPipe Face Landmarker model missing at {cfg.model_path}. Run `python scripts/download_model.py`."
        )
    return issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the isolated Phase 4.1.9 Calibration Pilot Acquisition local UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PILOT_MIN_UI_PORT, help=f"Port (default: {DEFAULT_PILOT_MIN_UI_PORT}).")
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_OUTPUT_DIR)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    issues = ensure_pilot_readiness(args.pilot_dir)
    if issues:
        print("[ERROR] Calibration Pilot pre-flight failed:")
        for item in issues:
            print(f"  - {item}")
        return 1

    if args.check_only:
        print("Calibration Pilot pre-flight check PASSED.")
        print(f"Pilot directory: {args.pilot_dir}")
        return 0

    service = PilotAcquisitionService(pilot_dir=args.pilot_dir)
    server = PilotAcquisitionServer(service=service, host=args.host, port=args.port)
    print("===============================================================")
    print("  SLEEPWATCH AI — Calibration Pilot Acquisition UI (Isolated)")
    print("===============================================================")
    print(NON_CLINICAL_PILOT_NOTICE)
    print(f"Local URL      : {server.url}")
    print(f"Pilot Outputs  : {service.storage.root_dir}")
    print("Press Ctrl+C to shut down cleanly.")

    if not args.no_browser:
        webbrowser.open(server.url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down pilot UI cleanly...")
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
