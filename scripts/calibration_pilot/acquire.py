"""CLI entrypoint for acquiring a calibration pilot recording (webcam or prerecorded video)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for path_item in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

from sleepwatch.config import DEFAULT_CAMERA_INDEX, DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH

from scripts.calibration_pilot.capture import PilotAcquisitionService
from scripts.calibration_pilot.models import (
    CaptureCondition,
    DEFAULT_PILOT_DURATION_SEC,
    NON_CLINICAL_PILOT_NOTICE,
    PARTICIPANT_INSTRUCTIONS,
    PilotCaptureConfig,
    PilotPrivacyConfig,
    PilotStage,
    RAW_VIDEO_CONSENT_STATEMENT,
)
from scripts.calibration_pilot.storage import DEFAULT_PILOT_OUTPUT_DIR, PilotStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Acquire one isolated Phase 4.1.9 calibration pilot recording."
    )
    parser.add_argument("--participant-id", default=None, help="Anonymous participant ID (e.g. P001).")
    parser.add_argument("--session-id", default=None, help="Session ID (e.g. S001).")
    parser.add_argument("--recording-id", default=None, help="Recording ID (e.g. R001).")
    parser.add_argument("--camera-setup-id", default="CAM_DEFAULT_01", help="Setup tag (e.g. CAM_LAPTOP_01).")
    parser.add_argument("--camera-position", default="laptop_low", help="Position tag (eye_level, laptop_low, off_axis).")
    parser.add_argument("--lighting", default="even_daylight", help="Lighting tag.")
    parser.add_argument("--glasses", default="none", help="Glasses status (none, standard, anti_reflective).")
    parser.add_argument(
        "--stage",
        choices=[s.value for s in PilotStage],
        default=PilotStage.STAGE_A_TECHNICAL.value,
        help="Pilot stage (stage_a_technical default; stage_b_main requires Stage A review).",
    )
    parser.add_argument(
        "--condition",
        choices=[c.value for c in CaptureCondition],
        default=CaptureCondition.NEUTRAL_NATURAL_BLINK.value,
        help="Capture condition.",
    )
    parser.add_argument("--duration", type=float, default=DEFAULT_PILOT_DURATION_SEC, help="Target capture duration (sec).")
    parser.add_argument("--camera-index", type=int, default=DEFAULT_CAMERA_INDEX, help="Webcam index.")
    parser.add_argument("--video", type=Path, default=None, help="Optional local video file instead of webcam.")
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT)
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_OUTPUT_DIR)
    parser.add_argument("--record-raw-video", action="store_true", help="Opt-in local raw video capture.")
    parser.add_argument("--consent-confirmed", action="store_true", help="Required explicit consent flag for raw video.")
    parser.add_argument("--check-only", action="store_true", help="Validate setup and exit without opening camera.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    storage = PilotStorage(args.pilot_dir)
    pid = args.participant_id or storage.next_participant_id()
    sid = args.session_id or storage.next_session_id(pid)
    rid = args.recording_id or storage.next_recording_id(pid, sid)

    privacy = PilotPrivacyConfig(
        record_raw_video=bool(args.record_raw_video),
        consent_confirmed=bool(args.consent_confirmed),
    )
    config = PilotCaptureConfig(
        participant_id=pid,
        session_id=sid,
        recording_id=rid,
        camera_setup_id=args.camera_setup_id,
        pilot_stage=PilotStage(args.stage),
        capture_condition=CaptureCondition(args.condition),
        camera_position_tag=args.camera_position,
        lighting_condition=args.lighting,
        glasses_worn=args.glasses,
        target_duration_sec=args.duration,
        camera_index=None if args.video is not None else args.camera_index,
        frame_width=args.width,
        frame_height=args.height,
        privacy=privacy,
    )

    print("============================================================")
    print("  SLEEPWATCH AI — Calibration Pilot Acquisition (Isolated)")
    print("============================================================")
    print(NON_CLINICAL_PILOT_NOTICE)
    print(f"Target Recording : {config.unique_recording_key}")
    print(f"Pilot Directory  : {storage.root_dir}")
    print(f"Raw Video Opt-In : {config.privacy.record_raw_video}")
    if config.privacy.record_raw_video:
        print(f"Consent Notice   : {RAW_VIDEO_CONSENT_STATEMENT}")
    print("\nParticipant Instructions:")
    for idx, line in enumerate(PARTICIPANT_INSTRUCTIONS, start=1):
        print(f"  {idx}. {line}")

    if args.check_only:
        storage.assert_unique_recording(pid, sid, rid)
        print("\n[CHECK PASSED] Configuration, anonymity IDs, and privacy defaults verified.")
        return 0

    service = PilotAcquisitionService(pilot_dir=args.pilot_dir)
    source = args.video if args.video is not None else args.camera_index
    service.start_capture(config, video_source=source)
    print("\nRecording started. Press Ctrl+C at any time to stop safely...")

    try:
        while service.is_streaming_active():
            snap = service.get_state_snapshot()
            print(
                f"\rElapsed {snap['elapsed_sec']:5.1f}s / {snap['target_duration_sec']:4.1f}s | "
                f"Obs={snap['total_observations']} | Valid={snap['valid_measurement_count']} | "
                f"Quality={snap['tracking_quality']:<18}",
                end="",
                flush=True,
            )
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping early by operator request...")
        service.stop_capture(abort=False)

    snap = service.get_state_snapshot()
    print("\n\nCapture finished.")
    if snap.get("last_completed_recording"):
        meta = snap["last_completed_recording"]["metadata"]
        print(f"Status          : {meta['capture_status']}")
        print(f"Recording Dir   : {snap['last_completed_recording']['recording_dir']}")
    elif snap.get("last_error"):
        print(f"Error           : {snap['last_error']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
