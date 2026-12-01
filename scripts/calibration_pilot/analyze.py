"""Standalone exploratory quality analysis CLI for Phase 4.1.9 pilot recordings."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for path_item in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

from scripts.calibration_pilot.analyzer import (
    analyze_pilot_corpus,
    analyze_pilot_recording,
)
from scripts.calibration_pilot.storage import DEFAULT_PILOT_OUTPUT_DIR, PilotStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze SLEEPWATCH AI calibration pilot recordings (exploratory descriptive reports only)."
    )
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_OUTPUT_DIR)
    parser.add_argument("--participant-id", default=None, help="Analyze one specific participant recording.")
    parser.add_argument("--session-id", default=None, help="Requires --participant-id and --recording-id.")
    parser.add_argument("--recording-id", default=None, help="Specific recording ID to analyze.")
    parser.add_argument("--reanalyze-all", action="store_true", help="Re-run per-recording analysis before corpus summary.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    storage = PilotStorage(args.pilot_dir)

    if args.participant_id and args.session_id and args.recording_id:
        rec_dir = storage.recording_dir(args.participant_id, args.session_id, args.recording_id)
        report = analyze_pilot_recording(rec_dir)
        print(f"Analyzed {report['recording']['unique_recording_key']}: valid={report['validity_and_coverage']['valid_measurement_pct']}%")

    summary = analyze_pilot_corpus(
        args.pilot_dir,
        reanalyze_recordings=bool(args.reanalyze_all),
    )
    counts = summary["counts"]
    print(f"Pilot Directory         : {storage.root_dir}")
    print(f"Independent Participants: {counts['independent_participant_count']}")
    print(f"Total Recordings        : {counts['total_recordings']} (repeat={counts['repeat_recordings_count']})")
    print(f"Stage B Gate Status     : {summary['governance']['stage_b_main_pilot_status']}")
    print(f"Manifest Written        : {storage.root_dir / 'pilot_manifest.csv'}")
    print(f"Corpus Summary Written  : {storage.root_dir / 'pilot_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
