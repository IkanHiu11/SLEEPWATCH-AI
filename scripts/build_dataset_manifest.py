"""Build or validate a SLEEPWATCH AI dataset manifest CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import DATA_MANIFESTS_DIR, DATA_RAW_DIR
from sleepwatch.ml.dataset_manifest import (
    ManifestValidationError,
    build_uta_rldd_manifest_from_dir,
    inspect_directory_sample,
    load_manifest_csv,
    save_manifest_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a participant-aware dataset manifest CSV or validate an existing one."
    )
    parser.add_argument(
        "--dataset",
        default="UTA-RLDD",
        help="Dataset name (default: UTA-RLDD).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_RAW_DIR / "uta_rldd",
        help=f"Root directory of raw participant videos (default: {DATA_RAW_DIR / 'uta_rldd'}).",
    )
    parser.add_argument(
        "--validate-csv",
        type=Path,
        default=None,
        help="Validate an existing manifest CSV instead of scanning --input-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_MANIFESTS_DIR / "uta_rldd_manifest.csv",
        help=f"Output manifest CSV path (default: {DATA_MANIFESTS_DIR / 'uta_rldd_manifest.csv'}).",
    )
    parser.add_argument(
        "--skip-path-check",
        action="store_true",
        help="Allow validating metadata even if video files are stored elsewhere.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print a small directory sample from --input-dir without generating a manifest.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    verify_paths = not args.skip_path_check

    if args.inspect_only:
        sample_entries = inspect_directory_sample(args.input_dir, max_entries=25)
        if not sample_entries:
            print(f"[INFO] Directory not found or empty: {args.input_dir}")
            return 1
        print(f"Directory sample under {args.input_dir}:")
        for entry in sample_entries:
            print(f"  {entry}")
        return 0

    try:
        if args.validate_csv is not None:
            manifest = load_manifest_csv(args.validate_csv, verify_paths=verify_paths)
            print(f"[OK] Validated existing manifest: {args.validate_csv}")
        else:
            if args.dataset.strip().lower() not in ("uta-rldd", "utarldd", "uta_rldd"):
                raise ManifestValidationError(
                    f"Automatic directory scanning currently supports UTA-RLDD only (got {args.dataset!r}). "
                    "Provide an explicit CSV with --validate-csv."
                )
            manifest = build_uta_rldd_manifest_from_dir(args.input_dir, verify_paths=verify_paths)
            out_path = save_manifest_csv(manifest, args.output)
            print(f"[OK] Saved dataset manifest to: {out_path}")

        print(f"     Samples     : {len(manifest.samples)}")
        print(f"     Participants: {len(manifest.participants)}")
        print(f"     Label counts: {manifest.label_counts()}")
        return 0
    except (FileNotFoundError, ManifestValidationError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
