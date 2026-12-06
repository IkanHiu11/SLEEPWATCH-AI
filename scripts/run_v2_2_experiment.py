"""CLI entrypoint for isolated Phase 4.2c V2.2 offline feature experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.ml.phase4_2_v2_2_experiment import (
    DEFAULT_CANONICAL_FOLD1_SPLIT_JSON,
    DEFAULT_V21_CSV_PATH,
    DEFAULT_V21_METADATA_PATH,
    DEFAULT_V21_SPLIT_JSON,
    DEFAULT_V22_OUTPUTS_DIR,
    run_v2_2_experiment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated Phase 4.2c V2.2 offline feature engineering experiment."
    )
    parser.add_argument("--v21-csv", type=Path, default=DEFAULT_V21_CSV_PATH)
    parser.add_argument("--v21-metadata", type=Path, default=DEFAULT_V21_METADATA_PATH)
    parser.add_argument("--v21-split-json", type=Path, default=DEFAULT_V21_SPLIT_JSON)
    parser.add_argument("--fold1-split-json", type=Path, default=DEFAULT_CANONICAL_FOLD1_SPLIT_JSON)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_V22_OUTPUTS_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_v2_2_experiment(
        v21_csv_path=args.v21_csv,
        v21_metadata_path=args.v21_metadata,
        v21_split_json_path=args.v21_split_json,
        canonical_fold1_split_json_path=args.fold1_split_json,
        outputs_dir=args.outputs_dir,
        random_state=args.random_state,
    )
    print(f"[OK] Phase 4.2c V2.2 experiment finished cleanly -> {summary.outputs_dir}")
    print(f"     Evaluation JSON : {summary.evaluation_json_path}")
    print(f"     Summary CSV     : {summary.summary_csv_path}")
    print(f"     Fold Metrics CSV: {summary.fold_metrics_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
