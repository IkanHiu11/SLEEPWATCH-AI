"""CLI runner for Phase 4.1.5 — Schema V2.1 ML Retraining, Grouped CV & Evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.ml.data_splitter import DataSplitError
from sleepwatch.ml.phase4_5_experiment import (
    DEFAULT_PHASE45_MODELS_DIR,
    DEFAULT_PHASE45_OUTPUTS_DIR,
    DEFAULT_V1_EVALUATION_PATH,
    DEFAULT_V1_SPLIT_PATH,
    DEFAULT_V21_CSV_PATH,
    DEFAULT_V21_METADATA_PATH,
    run_phase4_5_v21_experiment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute Phase 4.1.5 V2.1 grouped cross-validation, diagnostics, and V1 comparison."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_V21_CSV_PATH,
        help="Path to validated Schema V2.1 features CSV.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_V21_METADATA_PATH,
        help="Path to V2.1 extraction metadata JSON.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_PHASE45_OUTPUTS_DIR,
        help="Isolated output directory under outputs/ml/ (default: outputs/ml/phase4_5_v2_1).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_PHASE45_MODELS_DIR,
        help="Isolated experimental models directory (default: models/ml/experiments/phase4_5_v2_1).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of participant-disjoint StratifiedGroupKFold splits (default: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--perm-repeats",
        type=int,
        default=20,
        help="Permutation repeats per held-out validation fold (default: 20).",
    )
    parser.add_argument(
        "--no-matched-v1-split",
        action="store_true",
        help="Skip secondary evaluation on V1's exact participant fold groupings.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = run_phase4_5_v21_experiment(
            v21_csv_path=args.csv,
            v21_metadata_path=args.metadata,
            outputs_dir=args.outputs_dir,
            experimental_models_dir=args.models_dir,
            v1_evaluation_path=DEFAULT_V1_EVALUATION_PATH,
            v1_split_path=DEFAULT_V1_SPLIT_PATH,
            n_splits=args.n_splits,
            random_state=args.random_state,
            permutation_n_repeats=args.perm_repeats,
            run_matched_v1_split=not args.no_matched_v1_split,
        )
    except (DataSplitError, FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("[OK] Phase 4.1.5 Schema V2.1 Experiment Complete")
    print(f"     Dataset      : {result.dataset_info['total_windows']} windows | "
          f"{result.dataset_info['total_sessions']} videos | "
          f"{result.dataset_info['total_participants']} participants")
    print(f"     Features     : {result.preprocessing_summary['selected_feature_count']} calibration-independent")
    print(f"     CV Strategy  : {result.cv_metadata['cv_strategy']}")
    for m_name, rec in result.models.items():
        w = rec.window_oof_evaluation
        v = rec.video_oof_evaluation
        hd_w = rec.highly_drowsy_focus["window_oof"]["recall"]
        hd_v = rec.highly_drowsy_focus["video_oof_mean_prob"]["recall"]
        print(
            f"  - {m_name:<20}: window(acc={w.accuracy:.4f}, bal_acc={w.balanced_accuracy:.4f}, "
            f"macro_f1={w.macro_f1:.4f}, hd_rec={hd_w:.4f}) | "
            f"video(acc={v.accuracy:.4f}, bal_acc={v.balanced_accuracy:.4f}, "
            f"macro_f1={v.macro_f1:.4f}, hd_rec={hd_v:.4f})"
        )
    print(f"     Outputs Dir  : {result.outputs_dir}")
    print(f"     Models Dir   : {result.models_dir}")
    print(f"     Protected OK : {len(result.protected_asset_hashes)} protected asset hashes verified")
    print("     Artifact SHA-256 digests:")
    for path_str, digest in sorted(result.artifact_hashes.items()):
        print(f"       {digest}  {path_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
