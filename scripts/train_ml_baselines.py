"""Train and evaluate Phase 4 baseline scikit-learn models on participant-disjoint splits."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, ML_OUTPUTS_DIR, MLConfig
from sleepwatch.ml.data_splitter import DataSplitError
from sleepwatch.ml.model_manager import ModelOverwriteBlockedError
from sleepwatch.ml.train import run_grouped_cv_training, run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Logistic Regression and Random Forest baselines with participant-disjoint splits."
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features.csv",
        help="Input extracted window features CSV.",
    )
    parser.add_argument(
        "--dataset-name",
        default="UTA-RLDD",
        help="Dataset name for label mapping (default: UTA-RLDD).",
    )
    parser.add_argument(
        "--task",
        default="alertness_3class",
        help="Target task name (default: alertness_3class).",
    )
    parser.add_argument(
        "--dataset-version",
        default="v1",
        help="Dataset version string recorded in evaluation metadata.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Target held-out participant fraction (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--report-name",
        default="baseline_evaluation",
        help="Output report filename stem under outputs/ml/.",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow overwriting an existing better-performing saved model artifact.",
    )
    parser.add_argument(
        "--official-test-fold",
        type=int,
        default=None,
        help="Hold out a specific official fold ID (e.g., 1..5) when fold_id is present.",
    )
    parser.add_argument(
        "--cv-oof",
        action="store_true",
        help=(
            "Run participant-disjoint StratifiedGroupKFold cross-validation with full OOF "
            "evaluation (recommended when only Fold1 is available) using the 17 unbaseline features."
        ),
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of participant-disjoint StratifiedGroupKFold splits for --cv-oof (default: 5).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.features_csv.exists():
        print(f"[ERROR] Features CSV not found: {args.features_csv}")
        print("        Run scripts/extract_ml_features.py after preparing a dataset manifest.")
        return 1

    try:
        df = pd.read_csv(
            args.features_csv,
            dtype={"sample_id": str, "participant_id": str, "session_id": str},
        )
        cfg = MLConfig(
            test_size=args.test_size,
            random_state=args.random_state,
            models_dir=ML_MODELS_DIR,
            outputs_dir=ML_OUTPUTS_DIR,
            n_cv_splits=args.n_splits,
        )
        if args.cv_oof:
            report_prefix = (
                "fold1_cv" if args.report_name == "baseline_evaluation" else args.report_name
            )
            cv_result = run_grouped_cv_training(
                features_df=df,
                dataset_name=args.dataset_name,
                task_name=args.task,
                dataset_version=args.dataset_version,
                source_csv_path=args.features_csv,
                n_splits=args.n_splits,
                ml_config=cfg,
                force_overwrite_models=args.force_overwrite,
                report_prefix=report_prefix,
            )
            print(f"[OK] CV Strategy      : {cv_result.cv_metadata['cv_strategy']}")
            print(f"     Scope Note       : {cv_result.cv_metadata['official_protocol_note']}")
            print(
                f"     Features         : {cv_result.preprocessing_summary['selected_feature_count']} "
                f"selected (dropped 5 relative_*; filled avg_blink_duration_ms=0.0 on "
                f"{cv_result.preprocessing_summary['avg_blink_duration_ms_filled_zero_count']} zero-blink windows)"
            )
            for model_name, rec in cv_result.trained_models.items():
                w = rec.window_oof_evaluation
                v = rec.video_oof_evaluation
                print(
                    f"  - {model_name:<20}: window_OOF(acc={w.accuracy:.3f}, bal_acc={w.balanced_accuracy:.3f}, "
                    f"macro_f1={w.macro_f1:.3f}) | video_OOF(acc={v.accuracy:.3f}, bal_acc={v.balanced_accuracy:.3f}, "
                    f"macro_f1={v.macro_f1:.3f})"
                )
            print(f"Best window OOF model : {cv_result.best_window_model_name}")
            print(f"Best video OOF model  : {cv_result.best_video_model_name}")
            print(f"Evaluation report     : {cv_result.evaluation_report_path}")
            print(f"Comparison report MD  : {cv_result.comparison_report_path}")
            print(f"OOF predictions CSV   : {cv_result.oof_predictions_path}")
            print(f"Video OOF CSV         : {cv_result.video_oof_predictions_path}")
            print(f"Split assignments     : {cv_result.split_assignments_path}")
            return 0

        result = run_training_pipeline(
            features_df=df,
            dataset_name=args.dataset_name,
            task_name=args.task,
            dataset_version=args.dataset_version,
            official_test_fold=args.official_test_fold,
            ml_config=cfg,
            force_overwrite_models=args.force_overwrite,
            report_name=args.report_name,
        )
        print(f"[OK] Split strategy: {result.split_result.split_strategy}")
        print(
            f"     Train participants ({len(result.split_result.train_groups)}): "
            f"{result.split_result.train_class_distribution}"
        )
        print(
            f"     Test participants  ({len(result.split_result.test_groups)}): "
            f"{result.split_result.test_class_distribution}"
        )
        for model_name, rec in result.trained_models.items():
            ev = rec.test_evaluation
            vid_info = ""
            if rec.video_level_evaluation is not None:
                vid_info = (
                    f" | video_macro_f1={rec.video_level_evaluation.macro_f1:.3f}"
                )
            print(
                f"  - {model_name:<20}: acc={ev.accuracy:.3f} | "
                f"bal_acc={ev.balanced_accuracy:.3f} | macro_f1={ev.macro_f1:.3f}{vid_info}"
            )
        print(f"Best CV/held-out model : {result.best_model_name}")
        print(f"Evaluation report JSON : {result.evaluation_report_path}")
        print(f"Split assignments JSON : {result.split_assignments_path}")
        return 0
    except (DataSplitError, ModelOverwriteBlockedError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
