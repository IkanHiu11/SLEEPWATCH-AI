"""Evaluate a saved Phase 4 ML model bundle on a held-out participant-disjoint split."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, ML_OUTPUTS_DIR
from sleepwatch.ml.data_splitter import DataSplitError, load_split_assignments
from sleepwatch.ml.evaluate import (
    evaluate_estimator,
    evaluate_video_level_aggregation,
    save_evaluation_report,
)
from sleepwatch.ml.model_manager import ModelArtifactError, load_model_bundle

DEFAULT_SPLIT_JSON_PATH = ML_OUTPUTS_DIR / "fold1_cv_split_assignments.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved SLEEPWATCH AI ML model on held-out or CV fold test participants."
    )
    parser.add_argument(
        "--model-name",
        default="random_forest",
        help="Saved model folder name under models/ml/ (default: random_forest).",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features.csv",
        help="Extracted feature CSV containing held-out participant rows.",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=DEFAULT_SPLIT_JSON_PATH,
        help="Split assignments JSON ('test_groups' held-out split or 'folds' CV assignments).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional CV fold_index when evaluating a 'folds' split assignments JSON.",
    )
    parser.add_argument(
        "--report-name",
        default="standalone_evaluation",
        help="Output evaluation filename stem under outputs/ml/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.features_csv.exists():
        print(f"[ERROR] Features CSV not found: {args.features_csv}")
        return 1
    if not args.split_json.exists():
        print(f"[ERROR] Split assignments JSON not found: {args.split_json}")
        print("        Provide --split-json to ensure evaluation runs strictly on designated test participants.")
        return 1

    try:
        bundle = load_model_bundle(args.model_name, models_dir=ML_MODELS_DIR)
        resolved_split = load_split_assignments(args.split_json, fold_index=args.fold)
        test_groups = set(resolved_split.test_groups)
        group_col = resolved_split.group_col

        df = pd.read_csv(
            args.features_csv,
            dtype={"sample_id": str, "participant_id": str, "session_id": str},
        )
        if group_col not in df.columns:
            print(f"[ERROR] Group column '{group_col}' not found in features CSV: {args.features_csv}")
            return 1
        test_df = df[df[group_col].astype(str).isin(test_groups)].reset_index(drop=True)
        if test_df.empty:
            print("[ERROR] No matching test rows found for selected split groups in split JSON.")
            return 1

        if resolved_split.split_format == "cv_folds":
            print(
                "[INFO] Using CV fold assignment schema "
                f"(fold={resolved_split.fold_index if resolved_split.fold_index is not None else 'all'}, "
                f"participants={len(test_groups)}). Verify evaluated bundle is out-of-sample "
                "(final full-fit bundles include training participants)."
            )

        ev = evaluate_estimator(
            model_name=bundle.model_name,
            estimator=bundle.estimator,
            test_df=test_df,
            target_names=bundle.label_mapping["target_classes"],
            feature_names=bundle.feature_names,
        )
        evals = [ev]
        video_ev = evaluate_video_level_aggregation(
            model_name=bundle.model_name,
            estimator=bundle.estimator,
            test_df=test_df,
            target_names=bundle.label_mapping["target_classes"],
            feature_names=bundle.feature_names,
        )
        if video_ev is not None:
            evals.append(video_ev)

        report_path = save_evaluation_report(
            evaluations=evals,
            dataset_metadata=bundle.training_dataset_info,
            split_metadata=resolved_split.to_split_metadata(),
            outputs_dir=ML_OUTPUTS_DIR,
            report_name=args.report_name,
        )
        print(f"[OK] Evaluated '{bundle.model_name}' on {len(test_df)} window(s):")
        print(f"     Window-level -> Acc: {ev.accuracy:.3f} | Balanced Acc: {ev.balanced_accuracy:.3f} | Macro F1: {ev.macro_f1:.3f}")
        if video_ev is not None:
            print(f"     Video-level  -> Acc: {video_ev.accuracy:.3f} | Balanced Acc: {video_ev.balanced_accuracy:.3f} | Macro F1: {video_ev.macro_f1:.3f}")
        print(ev.classification_report_text)
        print(f"Saved report: {report_path}")
        return 0
    except (ModelArtifactError, DataSplitError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
