"""Compare Phase 3 RuleClassifier against a trained Phase 4 ML model on held-out windows."""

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
from sleepwatch.ml.compare import compare_rule_vs_ml, save_comparison_report
from sleepwatch.ml.data_splitter import DataSplitError, load_split_assignments
from sleepwatch.ml.model_manager import ModelArtifactError, load_model_bundle

DEFAULT_SPLIT_JSON_PATH = ML_OUTPUTS_DIR / "fold1_cv_split_assignments.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Phase 3 RuleClassifier and Phase 4 ML model on held-out or CV fold participants."
    )
    parser.add_argument(
        "--model-name",
        default="random_forest",
        help="Saved ML model folder under models/ml/ (default: random_forest).",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features.csv",
        help="Feature CSV including ground truth and rule_classifier_state columns.",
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
        help="Optional CV fold_index when comparing on a 'folds' split assignments JSON.",
    )
    parser.add_argument(
        "--output-name",
        default="rule_vs_ml_comparison.json",
        help="Filename to save under outputs/ml/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.features_csv.exists():
        print(f"[ERROR] Features CSV not found: {args.features_csv}")
        return 1
    if not args.split_json.exists():
        print(f"[ERROR] Split assignments JSON not found: {args.split_json}")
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
                f"participants={len(test_groups)}). Verify evaluated ML bundle is out-of-sample."
            )

        comp = compare_rule_vs_ml(test_df=test_df, model_bundle=bundle)
        out_path = save_comparison_report(comp, outputs_dir=ML_OUTPUTS_DIR, filename=args.output_name)

        print(f"[OK] Rule vs. ML Comparison ({comp.ml_model_name}):")
        print(
            f"     Eligible windows: {comp.eligible_windows}/{comp.total_windows} "
            f"(excluded UNKNOWN rule windows: {comp.excluded_unknown_rule_windows})"
        )
        print(f"     Agreement rate  : {comp.agreement_rate:.3f} (note: agreement != correctness)")
        print(
            f"     Phase 3 Rules   : macro_f1={comp.rule_evaluation.macro_f1:.3f}, "
            f"bal_acc={comp.rule_evaluation.balanced_accuracy:.3f}"
        )
        print(
            f"     ML Model        : macro_f1={comp.ml_evaluation.macro_f1:.3f}, "
            f"bal_acc={comp.ml_evaluation.balanced_accuracy:.3f}"
        )
        print(f"     Saved report    : {out_path}")
        return 0
    except (ModelArtifactError, DataSplitError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
