"""Compare Phase 3 RuleClassifier against a trained Phase 4 ML model on held-out windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, ML_OUTPUTS_DIR
from sleepwatch.ml.compare import compare_rule_vs_ml, save_comparison_report
from sleepwatch.ml.model_manager import ModelArtifactError, load_model_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Phase 3 RuleClassifier and Phase 4 ML model on held-out participants."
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
        default=ML_OUTPUTS_DIR / "baseline_evaluation_split_assignments.json",
        help="Split assignments JSON specifying held-out test_groups.",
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
        split_payload = json.loads(args.split_json.read_text(encoding="utf-8"))
        test_groups = {str(g) for g in split_payload.get("test_groups", [])}
        group_col = str(split_payload.get("group_col", "participant_id"))

        df = pd.read_csv(
            args.features_csv,
            dtype={"sample_id": str, "participant_id": str, "session_id": str},
        )
        test_df = df[df[group_col].astype(str).isin(test_groups)].reset_index(drop=True)
        if test_df.empty:
            print("[ERROR] No matching held-out test rows found for test_groups.")
            return 1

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
    except (ModelArtifactError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
