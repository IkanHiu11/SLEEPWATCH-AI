"""Evaluate a saved Phase 4 ML model bundle on a held-out participant-disjoint split."""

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
from sleepwatch.ml.evaluate import (
    evaluate_estimator,
    evaluate_video_level_aggregation,
    save_evaluation_report,
)
from sleepwatch.ml.model_manager import ModelArtifactError, load_model_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved SLEEPWATCH AI ML model on held-out test participants."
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
        default=ML_OUTPUTS_DIR / "baseline_evaluation_split_assignments.json",
        help="Split assignments JSON specifying test_groups so training participants are excluded.",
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
        print("        Provide --split-json to ensure evaluation runs strictly on held-out test participants.")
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
            print("[ERROR] No matching held-out test rows found for test_groups in split JSON.")
            return 1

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
            split_metadata={
                "group_col": group_col,
                "test_groups": sorted(test_groups),
                "split_json": str(args.split_json),
            },
            outputs_dir=ML_OUTPUTS_DIR,
            report_name=args.report_name,
        )
        print(f"[OK] Evaluated '{bundle.model_name}' on {len(test_df)} held-out window(s):")
        print(f"     Window-level -> Acc: {ev.accuracy:.3f} | Balanced Acc: {ev.balanced_accuracy:.3f} | Macro F1: {ev.macro_f1:.3f}")
        if video_ev is not None:
            print(f"     Video-level  -> Acc: {video_ev.accuracy:.3f} | Balanced Acc: {video_ev.balanced_accuracy:.3f} | Macro F1: {video_ev.macro_f1:.3f}")
        print(ev.classification_report_text)
        print(f"Saved report: {report_path}")
        return 0
    except (ModelArtifactError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
