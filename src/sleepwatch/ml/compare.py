"""Side-by-side comparison of Phase 3 RuleClassifier vs. Phase 4 ML classifiers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sleepwatch.config import ML_OUTPUTS_DIR
from sleepwatch.ml.evaluate import ModelEvaluationResult, evaluate_predictions
from sleepwatch.ml.feature_builder import FEATURE_NAMES
from sleepwatch.ml.model_manager import ModelArtifactBundle


@dataclass(frozen=True)
class ClassifierComparisonResult:
    """Comparison summary between Phase 3 RuleClassifier and an ML model on held-out windows."""

    ml_model_name: str
    total_windows: int
    eligible_windows: int
    excluded_unknown_rule_windows: int
    raw_possible_sleep_rule_count: int
    agreement_rate: float
    rule_evaluation: ModelEvaluationResult
    ml_evaluation: ModelEvaluationResult
    disagreement_cases: list[dict[str, Any]]
    analysis_notes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ml_model_name": self.ml_model_name,
            "total_windows": self.total_windows,
            "eligible_windows": self.eligible_windows,
            "excluded_unknown_rule_windows": self.excluded_unknown_rule_windows,
            "raw_possible_sleep_rule_count": self.raw_possible_sleep_rule_count,
            "agreement_rate": self.agreement_rate,
            "agreement_caveat": (
                "Higher agreement between the rule classifier and ML model does NOT automatically "
                "indicate higher ground-truth accuracy; both models can share the same systematic errors."
            ),
            "rule_evaluation": self.rule_evaluation.to_dict(),
            "ml_evaluation": self.ml_evaluation.to_dict(),
            "disagreement_cases": self.disagreement_cases,
            "analysis_notes": self.analysis_notes,
        }


def _map_rule_state_for_comparison(
    rule_state: str,
    target_names: tuple[str, ...],
) -> str | None:
    """Map Phase 3 rule states cleanly into the dataset's evaluated target classes."""
    if rule_state == "UNKNOWN":
        return None
    if rule_state == "POSSIBLE_SLEEP":
        # Datasets like UTA-RLDD lack a sleep label; map sustained-closure warnings
        # conservatively to the highest drowsiness tier when evaluating against 3 classes.
        if "HIGHLY_DROWSY" in target_names:
            return "HIGHLY_DROWSY"
        if "DROWSY" in target_names:
            return "DROWSY"
    if rule_state in target_names:
        return rule_state
    return None


def compare_rule_vs_ml(
    test_df: pd.DataFrame,
    model_bundle: ModelArtifactBundle,
    rule_col: str = "rule_classifier_state",
    label_col: str = "target_label",
    max_disagreement_examples: int = 25,
) -> ClassifierComparisonResult:
    """Compare Phase 3 RuleClassifier outputs with an ML model on held-out windows."""
    if test_df.empty:
        raise ValueError("Cannot compare classifiers on an empty DataFrame.")
    for col in (rule_col, label_col):
        if col not in test_df.columns:
            raise ValueError(f"Required column {col!r} missing from test_df.")

    target_names = tuple(str(c) for c in model_bundle.label_mapping["target_classes"])
    raw_rules = test_df[rule_col].astype(str)
    possible_sleep_count = int((raw_rules == "POSSIBLE_SLEEP").sum())

    mapped_rule_preds: list[str] = []
    eligible_mask: list[bool] = []
    for state_str in raw_rules:
        mapped = _map_rule_state_for_comparison(state_str, target_names)
        if mapped is None:
            eligible_mask.append(False)
        else:
            eligible_mask.append(True)
            mapped_rule_preds.append(mapped)

    eligible_df = test_df.loc[eligible_mask].reset_index(drop=True)
    if eligible_df.empty:
        raise ValueError(
            "No eligible held-out windows remain after excluding UNKNOWN rule predictions."
        )

    X_eval = eligible_df.loc[:, list(model_bundle.feature_names or FEATURE_NAMES)]
    y_true = eligible_df[label_col].astype(str).tolist()
    ml_preds = [str(p) for p in model_bundle.estimator.predict(X_eval)]

    rule_eval = evaluate_predictions(
        model_name="phase3_rule_classifier",
        y_true=y_true,
        y_pred=mapped_rule_preds,
        target_names=target_names,
    )
    ml_eval = evaluate_predictions(
        model_name=model_bundle.model_name,
        y_true=y_true,
        y_pred=ml_preds,
        target_names=target_names,
    )

    agreements = [r == m for r, m in zip(mapped_rule_preds, ml_preds)]
    agreement_rate = float(np.mean(agreements))

    disagreements: list[dict[str, Any]] = []
    for idx, (r_pred, m_pred, true_lbl) in enumerate(zip(mapped_rule_preds, ml_preds, y_true)):
        if r_pred != m_pred:
            row = eligible_df.iloc[idx]
            disagreements.append(
                {
                    "sample_id": str(row.get("sample_id", "")),
                    "participant_id": str(row.get("participant_id", "")),
                    "ground_truth": true_lbl,
                    "rule_prediction": r_pred,
                    "raw_rule_state": str(row.get(rule_col, "")),
                    "ml_prediction": m_pred,
                    "perclos": None if pd.isna(row.get("perclos")) else float(row["perclos"]),
                    "possible_yawn_count": int(row.get("possible_yawn_count", 0)),
                    "head_nod_count": int(row.get("head_nod_count", 0)),
                }
            )
            if len(disagreements) >= max_disagreement_examples:
                break

    notes = {
        "rule_classifier_strengths": (
            "Fully transparent, requires no labeled training dataset, handles POSSIBLE_SLEEP "
            "safety warnings directly via sustained eye closure, and explicitly avoids guessing when tracking fails."
        ),
        "rule_classifier_weaknesses": (
            "Relies on manually tuned threshold cutoffs that may not capture subtle interactions "
            "across blink duration, MAR, and pose without individual tuning."
        ),
        "ml_classifier_strengths": (
            "Learns multivariate decision boundaries across all temporal features from real "
            "labeled data and handles class imbalance via class weights."
        ),
        "ml_classifier_weaknesses": (
            "Requires substantial participant-diverse labeled data, cannot natively predict unseen "
            "classes such as POSSIBLE_SLEEP, and performance depends heavily on dataset-to-meeting domain similarity."
        ),
    }

    return ClassifierComparisonResult(
        ml_model_name=model_bundle.model_name,
        total_windows=int(len(test_df)),
        eligible_windows=int(len(eligible_df)),
        excluded_unknown_rule_windows=int(len(test_df) - len(eligible_df)),
        raw_possible_sleep_rule_count=possible_sleep_count,
        agreement_rate=agreement_rate,
        rule_evaluation=rule_eval,
        ml_evaluation=ml_eval,
        disagreement_cases=disagreements,
        analysis_notes=notes,
    )


def save_comparison_report(
    comparison: ClassifierComparisonResult,
    outputs_dir: Path = ML_OUTPUTS_DIR,
    filename: str = "rule_vs_ml_comparison.json",
) -> Path:
    """Save a Rule-vs-ML comparison report JSON under ``outputs/ml/``."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    target.write_text(json.dumps(comparison.to_dict(), indent=2), encoding="utf-8")
    return target
