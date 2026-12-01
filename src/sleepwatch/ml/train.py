"""Baseline scikit-learn model training on participant-disjoint splits."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sleepwatch.config import MLConfig
from sleepwatch.ml.compare import _map_rule_state_for_comparison
from sleepwatch.ml.data_splitter import (
    DataSplitError,
    SplitResult,
    create_cv_splits,
    create_official_fold_split,
    create_train_test_split,
    has_official_folds,
    save_split_assignments,
    validate_official_folds,
)
from sleepwatch.ml.evaluate import (
    ModelEvaluationResult,
    evaluate_estimator,
    evaluate_oof_video_aggregation,
    evaluate_predictions,
    evaluate_video_level_aggregation,
    save_confusion_matrix_plot,
    save_evaluation_report,
)
from sleepwatch.ml.feature_builder import (
    APPROVED_FEATURE_SCHEMAS,
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES_V2,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMAS_BY_VERSION,
    UNBASELINE_EXCLUDED_FEATURES,
    validate_feature_schema,
)
from sleepwatch.ml.label_mapping import get_label_mapping_metadata
from sleepwatch.ml.model_manager import ModelArtifactBundle, save_model_bundle
from sleepwatch.ml.preprocessing import ZeroBlinkDurationImputer, prepare_unbaseline_dataset


@dataclass(frozen=True)
class TrainedModelRecord:
    """Single trained baseline model with training CV stats and held-out test metrics."""

    model_name: str
    bundle: ModelArtifactBundle
    cv_metrics: dict[str, Any]
    test_evaluation: ModelEvaluationResult
    video_level_evaluation: ModelEvaluationResult | None = None


@dataclass(frozen=True)
class TrainingExperimentResult:
    """Complete Phase 4 training & evaluation run result."""

    split_result: SplitResult
    trained_models: dict[str, TrainedModelRecord]
    best_model_name: str
    evaluation_report_path: Path
    split_assignments_path: Path
    saved_model_dirs: dict[str, Path]


def build_baseline_pipelines(
    random_state: int = 42,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> dict[str, Pipeline]:
    """Create reproducible scikit-learn baseline Pipelines.

    Preprocessing (row-local zero-blink duration filling, median imputation with
    ``keep_empty_features=True``, and scaling) stays strictly inside the Pipeline
    so fold statistics fit ONLY on training data.
    """
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("zero_blink_imputer", ZeroBlinkDurationImputer(feature_names=feature_names)),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("zero_blink_imputer", ZeroBlinkDurationImputer(feature_names=feature_names)),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _evaluate_training_cv(
    pipeline_builder: Pipeline,
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    label_col: str,
    group_col: str,
    n_splits: int,
    random_state: int,
    target_names: list[str],
) -> dict[str, Any]:
    """Compute grouped CV scores strictly on training participants (never touches test_df)."""
    n_groups = train_df[group_col].nunique()
    if n_groups < 2:
        return {"cv_strategy": "skipped (<2 train participants)", "cv_macro_f1": None}

    folds, strategy_name = create_cv_splits(
        train_df,
        group_col=group_col,
        label_col=label_col,
        n_splits=min(n_splits, n_groups),
        random_state=random_state,
    )
    X = train_df.loc[:, list(feature_names)]
    y = train_df[label_col].astype(str)

    fold_f1s: list[float] = []
    fold_bal_accs: list[float] = []
    for tr_idx, val_idx in folds:
        if y.iloc[tr_idx].nunique() < 2:
            continue
        est = sklearn.base.clone(pipeline_builder)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        preds = est.predict(X.iloc[val_idx])
        fold_f1s.append(
            float(f1_score(y.iloc[val_idx], preds, labels=target_names, average="macro", zero_division=0))
        )
        fold_bal_accs.append(float(balanced_accuracy_score(y.iloc[val_idx], preds)))

    return {
        "cv_strategy": strategy_name,
        "cv_fold_count": len(fold_f1s),
        "cv_macro_f1": float(np.mean(fold_f1s)) if fold_f1s else None,
        "cv_balanced_accuracy": float(np.mean(fold_bal_accs)) if fold_bal_accs else None,
    }


def run_training_pipeline(
    features_df: pd.DataFrame,
    dataset_name: str = "UTA-RLDD",
    task_name: str = "alertness_3class",
    dataset_version: str = "unversioned",
    group_col: str = "participant_id",
    label_col: str = "target_label",
    fold_col: str = "fold_id",
    official_test_fold: int | None = None,
    ml_config: MLConfig | None = None,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    force_overwrite_models: bool = False,
    report_name: str = "baseline_evaluation",
) -> TrainingExperimentResult:
    """Split by participant (preferring official folds when available), train, evaluate, and save."""
    cfg = ml_config or MLConfig()
    valid_for_version = FEATURE_SCHEMAS_BY_VERSION.get(cfg.feature_schema_version, ())
    if tuple(feature_names) not in valid_for_version:
        raise ValueError(
            f"Feature schema {tuple(feature_names)} is not compatible with "
            f"feature_schema_version={cfg.feature_schema_version!r}."
        )
    missing_cols = set(feature_names) - set(features_df.columns)
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required feature columns: {sorted(missing_cols)}")

    label_meta = get_label_mapping_metadata(dataset_name=dataset_name, task_name=task_name)
    target_names = list(label_meta["target_classes"])

    # 1. Participant-disjoint train/test split (prefer official folds when available)
    if official_test_fold is not None:
        split_result = create_official_fold_split(
            features_df,
            test_fold=official_test_fold,
            fold_col=fold_col,
            group_col=group_col,
            label_col=label_col,
        )
        split_source = "official_dataset_folds"
    elif has_official_folds(features_df, fold_col=fold_col):
        official_folds = validate_official_folds(
            features_df,
            fold_col=fold_col,
            group_col=group_col,
            label_col=label_col,
        )
        split_result = create_official_fold_split(
            features_df,
            test_fold=official_folds[-1],
            fold_col=fold_col,
            group_col=group_col,
            label_col=label_col,
        )
        split_source = "official_dataset_folds"
    else:
        split_result = create_train_test_split(
            features_df,
            group_col=group_col,
            label_col=label_col,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
        )
        split_source = "generated_participant_disjoint"

    split_path = save_split_assignments(
        split_result,
        cfg.outputs_dir / f"{report_name}_split_assignments.json",
    )

    X_train = split_result.train_df.loc[:, list(feature_names)]
    y_train = split_result.train_df[label_col].astype(str)

    pipelines = build_baseline_pipelines(random_state=cfg.random_state, feature_names=feature_names)
    trained_records: dict[str, TrainedModelRecord] = {}
    saved_dirs: dict[str, Path] = {}
    evaluations: list[ModelEvaluationResult] = []

    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "task_name": task_name,
        "train_window_count": int(len(split_result.train_df)),
        "test_window_count": int(len(split_result.test_df)),
        "train_participant_count": len(split_result.train_groups),
        "test_participant_count": len(split_result.test_groups),
        "train_class_distribution": split_result.train_class_distribution,
        "test_class_distribution": split_result.test_class_distribution,
    }
    split_meta = {
        "group_col": split_result.group_col,
        "split_source": split_source,
        "split_strategy": split_result.split_strategy,
        "test_size": cfg.test_size,
        "random_state": cfg.random_state,
        "train_groups": list(split_result.train_groups),
        "test_groups": list(split_result.test_groups),
    }

    # 2. Train each baseline model strictly on training data and evaluate on held-out test data
    for model_name, pipeline in pipelines.items():
        cv_stats = _evaluate_training_cv(
            pipeline_builder=pipeline,
            train_df=split_result.train_df,
            feature_names=feature_names,
            label_col=label_col,
            group_col=group_col,
            n_splits=cfg.n_cv_splits,
            random_state=cfg.random_state,
            target_names=target_names,
        )

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        ev = evaluate_estimator(
            model_name=model_name,
            estimator=pipeline,
            test_df=split_result.test_df,
            target_names=target_names,
            feature_names=feature_names,
            label_col=label_col,
            train_time_sec=train_sec,
        )
        evaluations.append(ev)

        video_ev = evaluate_video_level_aggregation(
            model_name=model_name,
            estimator=pipeline,
            test_df=split_result.test_df,
            target_names=target_names,
            feature_names=feature_names,
            label_col=label_col,
        )
        if video_ev is not None:
            evaluations.append(video_ev)

        bundle = ModelArtifactBundle(
            model_name=model_name,
            estimator=pipeline,
            feature_schema_version=cfg.feature_schema_version,
            feature_names=feature_names,
            label_mapping=label_meta,
            model_metadata={
                "model_type": type(pipeline.named_steps["classifier"]).__name__,
                "random_state": cfg.random_state,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "scikit_learn_version": sklearn.__version__,
                "class_weight": str(pipeline.named_steps["classifier"].class_weight),
                "cv_metrics": cv_stats,
            },
            training_dataset_info=dataset_info,
            evaluation_metrics=ev.to_dict(),
        )

        saved_dir = save_model_bundle(
            bundle=bundle,
            models_dir=cfg.models_dir,
            comparison_metric=cfg.comparison_metric,
            overwrite_only_if_better=True,
            force=force_overwrite_models,
        )
        saved_dirs[model_name] = saved_dir
        trained_records[model_name] = TrainedModelRecord(
            model_name=model_name,
            bundle=bundle,
            cv_metrics=cv_stats,
            test_evaluation=ev,
            video_level_evaluation=video_ev,
        )

    best_model = max(
        trained_records.values(),
        key=lambda rec: (
            rec.cv_metrics.get("cv_macro_f1")
            if rec.cv_metrics.get("cv_macro_f1") is not None
            else rec.test_evaluation.macro_f1
        ),
    ).model_name

    report_path = save_evaluation_report(
        evaluations=evaluations,
        dataset_metadata=dataset_info,
        split_metadata=split_meta,
        outputs_dir=cfg.outputs_dir,
        report_name=report_name,
    )

    return TrainingExperimentResult(
        split_result=split_result,
        trained_models=trained_records,
        best_model_name=best_model,
        evaluation_report_path=report_path,
        split_assignments_path=split_path,
        saved_model_dirs=saved_dirs,
    )


@dataclass(frozen=True)
class GroupedCVModelRecord:
    """Complete 5-fold StratifiedGroupKFold CV, OOF, and final artifact record for one model."""

    model_name: str
    bundle: ModelArtifactBundle
    fold_metrics: list[dict[str, Any]]
    cv_summary: dict[str, dict[str, float]]
    window_oof_evaluation: ModelEvaluationResult
    video_oof_evaluation: ModelEvaluationResult
    video_oof_majority_evaluation: ModelEvaluationResult | None
    feature_diagnostics: dict[str, Any]


@dataclass(frozen=True)
class GroupedCVExperimentResult:
    """Artifacts and metrics generated by participant-disjoint CV training + OOF evaluation."""

    dataset_info: dict[str, Any]
    preprocessing_summary: dict[str, Any]
    cv_metadata: dict[str, Any]
    trained_models: dict[str, GroupedCVModelRecord]
    best_window_model_name: str
    best_video_model_name: str
    oof_predictions_path: Path
    video_oof_predictions_path: Path
    split_assignments_path: Path
    evaluation_report_path: Path
    comparison_report_path: Path
    confusion_matrix_paths: dict[str, Path]
    saved_model_dirs: dict[str, Path]


def _extract_model_feature_diagnostics(
    pipeline: Pipeline,
    feature_names: tuple[str, ...],
) -> dict[str, Any]:
    """Extract interpretable linear coefficients or tree feature importances cleanly."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = {
            name: float(val)
            for name, val in zip(feature_names, clf.feature_importances_)
        }
        ranked = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "type": "gini_feature_importances",
            "top_features": [{"feature": k, "importance": v} for k, v in ranked],
        }
    if hasattr(clf, "coef_"):
        classes = [str(c) for c in clf.classes_]
        coef_matrix = np.asarray(clf.coef_, dtype=float)
        mean_abs = np.mean(np.abs(coef_matrix), axis=0)
        ranked_overall = sorted(
            ((name, float(val)) for name, val in zip(feature_names, mean_abs)),
            key=lambda kv: kv[1],
            reverse=True,
        )
        per_class = {
            cls_name: {
                name: float(coef_matrix[idx, col_idx])
                for col_idx, name in enumerate(feature_names)
            }
            for idx, cls_name in enumerate(classes)
        }
        return {
            "type": "standardized_logistic_coefficients",
            "top_features": [{"feature": k, "mean_abs_coef": v} for k, v in ranked_overall],
            "per_class_coefficients": per_class,
        }
    return {}


def _summarize_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute mean and sample std across validation folds."""
    metric_keys = (
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    )
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = np.asarray([float(m[key]) for m in fold_metrics], dtype=float)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def _compute_oof_rule_diagnostic(
    source_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    target_names: tuple[str, ...],
    model_names: tuple[str, ...],
    label_col: str = "target_label",
    rule_col: str = "rule_classifier_state",
) -> dict[str, Any] | None:
    """Compare stored Phase 3 RuleClassifier window states with OOF ML predictions."""
    if rule_col not in source_df.columns:
        return None

    raw_rules = source_df[rule_col].astype(str).tolist()
    possible_sleep_count = int(sum(1 for r in raw_rules if r == "POSSIBLE_SLEEP"))
    eligible_idx: list[int] = []
    mapped_rules: list[str] = []
    for idx, state_str in enumerate(raw_rules):
        mapped = _map_rule_state_for_comparison(state_str, target_names)
        if mapped is not None:
            eligible_idx.append(idx)
            mapped_rules.append(mapped)

    if not eligible_idx:
        return None

    y_true = source_df.iloc[eligible_idx][label_col].astype(str).tolist()
    rule_ev = evaluate_predictions(
        model_name="phase3_rule_classifier_diagnostic",
        y_true=y_true,
        y_pred=mapped_rules,
        target_names=target_names,
    )

    agreements: dict[str, float] = {}
    for model_name in model_names:
        ml_preds = oof_df.iloc[eligible_idx][f"{model_name}_oof_pred"].astype(str).tolist()
        agreements[model_name] = float(
            np.mean([r == m for r, m in zip(mapped_rules, ml_preds)])
        )

    return {
        "total_windows": int(len(source_df)),
        "eligible_windows": int(len(eligible_idx)),
        "excluded_unknown_rule_windows": int(len(source_df) - len(eligible_idx)),
        "raw_possible_sleep_rule_count": possible_sleep_count,
        "possible_sleep_mapping_note": (
            "Phase 3 RuleClassifier outputs POSSIBLE_SLEEP for sustained eye closure; "
            "mapped conservatively to HIGHLY_DROWSY only for this 3-class diagnostic comparison."
        ),
        "raw_rule_state_distribution": {
            str(k): int(v) for k, v in source_df[rule_col].astype(str).value_counts().items()
        },
        "rule_evaluation": rule_ev.to_dict(),
        "oof_agreement_with_rule_rate": agreements,
    }


def _format_grouped_cv_comparison_markdown(
    dataset_info: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    cv_metadata: dict[str, Any],
    trained_models: dict[str, GroupedCVModelRecord],
    rule_diag: dict[str, Any] | None,
) -> str:
    """Render a crisp markdown summary comparing LR and RF strictly from evaluated results."""
    lines = [
        "# SLEEPWATCH AI — UTA-RLDD Fold1 Grouped CV Model Comparison",
        "",
        "## Protocol & Scope",
        f"- **Dataset**: {dataset_info['dataset_name']} (`{dataset_info['dataset_version']}`)",
        f"- **Windows**: {dataset_info['total_windows']} | **Videos (`session_id`)**: {dataset_info['total_sessions']} | **Participants**: {dataset_info['total_participants']}",
        f"- **CV Strategy**: `{cv_metadata['cv_strategy']}` ({cv_metadata['n_splits']} participant-disjoint folds, zero participant overlap)",
        f"- **Features**: {preprocessing_summary['selected_feature_count']} selected features "
        f"(excluded {len(preprocessing_summary['excluded_baseline_features'])} baseline-dependent features; "
        f"{preprocessing_summary['zero_blink_duration_rule']})",
        f"- **Scope Caveat**: {cv_metadata['official_protocol_note']}",
        "",
        "## 1. Fold-Level CV Summary (Mean ± Std across 5 Folds)",
        "",
        "| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model_name, rec in trained_models.items():
        cs = rec.cv_summary
        lines.append(
            f"| `{model_name}` | "
            f"{cs['accuracy']['mean']:.4f} ± {cs['accuracy']['std']:.4f} | "
            f"{cs['balanced_accuracy']['mean']:.4f} ± {cs['balanced_accuracy']['std']:.4f} | "
            f"{cs['macro_precision']['mean']:.4f} ± {cs['macro_precision']['std']:.4f} | "
            f"{cs['macro_recall']['mean']:.4f} ± {cs['macro_recall']['std']:.4f} | "
            f"{cs['macro_f1']['mean']:.4f} ± {cs['macro_f1']['std']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Out-of-Fold Window-Level Metrics (Diagnostic — 704 Windows)",
        "",
        "| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for model_name, rec in trained_models.items():
        ev = rec.window_oof_evaluation
        lines.append(
            f"| `{model_name}` | {ev.accuracy:.4f} | {ev.balanced_accuracy:.4f} | "
            f"{ev.macro_precision:.4f} | {ev.macro_recall:.4f} | {ev.macro_f1:.4f} |"
        )

    lines.extend([
        "",
        f"## 3. Out-of-Fold Video-Level Metrics (`session_id` — {dataset_info['total_sessions']} Videos)",
        "",
        "### Mean Predicted Probability Aggregation (Primary)",
        "",
        "| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for model_name, rec in trained_models.items():
        ev = rec.video_oof_evaluation
        lines.append(
            f"| `{model_name}` | {ev.accuracy:.4f} | {ev.balanced_accuracy:.4f} | "
            f"{ev.macro_precision:.4f} | {ev.macro_recall:.4f} | {ev.macro_f1:.4f} |"
        )

    lines.extend([
        "",
        "### Majority-Vote Aggregation (Secondary Check)",
        "",
        "| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for model_name, rec in trained_models.items():
        if rec.video_oof_majority_evaluation is not None:
            ev = rec.video_oof_majority_evaluation
            lines.append(
                f"| `{model_name}` | {ev.accuracy:.4f} | {ev.balanced_accuracy:.4f} | "
                f"{ev.macro_precision:.4f} | {ev.macro_recall:.4f} | {ev.macro_f1:.4f} |"
            )

    if rule_diag is not None:
        rev = rule_diag["rule_evaluation"]
        lines.extend([
            "",
            "## 4. Diagnostic Reference: Phase 3 RuleClassifier (Window Level)",
            f"- Accuracy: `{rev['accuracy']:.4f}` | Balanced Accuracy: `{rev['balanced_accuracy']:.4f}` | Macro F1: `{rev['macro_f1']:.4f}`",
            f"- `POSSIBLE_SLEEP` raw window count: `{rule_diag['raw_possible_sleep_rule_count']}` (mapped to `HIGHLY_DROWSY` for 3-class comparison)",
        ])

    return "\n".join(lines) + "\n"


def run_grouped_cv_training(
    features_df: pd.DataFrame,
    dataset_name: str = "UTA-RLDD",
    task_name: str = "alertness_3class",
    dataset_version: str = "fold1_v1",
    source_csv_path: str | Path | None = None,
    group_col: str = "participant_id",
    session_col: str = "session_id",
    label_col: str = "target_label",
    target_id_col: str = "target_id",
    fold_col: str = "fold_id",
    n_splits: int = 5,
    ml_config: MLConfig | None = None,
    feature_names: tuple[str, ...] = CORE_TEMPORAL_FEATURE_NAMES,
    excluded_features: tuple[str, ...] | None = None,
    force_overwrite_models: bool = False,
    report_prefix: str = "fold1_cv",
) -> GroupedCVExperimentResult:
    """Run participant-disjoint StratifiedGroupKFold CV, generate full OOF predictions, and save artifacts.

    All reported metrics come strictly from out-of-fold predictions where preprocessing,
    imputation, scaling, and classifiers fit ONLY on each training fold. Final deployment
    artifacts under ``models/ml/`` refit the exact reproducible pipeline on all preprocessed
    windows after OOF evaluation completes, storing the honest OOF CV metrics in metadata.
    """
    cfg = ml_config or MLConfig()
    valid_for_version = FEATURE_SCHEMAS_BY_VERSION.get(cfg.feature_schema_version, ())
    if tuple(feature_names) not in valid_for_version:
        raise ValueError(
            f"Feature schema {feature_names} is not an approved canonical schema for "
            f"feature_schema_version={cfg.feature_schema_version!r}."
        )

    label_meta = get_label_mapping_metadata(dataset_name=dataset_name, task_name=task_name)
    target_names = tuple(str(c) for c in label_meta["target_classes"])
    expected_label_map = {str(k): int(v) for k, v in label_meta["class_to_id"].items()}

    resolved_excluded = (
        tuple(excluded_features)
        if excluded_features is not None
        else (
            BASELINE_DEPENDENT_FEATURES_V2_1
            if tuple(feature_names) == CORE_TEMPORAL_FEATURE_NAMES_V2_1
            else UNBASELINE_EXCLUDED_FEATURES
        )
    )

    prepared = prepare_unbaseline_dataset(
        features_df=features_df,
        feature_names=feature_names,
        excluded_features=resolved_excluded,
        label_col=label_col,
        target_id_col=target_id_col,
        group_col=group_col,
        session_col=session_col,
        expected_label_mapping=expected_label_map,
        require_complete=True,
    )

    n_participants = int(prepared.groups.nunique())
    if n_splits < 2 or n_participants < n_splits:
        raise DataSplitError(
            f"Cannot perform {n_splits}-fold StratifiedGroupKFold with only {n_participants} unique participants."
        )

    present_folds = (
        sorted(int(v) for v in prepared.source_df[fold_col].dropna().unique())
        if fold_col in prepared.source_df.columns
        else []
    )
    official_protocol_note = (
        "Only Fold1 (12 participants, 36 videos) is present in this dataset; cross-validation splits "
        "participants within Fold1 rather than across official UTA-RLDD Folds 1-5."
        if len(present_folds) < 2
        else f"Dataset contains multiple official folds {present_folds}."
    )

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.random_state)
    splits: list[tuple[np.ndarray, np.ndarray]] = list(
        cv.split(prepared.X, prepared.y_id, prepared.groups)
    )
    if len(splits) != n_splits:
        raise DataSplitError(f"Expected {n_splits} folds, got {len(splits)}.")

    # Validate zero participant leakage, all 3 classes in every val fold, and complete OOF coverage
    fold_assignments: list[dict[str, Any]] = []
    seen_val_indices: list[int] = []
    for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
        tr_parts = sorted(prepared.groups.iloc[tr_idx].unique().tolist())
        val_parts = sorted(prepared.groups.iloc[val_idx].unique().tolist())
        overlap = sorted(set(tr_parts) & set(val_parts))
        if overlap:
            raise DataSplitError(
                f"Participant leakage detected in CV fold {fold_idx}: overlapping {overlap}."
            )

        val_classes = {
            str(k): int(v) for k, v in prepared.y_label.iloc[val_idx].value_counts().items()
        }
        tr_classes = {
            str(k): int(v) for k, v in prepared.y_label.iloc[tr_idx].value_counts().items()
        }
        missing_val = sorted(set(target_names) - set(val_classes.keys()))
        missing_tr = sorted(set(target_names) - set(tr_classes.keys()))
        if missing_val or missing_tr:
            raise DataSplitError(
                f"CV fold {fold_idx} is missing target classes "
                f"(missing_val={missing_val}, missing_train={missing_tr})."
            )

        seen_val_indices.extend(int(i) for i in val_idx)
        fold_assignments.append(
            {
                "fold_index": fold_idx,
                "train_window_count": int(len(tr_idx)),
                "val_window_count": int(len(val_idx)),
                "train_participants": tr_parts,
                "val_participants": val_parts,
                "train_session_count": int(prepared.session_ids.iloc[tr_idx].nunique()),
                "val_session_count": int(prepared.session_ids.iloc[val_idx].nunique()),
                "train_class_distribution": {lbl: tr_classes.get(lbl, 0) for lbl in target_names},
                "val_class_distribution": {lbl: val_classes.get(lbl, 0) for lbl in target_names},
            }
        )

    n_rows = len(prepared.source_df)
    if len(seen_val_indices) != n_rows or len(set(seen_val_indices)) != n_rows:
        raise DataSplitError("CV folds do not partition dataset windows exactly once.")

    cv_metadata: dict[str, Any] = {
        "cv_strategy": f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, random_state={cfg.random_state})",
        "n_splits": int(n_splits),
        "random_state": int(cfg.random_state),
        "group_col": group_col,
        "session_col": session_col,
        "target_col": label_col,
        "stratify_col": target_id_col if target_id_col in prepared.source_df.columns else label_col,
        "present_source_fold_ids": present_folds,
        "official_5fold_protocol_used": len(present_folds) >= 5,
        "official_protocol_note": official_protocol_note,
        "participant_leakage_verified_zero": True,
        "all_classes_in_all_val_folds_verified": True,
        "folds": fold_assignments,
    }

    out_dir = Path(cfg.outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_assignments_path = out_dir / f"{report_prefix}_split_assignments.json"
    split_assignments_path.write_text(json.dumps(cv_metadata, indent=2), encoding="utf-8")

    class_dist_total = {
        lbl: int((prepared.y_label == lbl).sum()) for lbl in target_names
    }
    dataset_info: dict[str, Any] = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "task_name": task_name,
        "source_csv_path": str(source_csv_path) if source_csv_path is not None else None,
        "total_windows": int(n_rows),
        "total_sessions": int(prepared.session_ids.nunique()),
        "total_participants": n_participants,
        "participant_ids": sorted(prepared.groups.unique().tolist()),
        "class_distribution": class_dist_total,
        "weak_label_note": (
            "UTA-RLDD ground-truth labels are assigned at the full video level and propagated "
            "across 30-second windows; window-level metrics are diagnostic while session_id-aggregated "
            "metrics match the native video-level label granularity."
        ),
    }

    # Prepare base OOF DataFrame inheriting key identifiers without altering source CSV
    oof_cols_to_keep = [
        col
        for col in (
            "sample_id",
            "participant_id",
            "session_id",
            "fold_id",
            "source_label",
            "target_label",
            "target_id",
            "window_start_ms",
            "window_end_ms",
            "rule_classifier_state",
            "rule_classifier_confidence",
        )
        if col in prepared.source_df.columns
    ]
    oof_df = prepared.source_df.loc[:, oof_cols_to_keep].copy()
    oof_fold_assignment = np.zeros(n_rows, dtype=int)
    for fold_idx, (_tr_idx, val_idx) in enumerate(splits, start=1):
        oof_fold_assignment[val_idx] = fold_idx
    oof_df["cv_fold"] = oof_fold_assignment

    base_pipelines = build_baseline_pipelines(
        random_state=cfg.random_state,
        feature_names=feature_names,
    )

    trained_models: dict[str, GroupedCVModelRecord] = {}
    confusion_matrix_paths: dict[str, Path] = {}
    saved_model_dirs: dict[str, Path] = {}
    video_merged_df: pd.DataFrame | None = None

    for model_name, pipeline_template in base_pipelines.items():
        oof_preds = np.empty(n_rows, dtype=object)
        oof_probs = np.zeros((n_rows, len(target_names)), dtype=np.float64)
        fold_metrics: list[dict[str, Any]] = []
        total_cv_train_sec = 0.0
        total_cv_inf_ms = 0.0

        for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
            est = sklearn.base.clone(pipeline_template)
            X_tr = prepared.X.iloc[tr_idx]
            y_tr = prepared.y_label.iloc[tr_idx]
            X_va = prepared.X.iloc[val_idx]
            y_va = prepared.y_label.iloc[val_idx]

            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_sec = time.perf_counter() - t0
            total_cv_train_sec += fit_sec

            t1 = time.perf_counter()
            val_pred = np.asarray([str(p) for p in est.predict(X_va)], dtype=object)
            val_probs_raw = est.predict_proba(X_va)
            inf_ms = (time.perf_counter() - t1) * 1000.0
            total_cv_inf_ms += inf_ms

            est_classes = [str(c) for c in est.classes_]
            class_to_col = {cls_name: col_i for col_i, cls_name in enumerate(est_classes)}
            for target_i, target_lbl in enumerate(target_names):
                src_col = class_to_col.get(target_lbl)
                if src_col is not None:
                    oof_probs[val_idx, target_i] = val_probs_raw[:, src_col]

            oof_preds[val_idx] = val_pred

            fold_ev = evaluate_predictions(
                model_name=f"{model_name}_fold_{fold_idx}",
                y_true=y_va,
                y_pred=val_pred,
                target_names=target_names,
                train_time_sec=fit_sec,
                inference_time_ms=inf_ms,
            )
            fold_metrics.append(
                {
                    "fold_index": fold_idx,
                    "val_participants": fold_assignments[fold_idx - 1]["val_participants"],
                    "val_window_count": int(len(val_idx)),
                    "accuracy": fold_ev.accuracy,
                    "balanced_accuracy": fold_ev.balanced_accuracy,
                    "macro_precision": fold_ev.macro_precision,
                    "macro_recall": fold_ev.macro_recall,
                    "macro_f1": fold_ev.macro_f1,
                    "weighted_f1": fold_ev.weighted_f1,
                    "train_time_sec": float(fit_sec),
                    "inference_time_ms": float(inf_ms),
                    "per_class_metrics": fold_ev.per_class_metrics,
                    "confusion_matrix": fold_ev.confusion_matrix,
                }
            )

        cv_summary = _summarize_fold_metrics(fold_metrics)
        pred_col = f"{model_name}_oof_pred"
        oof_df[pred_col] = pd.Series(oof_preds, dtype=str).values
        prob_cols_by_class: dict[str, str] = {}
        for target_i, target_lbl in enumerate(target_names):
            prob_col = f"{model_name}_prob_{target_lbl}"
            oof_df[prob_col] = oof_probs[:, target_i]
            prob_cols_by_class[target_lbl] = prob_col

        window_oof_ev = evaluate_predictions(
            model_name=f"{model_name}_oof_window",
            y_true=prepared.y_label,
            y_pred=oof_df[pred_col],
            target_names=target_names,
            train_time_sec=total_cv_train_sec,
            inference_time_ms=total_cv_inf_ms,
        )
        video_oof_ev, video_maj_ev, video_summary_df = evaluate_oof_video_aggregation(
            model_name=f"{model_name}_oof",
            oof_df=oof_df,
            target_names=target_names,
            prob_cols_by_class=prob_cols_by_class,
            pred_col=pred_col,
            label_col=label_col,
            video_col=session_col,
            inference_time_ms=total_cv_inf_ms,
        )

        # Merge per-model video summary columns into unified session-level OOF CSV
        renamed_cols = {
            f"mean_prob_{lbl}": f"{model_name}_mean_prob_{lbl}" for lbl in target_names
        }
        renamed_cols["pred_mean_prob"] = f"{model_name}_video_pred_mean_prob"
        if "pred_majority_vote" in video_summary_df.columns:
            renamed_cols["pred_majority_vote"] = f"{model_name}_video_pred_majority_vote"

        model_vid_slice = video_summary_df.rename(columns=renamed_cols)
        if video_merged_df is None:
            video_merged_df = model_vid_slice
        else:
            extra_cols = [c for c in renamed_cols.values() if c in model_vid_slice.columns]
            video_merged_df = video_merged_df.merge(
                model_vid_slice[[session_col] + extra_cols],
                on=session_col,
                how="left",
            )

        # Confusion matrix plots (window OOF diagnostic + session OOF primary)
        win_cm_path = out_dir / f"{report_prefix}_cm_{model_name}_oof_window.png"
        save_confusion_matrix_plot(
            cm=window_oof_ev.confusion_matrix,
            target_names=target_names,
            title=f"{model_name} — 5-Fold OOF Window Confusion Matrix (n={n_rows})",
            output_path=win_cm_path,
        )
        confusion_matrix_paths[f"{model_name}_oof_window"] = win_cm_path

        vid_cm_path = out_dir / f"{report_prefix}_cm_{model_name}_oof_video.png"
        save_confusion_matrix_plot(
            cm=video_oof_ev.confusion_matrix,
            target_names=target_names,
            title=f"{model_name} — 5-Fold OOF Session Confusion Matrix (n={len(video_summary_df)})",
            output_path=vid_cm_path,
        )
        confusion_matrix_paths[f"{model_name}_oof_video"] = vid_cm_path

        # Fit final deployment pipeline on all preprocessed Fold1 windows after OOF metrics are finalized
        final_pipeline = sklearn.base.clone(pipeline_template)
        t_final = time.perf_counter()
        final_pipeline.fit(prepared.X, prepared.y_label)
        final_fit_sec = time.perf_counter() - t_final
        diagnostics = _extract_model_feature_diagnostics(final_pipeline, feature_names)

        # Store honest OOF evaluation metrics on the saved bundle (not optimistic in-sample training scores)
        bundle_eval_metrics = dict(window_oof_ev.to_dict())
        bundle_eval_metrics["evaluation_source"] = "5_fold_stratified_group_oof"
        bundle_eval_metrics["cv_fold_mean_std"] = cv_summary
        bundle_eval_metrics["video_oof_evaluation"] = video_oof_ev.to_dict()
        if video_maj_ev is not None:
            bundle_eval_metrics["video_oof_majority_vote_evaluation"] = video_maj_ev.to_dict()

        bundle = ModelArtifactBundle(
            model_name=model_name,
            estimator=final_pipeline,
            feature_schema_version=cfg.feature_schema_version,
            feature_names=feature_names,
            label_mapping=label_meta,
            model_metadata={
                "model_type": type(final_pipeline.named_steps["classifier"]).__name__,
                "random_state": int(cfg.random_state),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "scikit_learn_version": sklearn.__version__,
                "class_weight": str(final_pipeline.named_steps["classifier"].class_weight),
                "final_full_fit_time_sec": float(final_fit_sec),
                "cv_protocol": cv_metadata["cv_strategy"],
                "official_protocol_note": official_protocol_note,
                "preprocessing_config": prepared.preprocessing_summary,
                "cv_summary": cv_summary,
                "feature_diagnostics": diagnostics,
            },
            training_dataset_info=dataset_info,
            evaluation_metrics=bundle_eval_metrics,
        )
        saved_dir = save_model_bundle(
            bundle=bundle,
            models_dir=cfg.models_dir,
            comparison_metric="macro_f1",
            overwrite_only_if_better=True,
            force=force_overwrite_models,
        )
        saved_model_dirs[model_name] = saved_dir

        trained_models[model_name] = GroupedCVModelRecord(
            model_name=model_name,
            bundle=bundle,
            fold_metrics=fold_metrics,
            cv_summary=cv_summary,
            window_oof_evaluation=window_oof_ev,
            video_oof_evaluation=video_oof_ev,
            video_oof_majority_evaluation=video_maj_ev,
            feature_diagnostics=diagnostics,
        )

    oof_predictions_path = out_dir / f"{report_prefix}_oof_predictions.csv"
    oof_df.to_csv(oof_predictions_path, index=False)

    video_oof_predictions_path = out_dir / f"{report_prefix}_video_oof_predictions.csv"
    assert video_merged_df is not None
    video_merged_df.to_csv(video_oof_predictions_path, index=False)

    best_window_model = max(
        trained_models.values(),
        key=lambda rec: rec.window_oof_evaluation.macro_f1,
    ).model_name
    best_video_model = max(
        trained_models.values(),
        key=lambda rec: rec.video_oof_evaluation.macro_f1,
    ).model_name

    rule_diag = _compute_oof_rule_diagnostic(
        source_df=prepared.source_df,
        oof_df=oof_df,
        target_names=target_names,
        model_names=tuple(trained_models.keys()),
        label_col=label_col,
    )

    eval_payload = {
        "report_name": f"{report_prefix}_evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "random_state": int(cfg.random_state),
            "hyperparameters": {
                "logistic_regression": {
                    "class_weight": "balanced",
                    "max_iter": 1000,
                    "scaler": "StandardScaler (fit strictly per training fold)",
                },
                "random_forest": {
                    "n_estimators": 200,
                    "class_weight": "balanced_subsample",
                },
            },
        },
        "dataset_metadata": dataset_info,
        "preprocessing_summary": prepared.preprocessing_summary,
        "cv_metadata": cv_metadata,
        "best_models": {
            "window_oof_macro_f1_winner": best_window_model,
            "video_oof_macro_f1_winner": best_video_model,
        },
        "models": {
            model_name: {
                "cv_summary_mean_std": rec.cv_summary,
                "fold_metrics": rec.fold_metrics,
                "window_oof_evaluation": rec.window_oof_evaluation.to_dict(),
                "video_oof_evaluation": rec.video_oof_evaluation.to_dict(),
                "video_oof_majority_vote_evaluation": (
                    rec.video_oof_majority_evaluation.to_dict()
                    if rec.video_oof_majority_evaluation is not None
                    else None
                ),
                "feature_diagnostics": rec.feature_diagnostics,
                "saved_model_dir": str(saved_model_dirs[model_name]),
            }
            for model_name, rec in trained_models.items()
        },
        "rule_classifier_oof_diagnostic": rule_diag,
        "artifacts": {
            "oof_predictions_csv": str(oof_predictions_path),
            "video_oof_predictions_csv": str(video_oof_predictions_path),
            "split_assignments_json": str(split_assignments_path),
            "confusion_matrix_plots": {k: str(v) for k, v in confusion_matrix_paths.items()},
        },
        "methodological_limitations": [
            official_protocol_note,
            dataset_info["weak_label_note"],
            (
                "UTA-RLDD consists of driving recordings; evaluation here does NOT prove "
                "generalization to seated remote-meeting environments without meeting-domain validation."
            ),
            (
                f"Neutral baseline calibration was absent during feature extraction, so "
                f"{len(prepared.excluded_features)} baseline-dependent features were excluded and models operate solely on "
                f"{len(feature_names)} calibration-independent temporal/geometric features."
            ),
        ],
    }

    evaluation_report_path = out_dir / f"{report_prefix}_evaluation.json"
    evaluation_report_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    comparison_md = _format_grouped_cv_comparison_markdown(
        dataset_info=dataset_info,
        preprocessing_summary=prepared.preprocessing_summary,
        cv_metadata=cv_metadata,
        trained_models=trained_models,
        rule_diag=rule_diag,
    )
    comparison_report_path = out_dir / f"{report_prefix}_model_comparison.md"
    comparison_report_path.write_text(comparison_md, encoding="utf-8")

    return GroupedCVExperimentResult(
        dataset_info=dataset_info,
        preprocessing_summary=prepared.preprocessing_summary,
        cv_metadata=cv_metadata,
        trained_models=trained_models,
        best_window_model_name=best_window_model,
        best_video_model_name=best_video_model,
        oof_predictions_path=oof_predictions_path,
        video_oof_predictions_path=video_oof_predictions_path,
        split_assignments_path=split_assignments_path,
        evaluation_report_path=evaluation_report_path,
        comparison_report_path=comparison_report_path,
        confusion_matrix_paths=confusion_matrix_paths,
        saved_model_dirs=saved_model_dirs,
    )
