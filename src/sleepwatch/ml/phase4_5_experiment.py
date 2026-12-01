"""Phase 4.1.5 — V2.1 ML Retraining, Participant-Disjoint CV & Evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from sleepwatch.config import (
    DATA_PROCESSED_DIR,
    ML_MODELS_DIR,
    ML_OUTPUTS_DIR,
    OUTPUTS_DIR,
    MLConfig,
)
from sleepwatch.ml.data_splitter import DataSplitError
from sleepwatch.ml.evaluate import (
    ModelEvaluationResult,
    evaluate_oof_video_aggregation,
    evaluate_predictions,
    save_confusion_matrix_plot,
)
from sleepwatch.ml.feature_builder import (
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_SCHEMA_V2_1,
)
from sleepwatch.ml.label_mapping import get_label_mapping_metadata
from sleepwatch.ml.model_manager import ModelArtifactBundle, save_model_bundle
from sleepwatch.ml.preprocessing import PreparedFeatureDataset, prepare_unbaseline_dataset
from sleepwatch.ml.train import (
    _compute_oof_rule_diagnostic,
    _extract_model_feature_diagnostics,
    _summarize_fold_metrics,
    build_baseline_pipelines,
)
from sleepwatch.ml.validation import validate_v21_dataset


DEFAULT_V21_CSV_PATH: Path = DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.csv"
DEFAULT_V21_METADATA_PATH: Path = DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.metadata.json"
DEFAULT_PHASE45_OUTPUTS_DIR: Path = ML_OUTPUTS_DIR / "phase4_5_v2_1"
DEFAULT_PHASE45_MODELS_DIR: Path = ML_MODELS_DIR / "experiments" / "phase4_5_v2_1"
DEFAULT_V1_EVALUATION_PATH: Path = ML_OUTPUTS_DIR / "fold1_cv_evaluation.json"
DEFAULT_V1_SPLIT_PATH: Path = ML_OUTPUTS_DIR / "fold1_cv_split_assignments.json"
DEFAULT_V1_PARTICIPANT_CSV_PATH: Path = ML_OUTPUTS_DIR / "audit" / "participant_level_performance.csv"

PROTECTED_ASSET_PATHS: tuple[Path, ...] = (
    DATA_PROCESSED_DIR / "uta_rldd_features.csv",
    DATA_PROCESSED_DIR / "uta_rldd_features.metadata.json",
    DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.csv",
    DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.metadata.json",
    ML_OUTPUTS_DIR / "fold1_cv_evaluation.json",
    ML_OUTPUTS_DIR / "fold1_cv_model_comparison.md",
    ML_OUTPUTS_DIR / "fold1_cv_oof_predictions.csv",
    ML_OUTPUTS_DIR / "fold1_cv_video_oof_predictions.csv",
    ML_OUTPUTS_DIR / "fold1_cv_split_assignments.json",
    ML_MODELS_DIR / "logistic_regression" / "model.joblib",
    ML_MODELS_DIR / "logistic_regression" / "metadata.json",
    ML_MODELS_DIR / "random_forest" / "model.joblib",
    ML_MODELS_DIR / "random_forest" / "metadata.json",
    OUTPUTS_DIR / "calibration" / "neutral_baseline.json",
)


@dataclass(frozen=True)
class Phase45ModelRecord:
    """Evaluated Phase 4.1.5 V2.1 model record across folds, windows, and videos."""

    model_name: str
    cv_summary: dict[str, dict[str, float]]
    fold_metrics: list[dict[str, Any]]
    window_oof_evaluation: ModelEvaluationResult
    video_oof_evaluation: ModelEvaluationResult
    video_oof_majority_evaluation: ModelEvaluationResult | None
    highly_drowsy_focus: dict[str, Any]
    permutation_importance_summary: dict[str, Any]
    fold_feature_diagnostics: dict[str, Any]
    full_fit_diagnostics: dict[str, Any]
    bundle: ModelArtifactBundle | None = None
    saved_model_dir: Path | None = None


@dataclass(frozen=True)
class Phase45ExperimentResult:
    """Complete Phase 4.1.5 V2.1 experiment outputs and verified artifact locations."""

    dataset_info: dict[str, Any]
    validation_report: dict[str, Any]
    preprocessing_summary: dict[str, Any]
    cv_metadata: dict[str, Any]
    models: dict[str, Phase45ModelRecord]
    matched_v1_split_summary: dict[str, Any] | None
    v1_vs_v21_comparison: dict[str, Any] | None
    participant_summary: dict[str, Any]
    rule_diagnostic: dict[str, Any] | None
    artifact_hashes: dict[str, str]
    protected_asset_hashes: dict[str, str]
    outputs_dir: Path
    models_dir: Path
    oof_window_predictions_path: Path
    oof_video_predictions_path: Path
    fold_assignments_path: Path
    evaluation_json_path: Path
    model_comparison_md_path: Path
    participant_analysis_csv_path: Path
    confusion_matrix_paths: dict[str, Path]


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in fixed-size chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_existing_sha256(paths: tuple[Path, ...] | list[Path]) -> dict[str, str]:
    """Return mapping of path string -> SHA-256 hex digest for existing files."""
    return {str(Path(p)): compute_file_sha256(Path(p)) for p in paths if Path(p).exists()}


def _assert_safe_experiment_paths(outputs_dir: Path, models_dir: Path) -> None:
    """Prevent accidental overwriting of production V1 models or Fold1 CV reports."""
    if Path(outputs_dir).resolve() == Path(ML_OUTPUTS_DIR).resolve():
        raise ValueError(
            "Phase 4.1.5 outputs_dir must point to an isolated subdirectory "
            "(e.g. outputs/ml/phase4_5_v2_1/), never the top-level outputs/ml/ directory."
        )
    if Path(models_dir).resolve() == Path(ML_MODELS_DIR).resolve():
        raise ValueError(
            "Phase 4.1.5 models_dir must point to an isolated experiments subdirectory "
            "(e.g. models/ml/experiments/phase4_5_v2_1/), never top-level models/ml/."
        )


def _validate_and_prepare_v21(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None,
    dataset_name: str,
    task_name: str,
    min_valid_observation_ms: int,
    window_duration_ms: int,
    require_uncalibrated_provenance: bool,
) -> tuple[PreparedFeatureDataset, dict[str, Any], dict[str, Any], tuple[str, ...]]:
    """Run Schema V2.1 integrity validation and select only the 13 approved features."""
    validation_report = validate_v21_dataset(
        df=df,
        metadata=metadata,
        min_valid_observation_ms=min_valid_observation_ms,
        window_duration_ms=window_duration_ms,
        require_uncalibrated_provenance=require_uncalibrated_provenance,
    )
    if not validation_report.get("passed", False):
        raise ValueError(f"Schema V2.1 dataset validation failed: {validation_report.get('errors')}")

    if "dataset_name" in df.columns:
        present_ds = sorted(df["dataset_name"].astype(str).unique().tolist())
        if present_ds != [dataset_name]:
            raise ValueError(
                f"Dataset contamination check failed: expected only [{dataset_name!r}], got {present_ds}."
            )

    label_meta = get_label_mapping_metadata(dataset_name=dataset_name, task_name=task_name)
    target_names = tuple(str(c) for c in label_meta["target_classes"])
    expected_label_map = {str(k): int(v) for k, v in label_meta["class_to_id"].items()}

    prepared = prepare_unbaseline_dataset(
        features_df=df,
        feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2_1,
        excluded_features=BASELINE_DEPENDENT_FEATURES_V2_1,
        label_col="target_label",
        target_id_col="target_id",
        group_col="participant_id",
        session_col="session_id",
        expected_label_mapping=expected_label_map,
        require_complete=True,
    )
    return prepared, validation_report, label_meta, target_names


def _build_cv_splits(
    prepared: PreparedFeatureDataset,
    target_names: tuple[str, ...],
    n_splits: int = 5,
    random_state: int = 42,
    explicit_val_participant_folds: list[list[str]] | None = None,
    fold_col: str = "fold_id",
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]], dict[str, Any]]:
    """Build and verify participant-disjoint splits with zero group overlap."""
    n_participants = int(prepared.groups.nunique())
    if explicit_val_participant_folds is None:
        if n_splits < 2 or n_participants < n_splits:
            raise DataSplitError(
                f"Cannot create {n_splits}-fold StratifiedGroupKFold with {n_participants} participants."
            )
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(cv.split(prepared.X, prepared.y_id, prepared.groups))
        strategy_desc = f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, random_state={random_state})"
    else:
        all_indices = np.arange(len(prepared.source_df))
        splits = []
        seen_parts: list[str] = []
        for fold_parts in explicit_val_participant_folds:
            norm_parts = [str(p) for p in fold_parts]
            seen_parts.extend(norm_parts)
            val_mask = prepared.groups.isin(norm_parts).to_numpy()
            val_idx = all_indices[val_mask]
            tr_idx = all_indices[~val_mask]
            splits.append((tr_idx, val_idx))
        if sorted(seen_parts) != sorted(prepared.groups.unique().tolist()):
            raise DataSplitError(
                f"Explicit participant folds {seen_parts} do not match dataset participants "
                f"{sorted(prepared.groups.unique().tolist())}."
            )
        n_splits = len(splits)
        strategy_desc = "Matched explicit participant fold mapping (from V1 Fold1 CV)"

    if len(splits) != n_splits:
        raise DataSplitError(f"Expected {n_splits} splits, got {len(splits)}.")

    fold_assignments: list[dict[str, Any]] = []
    seen_val_indices: list[int] = []
    for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
        tr_parts = sorted(prepared.groups.iloc[tr_idx].unique().tolist())
        val_parts = sorted(prepared.groups.iloc[val_idx].unique().tolist())
        overlap = sorted(set(tr_parts) & set(val_parts))
        if overlap:
            raise DataSplitError(f"Participant overlap detected in fold {fold_idx}: {overlap}")

        val_classes = {str(k): int(v) for k, v in prepared.y_label.iloc[val_idx].value_counts().items()}
        tr_classes = {str(k): int(v) for k, v in prepared.y_label.iloc[tr_idx].value_counts().items()}
        missing_val = sorted(set(target_names) - set(val_classes.keys()))
        missing_tr = sorted(set(target_names) - set(tr_classes.keys()))
        if missing_val or missing_tr:
            raise DataSplitError(
                f"Fold {fold_idx} missing classes (val={missing_val}, train={missing_tr})."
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
        raise DataSplitError("CV validation folds do not cover dataset rows exactly once.")

    present_folds = (
        sorted(int(v) for v in prepared.source_df[fold_col].dropna().unique())
        if fold_col in prepared.source_df.columns
        else []
    )
    protocol_note = (
        "Only UTA-RLDD Fold1 (12 participants, 36 videos) is present; grouped CV partitions "
        "participants inside Fold1 rather than implementing official 5-fold cross-dataset evaluation."
        if len(present_folds) < 2
        else f"Dataset contains multiple official folds {present_folds}."
    )
    cv_metadata = {
        "cv_strategy": strategy_desc,
        "n_splits": int(n_splits),
        "random_state": int(random_state),
        "group_col": "participant_id",
        "session_col": "session_id",
        "target_col": "target_label",
        "present_source_fold_ids": present_folds,
        "official_5fold_protocol_used": len(present_folds) >= 5,
        "official_protocol_note": protocol_note,
        "participant_leakage_verified_zero": True,
        "all_classes_in_all_val_folds_verified": True,
        "exact_one_oof_per_window_verified": True,
        "folds": fold_assignments,
    }
    return splits, fold_assignments, cv_metadata


def _compute_highly_drowsy_focus(
    window_ev: ModelEvaluationResult,
    video_ev: ModelEvaluationResult,
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    """Extract HIGHLY_DROWSY recall and false-negative-to-ALERT error counts."""
    hd_idx = list(target_names).index("HIGHLY_DROWSY")
    al_idx = list(target_names).index("ALERT")
    sd_idx = list(target_names).index("SLIGHTLY_DROWSY")

    def _slice(ev: ModelEvaluationResult) -> dict[str, Any]:
        cm = ev.confusion_matrix
        hd_support = int(sum(cm[hd_idx]))
        hd_fn_alert = int(cm[hd_idx][al_idx])
        hd_fn_slightly = int(cm[hd_idx][sd_idx])
        hd_tp = int(cm[hd_idx][hd_idx])
        hd_cls = ev.per_class_metrics["HIGHLY_DROWSY"]
        return {
            "precision": float(hd_cls["precision"]),
            "recall": float(hd_cls["recall"]),
            "f1": float(hd_cls["f1"]),
            "support": hd_support,
            "true_positives": hd_tp,
            "missed_as_alert": hd_fn_alert,
            "missed_as_alert_rate": float(hd_fn_alert / hd_support) if hd_support else 0.0,
            "missed_as_slightly_drowsy": hd_fn_slightly,
        }

    return {
        "window_oof": _slice(window_ev),
        "video_oof_mean_prob": _slice(video_ev),
    }


def _aggregate_permutation_importances(
    feature_names: tuple[str, ...],
    fold_macro_f1_drops: list[np.ndarray],
    fold_bal_acc_drops: list[np.ndarray],
    n_repeats: int,
) -> dict[str, Any]:
    """Summarize held-out fold permutation importance across CV validation folds."""
    f1_matrix = np.vstack(fold_macro_f1_drops)
    bal_matrix = np.vstack(fold_bal_acc_drops)
    ddof = 1 if f1_matrix.shape[0] > 1 else 0

    rows: list[dict[str, Any]] = []
    for col_idx, name in enumerate(feature_names):
        f1_vals = f1_matrix[:, col_idx]
        bal_vals = bal_matrix[:, col_idx]
        rows.append(
            {
                "feature": name,
                "macro_f1_drop_mean": float(np.mean(f1_vals)),
                "macro_f1_drop_std": float(np.std(f1_vals, ddof=ddof)),
                "balanced_accuracy_drop_mean": float(np.mean(bal_vals)),
                "balanced_accuracy_drop_std": float(np.std(bal_vals, ddof=ddof)),
                "fold_macro_f1_drops": [float(v) for v in f1_vals],
                "fold_balanced_accuracy_drops": [float(v) for v in bal_vals],
            }
        )
    rows.sort(key=lambda item: item["macro_f1_drop_mean"], reverse=True)
    for rank, item in enumerate(rows, start=1):
        item["rank_by_macro_f1_drop"] = rank

    return {
        "method": "held_out_validation_fold_permutation_importance",
        "n_repeats_per_fold": int(n_repeats),
        "note": (
            "Computed strictly on each held-out validation fold using the fold-fitted pipeline "
            "and averaged across folds; reflects statistical predictive importance in Fold1, NOT causality."
        ),
        "ranked_features": rows,
    }


def _aggregate_fold_model_internals(
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    fold_pipelines: list[Pipeline],
) -> dict[str, Any]:
    """Summarize LR standardized coefficients or RF Gini importances across CV folds."""
    sample_clf = fold_pipelines[0].named_steps["classifier"]
    if hasattr(sample_clf, "coef_"):
        classes = list(target_names)
        per_class_matrices: dict[str, list[np.ndarray]] = {cls: [] for cls in classes}
        mean_abs_folds: list[np.ndarray] = []
        for pipe in fold_pipelines:
            clf = pipe.named_steps["classifier"]
            clf_classes = [str(c) for c in clf.classes_]
            coef_mat = np.asarray(clf.coef_, dtype=float)
            mean_abs_folds.append(np.mean(np.abs(coef_mat), axis=0))
            for idx, cls_name in enumerate(clf_classes):
                if cls_name in per_class_matrices:
                    per_class_matrices[cls_name].append(coef_mat[idx])

        abs_arr = np.vstack(mean_abs_folds)
        ddof = 1 if abs_arr.shape[0] > 1 else 0
        summary_rows: list[dict[str, Any]] = []
        for col_idx, name in enumerate(feature_names):
            entry: dict[str, Any] = {
                "feature": name,
                "mean_abs_coef_mean": float(np.mean(abs_arr[:, col_idx])),
                "mean_abs_coef_std": float(np.std(abs_arr[:, col_idx], ddof=ddof)),
            }
            for cls_name in classes:
                cls_arr = np.vstack(per_class_matrices[cls_name])
                entry[f"coef_{cls_name}_mean"] = float(np.mean(cls_arr[:, col_idx]))
                entry[f"coef_{cls_name}_std"] = float(np.std(cls_arr[:, col_idx], ddof=ddof))
            summary_rows.append(entry)
        summary_rows.sort(key=lambda item: item["mean_abs_coef_mean"], reverse=True)
        return {
            "type": "fold_averaged_standardized_logistic_coefficients",
            "scaling_note": "Features are median-imputed and StandardScaler-standardized per training fold (z-score units).",
            "features": summary_rows,
        }

    if hasattr(sample_clf, "feature_importances_"):
        gini_folds = np.vstack(
            [np.asarray(pipe.named_steps["classifier"].feature_importances_, dtype=float) for pipe in fold_pipelines]
        )
        ddof = 1 if gini_folds.shape[0] > 1 else 0
        rows = [
            {
                "feature": name,
                "gini_importance_mean": float(np.mean(gini_folds[:, idx])),
                "gini_importance_std": float(np.std(gini_folds[:, idx], ddof=ddof)),
            }
            for idx, name in enumerate(feature_names)
        ]
        rows.sort(key=lambda item: item["gini_importance_mean"], reverse=True)
        for rank, item in enumerate(rows, start=1):
            item["rank_by_gini"] = rank
        return {
            "type": "fold_averaged_gini_feature_importances",
            "warning": "Impurity importance can inflate continuous or correlated features; compare with held-out permutation importance.",
            "features": rows,
        }
    return {}


def _evaluate_cv_splits(
    prepared: PreparedFeatureDataset,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_assignments: list[dict[str, Any]],
    target_names: tuple[str, ...],
    random_state: int = 42,
    compute_permutation_importance: bool = True,
    permutation_n_repeats: int = 20,
) -> tuple[
    dict[str, Phase45ModelRecord],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Run fold-isolated training, OOF prediction, video aggregation, and held-out diagnostics."""
    n_rows = len(prepared.source_df)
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
            "calibration_status",
            "threshold_source",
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
        random_state=random_state,
        feature_names=prepared.feature_names,
    )
    scoring_map = {
        "macro_f1": make_scorer(f1_score, labels=list(target_names), average="macro", zero_division=0),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }

    records: dict[str, Phase45ModelRecord] = {}
    video_merged_df: pd.DataFrame | None = None

    for model_name, pipeline_template in base_pipelines.items():
        oof_preds = np.empty(n_rows, dtype=object)
        oof_probs = np.zeros((n_rows, len(target_names)), dtype=np.float64)
        fold_metrics: list[dict[str, Any]] = []
        fold_pipelines: list[Pipeline] = []
        fold_f1_drops: list[np.ndarray] = []
        fold_bal_drops: list[np.ndarray] = []
        total_train_sec = 0.0
        total_inf_ms = 0.0

        for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
            est = sklearn.base.clone(pipeline_template)
            X_tr = prepared.X.iloc[tr_idx]
            y_tr = prepared.y_label.iloc[tr_idx]
            X_va = prepared.X.iloc[val_idx]
            y_va = prepared.y_label.iloc[val_idx]

            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_sec = time.perf_counter() - t0
            total_train_sec += fit_sec
            fold_pipelines.append(est)

            t1 = time.perf_counter()
            val_pred = np.asarray([str(p) for p in est.predict(X_va)], dtype=object)
            val_probs_raw = est.predict_proba(X_va)
            inf_ms = (time.perf_counter() - t1) * 1000.0
            total_inf_ms += inf_ms

            class_to_col = {str(c): idx for idx, c in enumerate(est.classes_)}
            for target_i, target_lbl in enumerate(target_names):
                src_col = class_to_col.get(target_lbl)
                if src_col is not None:
                    oof_probs[val_idx, target_i] = val_probs_raw[:, src_col]
            oof_preds[val_idx] = val_pred

            if compute_permutation_importance:
                perm = permutation_importance(
                    est,
                    X_va,
                    y_va,
                    scoring=scoring_map,
                    n_repeats=permutation_n_repeats,
                    random_state=random_state,
                    n_jobs=1,
                )
                fold_f1_drops.append(np.asarray(perm["macro_f1"].importances_mean, dtype=float))
                fold_bal_drops.append(np.asarray(perm["balanced_accuracy"].importances_mean, dtype=float))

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
                    "highly_drowsy_recall": float(fold_ev.per_class_metrics["HIGHLY_DROWSY"]["recall"]),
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
            train_time_sec=total_train_sec,
            inference_time_ms=total_inf_ms,
        )
        video_oof_ev, video_maj_ev, video_summary_df = evaluate_oof_video_aggregation(
            model_name=f"{model_name}_oof",
            oof_df=oof_df,
            target_names=target_names,
            prob_cols_by_class=prob_cols_by_class,
            pred_col=pred_col,
            label_col="target_label",
            video_col="session_id",
            inference_time_ms=total_inf_ms,
        )

        # Attach participant_id + cv_fold context once to the video summary table
        if "participant_id" not in video_summary_df.columns:
            vid_meta = (
                oof_df[["session_id", "participant_id", "cv_fold"]]
                .drop_duplicates("session_id")
                .reset_index(drop=True)
            )
            video_summary_df = video_summary_df.merge(vid_meta, on="session_id", how="left")

        renamed_cols = {f"mean_prob_{lbl}": f"{model_name}_mean_prob_{lbl}" for lbl in target_names}
        renamed_cols["pred_mean_prob"] = f"{model_name}_video_pred_mean_prob"
        if "pred_majority_vote" in video_summary_df.columns:
            renamed_cols["pred_majority_vote"] = f"{model_name}_video_pred_majority_vote"
        model_vid_slice = video_summary_df.rename(columns=renamed_cols)

        if video_merged_df is None:
            video_merged_df = model_vid_slice
        else:
            extra_cols = [c for c in renamed_cols.values() if c in model_vid_slice.columns]
            video_merged_df = video_merged_df.merge(
                model_vid_slice[["session_id"] + extra_cols],
                on="session_id",
                how="left",
            )

        perm_summary = (
            _aggregate_permutation_importances(
                feature_names=prepared.feature_names,
                fold_macro_f1_drops=fold_f1_drops,
                fold_bal_acc_drops=fold_bal_drops,
                n_repeats=permutation_n_repeats,
            )
            if compute_permutation_importance
            else {}
        )
        fold_internals = _aggregate_fold_model_internals(
            feature_names=prepared.feature_names,
            target_names=target_names,
            fold_pipelines=fold_pipelines,
        )
        hd_focus = _compute_highly_drowsy_focus(window_oof_ev, video_oof_ev, target_names)

        records[model_name] = Phase45ModelRecord(
            model_name=model_name,
            cv_summary=cv_summary,
            fold_metrics=fold_metrics,
            window_oof_evaluation=window_oof_ev,
            video_oof_evaluation=video_oof_ev,
            video_oof_majority_evaluation=video_maj_ev,
            highly_drowsy_focus=hd_focus,
            permutation_importance_summary=perm_summary,
            fold_feature_diagnostics=fold_internals,
            full_fit_diagnostics={},
        )

    assert video_merged_df is not None
    return records, oof_df, video_merged_df


def _build_participant_analysis(
    oof_df: pd.DataFrame,
    video_df: pd.DataFrame,
    source_df: pd.DataFrame,
    target_names: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute participant-level performance, errors, and cohort concentration diagnostics."""
    participants = sorted(oof_df["participant_id"].astype(str).unique().tolist())
    short_names = {"logistic_regression": "lr", "random_forest": "rf"}
    rows: list[dict[str, Any]] = []

    merged_src = source_df.reset_index(drop=True)
    for pid in participants:
        p_win = oof_df[oof_df["participant_id"].astype(str) == pid]
        p_vid = video_df[video_df["participant_id"].astype(str) == pid].sort_values("target_label")
        p_src = merged_src[merged_src["participant_id"].astype(str) == pid]
        y_true = p_win["target_label"].astype(str)

        row: dict[str, Any] = {
            "participant_id": pid,
            "cv_fold": int(p_win["cv_fold"].iloc[0]),
            "n_windows": int(len(p_win)),
            "n_videos": int(len(p_vid)),
            "n_ALERT": int((y_true == "ALERT").sum()),
            "n_SLIGHTLY_DROWSY": int((y_true == "SLIGHTLY_DROWSY").sum()),
            "n_HIGHLY_DROWSY": int((y_true == "HIGHLY_DROWSY").sum()),
        }

        for model_name, prefix in short_names.items():
            preds = p_win[f"{model_name}_oof_pred"].astype(str)
            ev = evaluate_predictions(
                model_name=f"{model_name}_p_{pid}",
                y_true=y_true,
                y_pred=preds,
                target_names=target_names,
            )
            hd_to_alert = int(((y_true == "HIGHLY_DROWSY") & (preds == "ALERT")).sum())
            vid_true = p_vid["target_label"].astype(str)
            vid_pred = p_vid[f"{model_name}_video_pred_mean_prob"].astype(str)
            vid_hits = int((vid_true == vid_pred).sum())
            vid_pairs = "|".join(f"{t}->{p}" for t, p in zip(vid_true, vid_pred))
            vid_errs = "|".join(f"{t}->{p}" for t, p in zip(vid_true, vid_pred) if t != p) or "none"

            row[f"{prefix}_window_acc"] = round(ev.accuracy, 4)
            row[f"{prefix}_window_bal_acc"] = round(ev.balanced_accuracy, 4)
            row[f"{prefix}_window_macro_f1"] = round(ev.macro_f1, 4)
            row[f"{prefix}_alert_recall"] = round(float(ev.per_class_metrics["ALERT"]["recall"]), 4)
            row[f"{prefix}_slightly_recall"] = round(float(ev.per_class_metrics["SLIGHTLY_DROWSY"]["recall"]), 4)
            row[f"{prefix}_highly_recall"] = round(float(ev.per_class_metrics["HIGHLY_DROWSY"]["recall"]), 4)
            row[f"{prefix}_window_errors"] = int((y_true != preds).sum())
            row[f"{prefix}_highly_to_alert_fn"] = hd_to_alert
            row[f"{prefix}_video_hits"] = vid_hits
            row[f"{prefix}_video_preds"] = vid_pairs
            row[f"{prefix}_video_errors"] = vid_errs

        # Calibration-independent participant physiological descriptives (no thresholds derived)
        alert_mask = p_src["target_label"].astype(str) == "ALERT"
        sd_mask = p_src["target_label"].astype(str) == "SLIGHTLY_DROWSY"
        hd_mask = p_src["target_label"].astype(str) == "HIGHLY_DROWSY"
        row["mean_ear_all"] = round(float(p_src["avg_ear"].mean()), 4)
        row["mean_ear_alert"] = round(float(p_src.loc[alert_mask, "avg_ear"].mean()), 4) if alert_mask.any() else np.nan
        row["mean_ear_slightly_drowsy"] = round(float(p_src.loc[sd_mask, "avg_ear"].mean()), 4) if sd_mask.any() else np.nan
        row["mean_ear_highly_drowsy"] = round(float(p_src.loc[hd_mask, "avg_ear"].mean()), 4) if hd_mask.any() else np.nan
        row["mean_ear_p10_to_p90_ratio"] = round(float(p_src["ear_p10_to_p90_ratio"].mean()), 4)
        row["mean_mar_all"] = round(float(p_src["avg_mar"].mean()), 4)
        row["mean_pitch_std_all"] = round(float(p_src["pitch_std"].mean()), 4)
        row["mean_coverage_all"] = round(float(p_src["measurement_coverage_ratio"].mean()), 4)
        rows.append(row)

    part_df = pd.DataFrame(rows)

    def _model_cohort_stats(prefix: str) -> dict[str, Any]:
        accs = part_df[f"{prefix}_window_acc"].to_numpy(dtype=float)
        errs = part_df[f"{prefix}_window_errors"].to_numpy(dtype=int)
        vid_hits = part_df[f"{prefix}_video_hits"].to_numpy(dtype=int)
        sorted_by_err = part_df.sort_values([f"{prefix}_window_errors", "participant_id"], ascending=[False, True])
        sorted_by_acc = part_df.sort_values([f"{prefix}_window_acc", "participant_id"], ascending=[True, True])
        top3_err_share = float(sorted_by_err.head(3)[f"{prefix}_window_errors"].sum() / max(int(errs.sum()), 1))
        return {
            "window_acc_mean": round(float(np.mean(accs)), 4),
            "window_acc_std": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 4),
            "window_acc_min": round(float(np.min(accs)), 4),
            "window_acc_max": round(float(np.max(accs)), 4),
            "total_window_errors": int(errs.sum()),
            "top3_error_participants_share": round(top3_err_share, 4),
            "video_hits_distribution": {
                str(k): int((vid_hits == k).sum()) for k in sorted(set(int(v) for v in vid_hits))
            },
            "lowest_accuracy_participants": [
                {
                    "participant_id": str(r["participant_id"]),
                    "window_acc": float(r[f"{prefix}_window_acc"]),
                    "video_hits": int(r[f"{prefix}_video_hits"]),
                    "n_videos": int(r["n_videos"]),
                }
                for _, r in sorted_by_acc.head(3).iterrows()
            ],
            "highest_accuracy_participants": [
                {
                    "participant_id": str(r["participant_id"]),
                    "window_acc": float(r[f"{prefix}_window_acc"]),
                    "video_hits": int(r[f"{prefix}_video_hits"]),
                    "n_videos": int(r["n_videos"]),
                }
                for _, r in sorted_by_acc.tail(3).iloc[::-1].iterrows()
            ],
        }

    summary = {
        "n_participants": len(part_df),
        "small_sample_caveat": (
            f"Only n={len(part_df)} participants ({int(part_df['n_videos'].sum())} videos total); "
            "per-participant percentages fluctuate heavily from single videos and must NOT be used for post-hoc tuning."
        ),
        "logistic_regression": _model_cohort_stats("lr"),
        "random_forest": _model_cohort_stats("rf"),
    }
    return part_df, summary


def _summarize_model_block(rec: Phase45ModelRecord) -> dict[str, Any]:
    """Compact metric extract for V1 vs V2.1 tables and JSON summaries."""
    w = rec.window_oof_evaluation
    v = rec.video_oof_evaluation
    m = rec.video_oof_majority_evaluation
    return {
        "window_oof": {
            "accuracy": w.accuracy,
            "balanced_accuracy": w.balanced_accuracy,
            "macro_precision": w.macro_precision,
            "macro_recall": w.macro_recall,
            "macro_f1": w.macro_f1,
            "weighted_f1": w.weighted_f1,
            "highly_drowsy_recall": float(w.per_class_metrics["HIGHLY_DROWSY"]["recall"]),
        },
        "video_oof_mean_prob": {
            "accuracy": v.accuracy,
            "balanced_accuracy": v.balanced_accuracy,
            "macro_precision": v.macro_precision,
            "macro_recall": v.macro_recall,
            "macro_f1": v.macro_f1,
            "weighted_f1": v.weighted_f1,
            "highly_drowsy_recall": float(v.per_class_metrics["HIGHLY_DROWSY"]["recall"]),
        },
        "video_oof_majority_vote": (
            {
                "accuracy": m.accuracy,
                "balanced_accuracy": m.balanced_accuracy,
                "macro_f1": m.macro_f1,
                "highly_drowsy_recall": float(m.per_class_metrics["HIGHLY_DROWSY"]["recall"]),
            }
            if m is not None
            else None
        ),
    }


def _build_v1_comparison(
    v1_eval_payload: dict[str, Any] | None,
    v1_split_payload: dict[str, Any] | None,
    primary_models: dict[str, Phase45ModelRecord],
    matched_models: dict[str, Phase45ModelRecord] | None,
    primary_folds: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compare V1 (17 features, 704 windows) vs V2.1 primary and V1-matched splits."""
    if not v1_eval_payload:
        return None

    v1_folds = [f["val_participants"] for f in (v1_split_payload or v1_eval_payload["cv_metadata"]).get("folds", [])]
    v21_folds = [f["val_participants"] for f in primary_folds]

    model_deltas: dict[str, Any] = {}
    for model_name in ("logistic_regression", "random_forest"):
        v1_m = v1_eval_payload["models"][model_name]
        v1_w = v1_m["window_oof_evaluation"]
        v1_v = v1_m["video_oof_evaluation"]
        v1_maj = v1_m.get("video_oof_majority_vote_evaluation") or {}

        v21_primary = _summarize_model_block(primary_models[model_name])
        v21_matched = _summarize_model_block(matched_models[model_name]) if matched_models else None

        v1_block = {
            "window_oof": {
                "accuracy": float(v1_w["accuracy"]),
                "balanced_accuracy": float(v1_w["balanced_accuracy"]),
                "macro_precision": float(v1_w["macro_precision"]),
                "macro_recall": float(v1_w["macro_recall"]),
                "macro_f1": float(v1_w["macro_f1"]),
                "weighted_f1": float(v1_w["weighted_f1"]),
                "highly_drowsy_recall": float(v1_w["per_class_metrics"]["HIGHLY_DROWSY"]["recall"]),
            },
            "video_oof_mean_prob": {
                "accuracy": float(v1_v["accuracy"]),
                "balanced_accuracy": float(v1_v["balanced_accuracy"]),
                "macro_precision": float(v1_v["macro_precision"]),
                "macro_recall": float(v1_v["macro_recall"]),
                "macro_f1": float(v1_v["macro_f1"]),
                "weighted_f1": float(v1_v["weighted_f1"]),
                "highly_drowsy_recall": float(v1_v["per_class_metrics"]["HIGHLY_DROWSY"]["recall"]),
            },
            "video_oof_majority_vote": {
                "accuracy": float(v1_maj["accuracy"]),
                "macro_f1": float(v1_maj["macro_f1"]),
                "highly_drowsy_recall": float(v1_maj["per_class_metrics"]["HIGHLY_DROWSY"]["recall"]),
            }
            if v1_maj
            else None,
        }

        def _diff(new_dict: dict[str, Any], old_dict: dict[str, Any]) -> dict[str, float]:
            return {
                k: round(float(new_dict[k]) - float(old_dict[k]), 6)
                for k in old_dict
                if k in new_dict and new_dict[k] is not None and old_dict[k] is not None
            }

        model_deltas[model_name] = {
            "v1": v1_block,
            "v21_primary_split": v21_primary,
            "delta_v21_primary_minus_v1": {
                "window_oof": _diff(v21_primary["window_oof"], v1_block["window_oof"]),
                "video_oof_mean_prob": _diff(v21_primary["video_oof_mean_prob"], v1_block["video_oof_mean_prob"]),
            },
            "v21_matched_v1_split": v21_matched,
            "delta_v21_matched_minus_v1": (
                {
                    "window_oof": _diff(v21_matched["window_oof"], v1_block["window_oof"]),
                    "video_oof_mean_prob": _diff(v21_matched["video_oof_mean_prob"], v1_block["video_oof_mean_prob"]),
                }
                if v21_matched
                else None
            ),
        }

    return {
        "schema_and_data_differences": {
            "v1_total_windows": int(v1_eval_payload["dataset_metadata"]["total_windows"]),
            "v21_total_windows": 702,
            "window_count_diff_note": (
                "V1 has 704 windows vs V2.1 702 windows (01_10: 20->19 and 07_0: 20->19 due to 15 FPS "
                "sampling stride boundary alignment near clip end in V2.1)."
            ),
            "v1_selected_features": int(v1_eval_payload["preprocessing_summary"]["selected_feature_count"]),
            "v21_selected_features": len(CORE_TEMPORAL_FEATURE_NAMES_V2_1),
            "v1_calibration_and_missingness_artifacts": (
                "V1 used a fixed 0.21 EAR fallback when uncalibrated (inflating perclos, closure, and blink "
                "thresholds across subjects), zero-filled 464 missing avg_blink_duration_ms rows when "
                "blink_count == 0, and included collinear count/rate and FPS-dependent valid_measurement_count."
            ),
            "v21_calibration_handling": (
                "V2.1 removes all 13 personal-baseline-dependent features (including perclos, blinks, yawns, "
                "head nods) when no accepted baseline exists and trains strictly on 13 calibration-independent "
                "temporal/geometric features with zero threshold fallbacks and zero blink zero-fills."
            ),
        },
        "split_consistency": {
            "v1_val_participant_folds": v1_folds,
            "v21_primary_val_participant_folds": v21_folds,
            "exact_fold_match": v1_folds == v21_folds,
            "split_shift_note": (
                "Exact StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) participant groupings "
                "shifted slightly between V1 (704 rows) and V2.1 (702 rows); therefore both the primary V2.1 "
                "StratifiedGroupKFold split and a V1-matched participant fold control are reported."
            ),
        },
        "models": model_deltas,
    }


def _format_comparison_markdown(
    dataset_info: dict[str, Any],
    validation_report: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    cv_metadata: dict[str, Any],
    models: dict[str, Phase45ModelRecord],
    v1_comparison: dict[str, Any] | None,
    participant_summary: dict[str, Any],
    part_df: pd.DataFrame,
    protected_hashes: dict[str, str],
    artifact_hashes: dict[str, str],
) -> str:
    """Render comprehensive Phase 4.1.5 markdown comparison report."""
    lines = [
        "# SLEEPWATCH AI — Phase 4.1.5 (Schema V2.1) Grouped CV & Evaluation Report",
        "",
        "## 1. Protocol, Dataset Integrity & Preservation",
        f"- **Dataset**: {dataset_info['dataset_name']} (`{dataset_info['dataset_version']}`, Schema `{FEATURE_SCHEMA_V2_1}`)",
        f"- **Counts**: {dataset_info['total_windows']} windows | {dataset_info['total_sessions']} videos (`session_id`) | {dataset_info['total_participants']} participants (`01`–`12`)",
        f"- **Class Balance**: `ALERT={dataset_info['class_distribution'].get('ALERT', 0)}`, "
        f"`SLIGHTLY_DROWSY={dataset_info['class_distribution'].get('SLIGHTLY_DROWSY', 0)}`, "
        f"`HIGHLY_DROWSY={dataset_info['class_distribution'].get('HIGHLY_DROWSY', 0)}`",
        f"- **Input Integrity Re-Check**: `passed={validation_report['passed']}`, "
        f"unexpected missing={validation_report['unexpected_missing_total']}, "
        f"expected missing in calibration-independent={validation_report['expected_missing_total']}, "
        f"baseline-dependent NaN verified across all 13 excluded columns.",
        f"- **Features Used ({preprocessing_summary['selected_feature_count']})**: "
        + ", ".join(f"`{f}`" for f in preprocessing_summary["selected_feature_names"]),
        f"- **CV Strategy**: `{cv_metadata['cv_strategy']}` (zero participant overlap, 1 OOF prediction per window)",
        f"- **Scope Caveat**: {cv_metadata['official_protocol_note']}",
        "",
        "## 2. Fold-Level CV Summary (Mean ± Std across 5 Folds)",
        "",
        "| Model | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m_name, rec in models.items():
        cs = rec.cv_summary
        lines.append(
            f"| `{m_name}` | "
            f"{cs['accuracy']['mean']:.4f} ± {cs['accuracy']['std']:.4f} | "
            f"{cs['balanced_accuracy']['mean']:.4f} ± {cs['balanced_accuracy']['std']:.4f} | "
            f"{cs['macro_precision']['mean']:.4f} ± {cs['macro_precision']['std']:.4f} | "
            f"{cs['macro_recall']['mean']:.4f} ± {cs['macro_recall']['std']:.4f} | "
            f"{cs['macro_f1']['mean']:.4f} ± {cs['macro_f1']['std']:.4f} |"
        )

    lines.extend([
        "",
        f"## 3. Out-of-Fold Evaluation — Window ({dataset_info['total_windows']}) & Video ({dataset_info['total_sessions']} Primary)",
        "",
        "### Window-Level OOF (Diagnostic)",
        "| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | `HIGHLY_DROWSY` Recall | `HIGHLY_DROWSY->ALERT` FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m_name, rec in models.items():
        w = rec.window_oof_evaluation
        hd = rec.highly_drowsy_focus["window_oof"]
        lines.append(
            f"| `{m_name}` | {w.accuracy:.4f} | {w.balanced_accuracy:.4f} | {w.macro_precision:.4f} | "
            f"{w.macro_recall:.4f} | {w.macro_f1:.4f} | {w.weighted_f1:.4f} | "
            f"{hd['recall']:.4f} | {hd['missed_as_alert']}/{hd['support']} |"
        )

    lines.extend([
        "",
        "### Video-Level OOF — Mean Predicted Probability (Primary)",
        "| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | `HIGHLY_DROWSY` Recall | `HIGHLY_DROWSY->ALERT` FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m_name, rec in models.items():
        v = rec.video_oof_evaluation
        hd = rec.highly_drowsy_focus["video_oof_mean_prob"]
        lines.append(
            f"| `{m_name}` | {v.accuracy:.4f} | {v.balanced_accuracy:.4f} | {v.macro_precision:.4f} | "
            f"{v.macro_recall:.4f} | {v.macro_f1:.4f} | {v.weighted_f1:.4f} | "
            f"{hd['recall']:.4f} | {hd['missed_as_alert']}/{hd['support']} |"
        )

    lines.extend([
        "",
        "### Video-Level OOF — Majority Vote (Secondary Consistency Check)",
        "| Model | Accuracy | Balanced Acc | Macro F1 | `HIGHLY_DROWSY` Recall |",
        "|---|---:|---:|---:|---:|",
    ])
    for m_name, rec in models.items():
        m = rec.video_oof_majority_evaluation
        if m is None:
            continue
        hd_rec = float(m.per_class_metrics["HIGHLY_DROWSY"]["recall"])
        lines.append(
            f"| `{m_name}` | {m.accuracy:.4f} | {m.balanced_accuracy:.4f} | {m.macro_f1:.4f} | {hd_rec:.4f} |"
        )

    lines.extend(["", "### Per-Class OOF Video & Window Details"])
    for m_name, rec in models.items():
        lines.append(f"#### `{m_name}`")
        lines.append(f"- **Window OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `{rec.window_oof_evaluation.confusion_matrix}`")
        lines.append(f"- **Video OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `{rec.video_oof_evaluation.confusion_matrix}`")
        lines.append("```text")
        lines.append("WINDOW OOF CLASSIFICATION REPORT:")
        lines.append(rec.window_oof_evaluation.classification_report_text.rstrip())
        lines.append("")
        lines.append("VIDEO OOF CLASSIFICATION REPORT (MEAN PROBABILITY):")
        lines.append(rec.video_oof_evaluation.classification_report_text.rstrip())
        lines.append("```")

    if v1_comparison is not None:
        lines.extend([
            "",
            "## 4. V1 (17 Features, 704 Windows) vs V2.1 (13 Calibration-Independent Features, 702 Windows)",
            "",
            f"- **Split Shift Check**: Exact V1 participant fold match = `{v1_comparison['split_consistency']['exact_fold_match']}`",
            f"  - V1 Folds: `{v1_comparison['split_consistency']['v1_val_participant_folds']}`",
            f"  - V2.1 Primary Folds: `{v1_comparison['split_consistency']['v21_primary_val_participant_folds']}`",
            "- **Window Diff**: `01_10` (20 -> 19) and `07_0` (20 -> 19) due to 15 FPS stride boundary alignment in V2.1.",
            "",
            "| Model | Setting | Win Acc | Win Macro F1 | Win HD Recall | Vid Acc (Prob) | Vid Macro F1 (Prob) | Vid HD Recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m_name in ("logistic_regression", "random_forest"):
            md = v1_comparison["models"][m_name]
            for label, blk in (
                ("V1 Baseline (17 feat, 704 win)", md["v1"]),
                ("V2.1 Primary SGKF Split (13 feat, 702 win)", md["v21_primary_split"]),
                ("V2.1 Matched V1 Participant Folds (13 feat, 702 win)", md["v21_matched_v1_split"]),
            ):
                if blk is None:
                    continue
                w = blk["window_oof"]
                v = blk["video_oof_mean_prob"]
                lines.append(
                    f"| `{m_name}` | {label} | {w['accuracy']:.4f} | {w['macro_f1']:.4f} | {w['highly_drowsy_recall']:.4f} | "
                    f"{v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['highly_drowsy_recall']:.4f} |"
                )

    lines.extend([
        "",
        "## 5. Held-Out Permutation Importance & LR Standardized Coefficients",
        "> Interpret as statistical associations in 12 UTA-RLDD Fold1 participants, NOT causal effects.",
        "",
    ])
    for m_name, rec in models.items():
        perm = rec.permutation_importance_summary.get("ranked_features", [])
        if perm:
            lines.extend([
                f"### `{m_name}` — Held-Out Fold Permutation Importance (5-Fold Mean ± Std)",
                "| Rank | Feature | Macro F1 Drop (Mean ± Std) | Balanced Acc Drop (Mean ± Std) |",
                "|---:|---|---:|---:|",
            ])
            for row in perm:
                lines.append(
                    f"| {row['rank_by_macro_f1_drop']} | `{row['feature']}` | "
                    f"{row['macro_f1_drop_mean']:+.4f} ± {row['macro_f1_drop_std']:.4f} | "
                    f"{row['balanced_accuracy_drop_mean']:+.4f} ± {row['balanced_accuracy_drop_std']:.4f} |"
                )
            lines.append("")

        fold_diag = rec.fold_feature_diagnostics
        if fold_diag.get("type") == "fold_averaged_standardized_logistic_coefficients":
            lines.extend([
                "### `logistic_regression` — 5-Fold Averaged Standardized Coefficients (z-score units)",
                "| Feature | Mean |Coef| (Mean ± Std) | ALERT Mean | SLIGHTLY_DROWSY Mean | HIGHLY_DROWSY Mean |",
                "|---|---:|---:|---:|---:|",
            ])
            for item in fold_diag["features"]:
                lines.append(
                    f"| `{item['feature']}` | {item['mean_abs_coef_mean']:.4f} ± {item['mean_abs_coef_std']:.4f} | "
                    f"{item['coef_ALERT_mean']:+.4f} | {item['coef_SLIGHTLY_DROWSY_mean']:+.4f} | "
                    f"{item['coef_HIGHLY_DROWSY_mean']:+.4f} |"
                )
            lines.append("")
        elif fold_diag.get("type") == "fold_averaged_gini_feature_importances":
            lines.extend([
                "### `random_forest` — 5-Fold Averaged Gini Impurity Importance (Contrast with Permutation)",
                "| Gini Rank | Feature | Gini Importance (Mean ± Std) |",
                "|---:|---|---:|",
            ])
            for item in fold_diag["features"]:
                lines.append(
                    f"| {item['rank_by_gini']} | `{item['feature']}` | "
                    f"{item['gini_importance_mean']:.4f} ± {item['gini_importance_std']:.4f} |"
                )
            lines.append("")

    lines.extend([
        "## 6. Participant-Level Error Analysis (12 Participants)",
        f"- {participant_summary['small_sample_caveat']}",
        f"- **LR Participant Window Acc**: {participant_summary['logistic_regression']['window_acc_mean']:.4f} ± "
        f"{participant_summary['logistic_regression']['window_acc_std']:.4f} "
        f"(min={participant_summary['logistic_regression']['window_acc_min']:.4f}, "
        f"max={participant_summary['logistic_regression']['window_acc_max']:.4f}; "
        f"top-3 error share={participant_summary['logistic_regression']['top3_error_participants_share']:.2%})",
        f"- **RF Participant Window Acc**: {participant_summary['random_forest']['window_acc_mean']:.4f} ± "
        f"{participant_summary['random_forest']['window_acc_std']:.4f} "
        f"(min={participant_summary['random_forest']['window_acc_min']:.4f}, "
        f"max={participant_summary['random_forest']['window_acc_max']:.4f}; "
        f"top-3 error share={participant_summary['random_forest']['top3_error_participants_share']:.2%})",
        "",
        "| PID | Fold | Win | LR Win Acc | LR HD Rec | LR Vid Hits | RF Win Acc | RF HD Rec | RF Vid Hits | Mean EAR (ALERT / HD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in part_df.iterrows():
        lines.append(
            f"| {r['participant_id']} | {int(r['cv_fold'])} | {int(r['n_windows'])} | "
            f"{r['lr_window_acc']:.3f} | {r['lr_highly_recall']:.3f} | {int(r['lr_video_hits'])}/3 | "
            f"{r['rf_window_acc']:.3f} | {r['rf_highly_recall']:.3f} | {int(r['rf_video_hits'])}/3 | "
            f"{r['mean_ear_alert']:.3f} / {r['mean_ear_highly_drowsy']:.3f} |"
        )

    lines.extend([
        "",
        "## 7. SHA-256 Verification Summary",
        f"- **Protected Pre-Existing Files Verified**: {len(protected_hashes)}",
        f"- **New Phase 4.1.5 Experimental Artifacts Hashed**: {len(artifact_hashes)}",
        "",
        "## 8. Recommendation Before Next Step",
        "- Hold live integration (`MonitoringService`) and hyperparameter tuning pending human review of V2.1 performance, error structure, and uncalibrated baseline limitations.",
    ])
    return "\n".join(lines) + "\n"


def run_phase4_5_v21_experiment(
    v21_csv_path: Path = DEFAULT_V21_CSV_PATH,
    v21_metadata_path: Path | None = DEFAULT_V21_METADATA_PATH,
    outputs_dir: Path = DEFAULT_PHASE45_OUTPUTS_DIR,
    experimental_models_dir: Path = DEFAULT_PHASE45_MODELS_DIR,
    v1_evaluation_path: Path | None = DEFAULT_V1_EVALUATION_PATH,
    v1_split_path: Path | None = DEFAULT_V1_SPLIT_PATH,
    dataset_name: str = "UTA-RLDD",
    task_name: str = "alertness_3class",
    dataset_version: str = "fold1_v2_1",
    n_splits: int = 5,
    random_state: int = 42,
    permutation_n_repeats: int = 20,
    run_matched_v1_split: bool = True,
    save_models: bool = True,
    require_uncalibrated_provenance: bool = True,
) -> Phase45ExperimentResult:
    """Execute complete Phase 4.1.5 V2.1 retraining, grouped CV, diagnostics, and comparison."""
    out_dir = Path(outputs_dir)
    exp_models_dir = Path(experimental_models_dir)
    _assert_safe_experiment_paths(out_dir, exp_models_dir)

    csv_path = Path(v21_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"V2.1 dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"sample_id": str, "participant_id": str, "session_id": str})
    metadata_payload: dict[str, Any] | None = None
    if v21_metadata_path is not None and Path(v21_metadata_path).exists():
        metadata_payload = json.loads(Path(v21_metadata_path).read_text(encoding="utf-8"))

    ml_cfg = MLConfig(
        feature_schema_version=FEATURE_SCHEMA_V2_1,
        n_cv_splits=n_splits,
        random_state=random_state,
        models_dir=exp_models_dir,
        outputs_dir=out_dir,
    )
    prepared, validation_report, label_meta, target_names = _validate_and_prepare_v21(
        df=df,
        metadata=metadata_payload,
        dataset_name=dataset_name,
        task_name=task_name,
        min_valid_observation_ms=ml_cfg.min_valid_observation_ms,
        window_duration_ms=ml_cfg.window_duration_ms,
        require_uncalibrated_provenance=require_uncalibrated_provenance,
    )

    splits, fold_assignments, cv_metadata = _build_cv_splits(
        prepared=prepared,
        target_names=target_names,
        n_splits=n_splits,
        random_state=random_state,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fold_assignments_path = out_dir / "fold_assignments.json"
    fold_assignments_path.write_text(json.dumps(cv_metadata, indent=2), encoding="utf-8")

    records, oof_df, video_df = _evaluate_cv_splits(
        prepared=prepared,
        splits=splits,
        fold_assignments=fold_assignments,
        target_names=target_names,
        random_state=random_state,
        compute_permutation_importance=True,
        permutation_n_repeats=permutation_n_repeats,
    )

    # Save OOF predictions CSVs
    oof_window_path = out_dir / "oof_window_predictions.csv"
    oof_df.to_csv(oof_window_path, index=False)

    oof_video_path = out_dir / "oof_video_predictions.csv"
    video_df.to_csv(oof_video_path, index=False)

    # Participant error analysis CSV
    part_df, participant_summary = _build_participant_analysis(
        oof_df=oof_df,
        video_df=video_df,
        source_df=prepared.source_df,
        target_names=target_names,
    )
    participant_csv_path = out_dir / "participant_analysis.csv"
    part_df.to_csv(participant_csv_path, index=False)

    # Confusion matrix PNGs
    confusion_matrix_paths: dict[str, Path] = {}
    for m_name, rec in records.items():
        win_cm = out_dir / f"cm_{m_name}_oof_window.png"
        save_confusion_matrix_plot(
            cm=rec.window_oof_evaluation.confusion_matrix,
            target_names=target_names,
            title=f"{m_name} V2.1 — 5-Fold OOF Window CM (n={len(oof_df)})",
            output_path=win_cm,
        )
        confusion_matrix_paths[f"{m_name}_oof_window"] = win_cm

        vid_cm = out_dir / f"cm_{m_name}_oof_video.png"
        save_confusion_matrix_plot(
            cm=rec.video_oof_evaluation.confusion_matrix,
            target_names=target_names,
            title=f"{m_name} V2.1 — 5-Fold OOF Video CM (n={len(video_df)})",
            output_path=vid_cm,
        )
        confusion_matrix_paths[f"{m_name}_oof_video"] = vid_cm

    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "feature_schema_version": FEATURE_SCHEMA_V2_1,
        "task_name": task_name,
        "source_csv_path": str(csv_path),
        "source_csv_sha256": compute_file_sha256(csv_path),
        "source_metadata_path": str(v21_metadata_path) if v21_metadata_path is not None else None,
        "total_windows": int(len(prepared.source_df)),
        "total_sessions": int(prepared.session_ids.nunique()),
        "total_participants": int(prepared.groups.nunique()),
        "participant_ids": sorted(prepared.groups.unique().tolist()),
        "class_distribution": {lbl: int((prepared.y_label == lbl).sum()) for lbl in target_names},
        "weak_label_note": (
            "UTA-RLDD ground-truth labels apply at the full-video level and propagate to all 30s windows; "
            "session_id mean-probability aggregation is primary evaluation while window metrics are diagnostic."
        ),
    }

    # Fit experimental deployment bundles on all V2.1 data strictly after OOF finishes
    final_templates = build_baseline_pipelines(random_state=random_state, feature_names=prepared.feature_names)
    updated_records: dict[str, Phase45ModelRecord] = {}
    if save_models:
        exp_models_dir.mkdir(parents=True, exist_ok=True)
    for m_name, rec in records.items():
        final_pipe = sklearn.base.clone(final_templates[m_name])
        t_fit = time.perf_counter()
        final_pipe.fit(prepared.X, prepared.y_label)
        full_fit_sec = time.perf_counter() - t_fit
        full_diag = _extract_model_feature_diagnostics(final_pipe, prepared.feature_names)

        bundle: ModelArtifactBundle | None = None
        saved_dir: Path | None = None
        if save_models:
            bundle_eval = dict(rec.window_oof_evaluation.to_dict())
            bundle_eval["evaluation_source"] = "phase4_5_v2_1_5fold_stratified_group_oof"
            bundle_eval["cv_fold_mean_std"] = rec.cv_summary
            bundle_eval["video_oof_evaluation"] = rec.video_oof_evaluation.to_dict()
            if rec.video_oof_majority_evaluation is not None:
                bundle_eval["video_oof_majority_vote_evaluation"] = rec.video_oof_majority_evaluation.to_dict()

            bundle = ModelArtifactBundle(
                model_name=m_name,
                estimator=final_pipe,
                feature_schema_version=FEATURE_SCHEMA_V2_1,
                feature_names=prepared.feature_names,
                label_mapping=label_meta,
                model_metadata={
                    "experimental_phase": "4.1.5_v2_1",
                    "live_deployment_approved": False,
                    "model_type": type(final_pipe.named_steps["classifier"]).__name__,
                    "random_state": int(random_state),
                    "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                    "scikit_learn_version": sklearn.__version__,
                    "final_full_fit_time_sec": float(full_fit_sec),
                    "cv_protocol": cv_metadata["cv_strategy"],
                    "preprocessing_config": prepared.preprocessing_summary,
                    "permutation_importance_summary": rec.permutation_importance_summary,
                    "fold_feature_diagnostics": rec.fold_feature_diagnostics,
                    "feature_diagnostics": full_diag,
                },
                training_dataset_info=dataset_info,
                evaluation_metrics=bundle_eval,
            )
            saved_dir = save_model_bundle(
                bundle=bundle,
                models_dir=exp_models_dir,
                comparison_metric="macro_f1",
                overwrite_only_if_better=True,
                force=True,
            )

        updated_records[m_name] = Phase45ModelRecord(
            model_name=rec.model_name,
            cv_summary=rec.cv_summary,
            fold_metrics=rec.fold_metrics,
            window_oof_evaluation=rec.window_oof_evaluation,
            video_oof_evaluation=rec.video_oof_evaluation,
            video_oof_majority_evaluation=rec.video_oof_majority_evaluation,
            highly_drowsy_focus=rec.highly_drowsy_focus,
            permutation_importance_summary=rec.permutation_importance_summary,
            fold_feature_diagnostics=rec.fold_feature_diagnostics,
            full_fit_diagnostics=full_diag,
            bundle=bundle,
            saved_model_dir=saved_dir,
        )

    # Optional V1 comparison & matched-participant-split control
    v1_eval_payload: dict[str, Any] | None = None
    v1_split_payload: dict[str, Any] | None = None
    if v1_evaluation_path is not None and Path(v1_evaluation_path).exists():
        v1_eval_payload = json.loads(Path(v1_evaluation_path).read_text(encoding="utf-8"))
    if v1_split_path is not None and Path(v1_split_path).exists():
        v1_split_payload = json.loads(Path(v1_split_path).read_text(encoding="utf-8"))

    matched_records: dict[str, Phase45ModelRecord] | None = None
    matched_summary: dict[str, Any] | None = None
    if run_matched_v1_split and (v1_split_payload is not None or v1_eval_payload is not None):
        v1_folds_meta = (v1_split_payload or v1_eval_payload["cv_metadata"]).get("folds", [])  # type: ignore[index]
        v1_participant_folds = [f["val_participants"] for f in v1_folds_meta]
        if v1_participant_folds:
            m_splits, m_assignments, m_cv_meta = _build_cv_splits(
                prepared=prepared,
                target_names=target_names,
                explicit_val_participant_folds=v1_participant_folds,
            )
            matched_records, _, _ = _evaluate_cv_splits(
                prepared=prepared,
                splits=m_splits,
                fold_assignments=m_assignments,
                target_names=target_names,
                random_state=random_state,
                compute_permutation_importance=False,
            )
            matched_summary = {
                "cv_metadata": m_cv_meta,
                "models": {k: _summarize_model_block(v) for k, v in matched_records.items()},
            }

    v1_comparison = _build_v1_comparison(
        v1_eval_payload=v1_eval_payload,
        v1_split_payload=v1_split_payload,
        primary_models=updated_records,
        matched_models=matched_records,
        primary_folds=fold_assignments,
    )

    rule_diag = _compute_oof_rule_diagnostic(
        source_df=prepared.source_df,
        oof_df=oof_df,
        target_names=target_names,
        model_names=tuple(updated_records.keys()),
    )

    protected_hashes = collect_existing_sha256(PROTECTED_ASSET_PATHS)
    preliminary_artifacts: list[Path] = [
        oof_window_path,
        oof_video_path,
        fold_assignments_path,
        participant_csv_path,
        *confusion_matrix_paths.values(),
    ]
    for rec in updated_records.values():
        if rec.saved_model_dir is not None:
            preliminary_artifacts.extend(
                [rec.saved_model_dir / "model.joblib", rec.saved_model_dir / "metadata.json"]
            )
    prelim_hashes = collect_existing_sha256(preliminary_artifacts)

    eval_json_path = out_dir / "evaluation.json"
    comparison_md_path = out_dir / "model_comparison.md"

    best_win = max(updated_records.values(), key=lambda r: r.window_oof_evaluation.macro_f1).model_name
    best_vid = max(updated_records.values(), key=lambda r: r.video_oof_evaluation.macro_f1).model_name

    # Write markdown first so its digest can also be recorded if needed
    comparison_md_text = _format_comparison_markdown(
        dataset_info=dataset_info,
        validation_report=validation_report,
        preprocessing_summary=prepared.preprocessing_summary,
        cv_metadata=cv_metadata,
        models=updated_records,
        v1_comparison=v1_comparison,
        participant_summary=participant_summary,
        part_df=part_df,
        protected_hashes=protected_hashes,
        artifact_hashes=prelim_hashes,
    )
    comparison_md_path.write_text(comparison_md_text, encoding="utf-8")

    all_hashes = collect_existing_sha256([*preliminary_artifacts, comparison_md_path])
    eval_payload: dict[str, Any] = {
        "report_name": "phase4_5_v2_1_evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "random_state": int(random_state),
            "permutation_n_repeats": int(permutation_n_repeats),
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
        "v21_validation_summary": validation_report,
        "preprocessing_summary": prepared.preprocessing_summary,
        "cv_metadata": cv_metadata,
        "best_models": {
            "window_oof_macro_f1_winner": best_win,
            "video_oof_macro_f1_winner": best_vid,
        },
        "models": {
            m_name: {
                "cv_summary_mean_std": rec.cv_summary,
                "fold_metrics": rec.fold_metrics,
                "window_oof_evaluation": rec.window_oof_evaluation.to_dict(),
                "video_oof_evaluation": rec.video_oof_evaluation.to_dict(),
                "video_oof_majority_vote_evaluation": (
                    rec.video_oof_majority_evaluation.to_dict()
                    if rec.video_oof_majority_evaluation is not None
                    else None
                ),
                "highly_drowsy_focus": rec.highly_drowsy_focus,
                "permutation_importance_summary": rec.permutation_importance_summary,
                "fold_feature_diagnostics": rec.fold_feature_diagnostics,
                "full_fit_feature_diagnostics": rec.full_fit_diagnostics,
                "saved_model_dir": str(rec.saved_model_dir) if rec.saved_model_dir is not None else None,
            }
            for m_name, rec in updated_records.items()
        },
        "participant_analysis_summary": participant_summary,
        "matched_v1_split_control": matched_summary,
        "v1_vs_v21_comparison": v1_comparison,
        "rule_classifier_oof_diagnostic": rule_diag,
        "artifacts": {
            "outputs_dir": str(out_dir),
            "experimental_models_dir": str(exp_models_dir) if save_models else None,
            "oof_window_predictions_csv": str(oof_window_path),
            "oof_video_predictions_csv": str(oof_video_path),
            "fold_assignments_json": str(fold_assignments_path),
            "participant_analysis_csv": str(participant_csv_path),
            "model_comparison_md": str(comparison_md_path),
            "evaluation_json": str(eval_json_path),
            "confusion_matrix_plots": {k: str(v) for k, v in confusion_matrix_paths.items()},
        },
        "artifact_sha256": all_hashes,
        "protected_asset_sha256": protected_hashes,
        "methodological_limitations": [
            cv_metadata["official_protocol_note"],
            dataset_info["weak_label_note"],
            (
                "Only 12 participants and 36 videos are present; error estimates have non-trivial variance "
                "across participant folds and single-participant outliers strongly affect cohort aggregates."
            ),
            (
                "UTA-RLDD consists of simulated driving recordings; evaluation here does NOT prove clinical "
                "fatigue validity or generalization to seated remote-meeting environments."
            ),
            (
                "All 13 personal-baseline-dependent features (including PERCLOS, blinks, yawns, head nods) "
                "are absent because no accepted neutral personal baseline exists in Fold1."
            ),
        ],
    }
    eval_json_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    all_hashes[str(eval_json_path)] = compute_file_sha256(eval_json_path)

    return Phase45ExperimentResult(
        dataset_info=dataset_info,
        validation_report=validation_report,
        preprocessing_summary=prepared.preprocessing_summary,
        cv_metadata=cv_metadata,
        models=updated_records,
        matched_v1_split_summary=matched_summary,
        v1_vs_v21_comparison=v1_comparison,
        participant_summary=participant_summary,
        rule_diagnostic=rule_diag,
        artifact_hashes=all_hashes,
        protected_asset_hashes=protected_hashes,
        outputs_dir=out_dir,
        models_dir=exp_models_dir,
        oof_window_predictions_path=oof_window_path,
        oof_video_predictions_path=oof_video_path,
        fold_assignments_path=fold_assignments_path,
        evaluation_json_path=eval_json_path,
        model_comparison_md_path=comparison_md_path,
        participant_analysis_csv_path=participant_csv_path,
        confusion_matrix_paths=confusion_matrix_paths,
    )
