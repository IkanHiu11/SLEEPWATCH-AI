"""Evaluation metrics, confusion matrix plotting, and reporting for held-out splits."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from sleepwatch.config import ML_OUTPUTS_DIR
from sleepwatch.ml.feature_builder import FEATURE_NAMES


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Comprehensive evaluation report for one trained classifier on held-out test data."""

    model_name: str
    target_names: tuple[str, ...]
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class_metrics: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]
    classification_report_text: str
    class_distribution: dict[str, int]
    train_time_sec: float | None
    inference_time_ms: float
    inference_ms_per_sample: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "target_names": list(self.target_names),
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "per_class_metrics": self.per_class_metrics,
            "confusion_matrix": self.confusion_matrix,
            "classification_report_text": self.classification_report_text,
            "class_distribution": self.class_distribution,
            "train_time_sec": self.train_time_sec,
            "inference_time_ms": self.inference_time_ms,
            "inference_ms_per_sample": self.inference_ms_per_sample,
        }


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray | list[str] | pd.Series,
    y_pred: np.ndarray | list[str] | pd.Series,
    target_names: list[str] | tuple[str, ...],
    train_time_sec: float | None = None,
    inference_time_ms: float = 0.0,
) -> ModelEvaluationResult:
    """Compute balanced, per-class, and confusion matrix metrics from predictions."""
    y_true_arr = np.asarray([str(v) for v in y_true])
    y_pred_arr = np.asarray([str(v) for v in y_pred])
    ordered_labels = [str(name) for name in target_names]

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=ordered_labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=ordered_labels, average="weighted", zero_division=0)
    )

    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=ordered_labels,
        zero_division=0,
    )
    macro_precision = float(np.mean(prec)) if len(prec) else 0.0
    macro_recall = float(np.mean(rec)) if len(rec) else 0.0
    per_class: dict[str, dict[str, float | int]] = {}
    class_dist: dict[str, int] = {}
    for idx, label in enumerate(ordered_labels):
        per_class[label] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_arr[idx]),
            "support": int(sup[idx]),
        }
        class_dist[label] = int(sup[idx])

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=ordered_labels).tolist()
    report_txt = str(
        classification_report(
            y_true_arr,
            y_pred_arr,
            labels=ordered_labels,
            zero_division=0,
        )
    )

    n_samples = max(1, len(y_true_arr))
    return ModelEvaluationResult(
        model_name=model_name,
        target_names=tuple(ordered_labels),
        accuracy=acc,
        balanced_accuracy=bal_acc,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class_metrics=per_class,
        confusion_matrix=cm,
        classification_report_text=report_txt,
        class_distribution=class_dist,
        train_time_sec=train_time_sec,
        inference_time_ms=float(inference_time_ms),
        inference_ms_per_sample=float(inference_time_ms) / float(n_samples),
    )


def evaluate_estimator(
    model_name: str,
    estimator: Any,
    test_df: pd.DataFrame,
    target_names: list[str] | tuple[str, ...],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    label_col: str = "target_label",
    train_time_sec: float | None = None,
) -> ModelEvaluationResult:
    """Run timed inference on held-out ``test_df`` and return ModelEvaluationResult."""
    X_test = test_df.loc[:, list(feature_names)]
    y_test = test_df[label_col].astype(str)

    t0 = time.perf_counter()
    y_pred = estimator.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return evaluate_predictions(
        model_name=model_name,
        y_true=y_test,
        y_pred=y_pred,
        target_names=target_names,
        train_time_sec=train_time_sec,
        inference_time_ms=elapsed_ms,
    )


def evaluate_oof_video_aggregation(
    model_name: str,
    oof_df: pd.DataFrame,
    target_names: list[str] | tuple[str, ...],
    prob_cols_by_class: dict[str, str] | None = None,
    pred_col: str | None = None,
    label_col: str = "target_label",
    video_col: str = "session_id",
    inference_time_ms: float = 0.0,
) -> tuple[ModelEvaluationResult, ModelEvaluationResult | None, pd.DataFrame]:
    """Aggregate window-level OOF predictions/probabilities by ``video_col`` (e.g., ``session_id``).

    Returns ``(mean_prob_or_primary_eval, majority_vote_eval_or_None, video_summary_df)``.
    Ensures every grouped video has a single consistent ground-truth label.
    """
    if oof_df.empty or video_col not in oof_df.columns:
        raise ValueError(f"Cannot aggregate by {video_col!r}: column missing or DataFrame empty.")

    ordered_labels = [str(lbl) for lbl in target_names]
    work = pd.DataFrame(
        {
            video_col: oof_df[video_col].astype(str).values,
            label_col: oof_df[label_col].astype(str).values,
        }
    )

    grouped_truth = work.groupby(video_col, sort=True)[label_col]
    inconsistent = [vid for vid, s in grouped_truth if s.nunique() != 1]
    if inconsistent:
        raise ValueError(
            f"Videos have inconsistent {label_col} labels across windows: {inconsistent[:5]}"
        )
    video_true = [str(s.iloc[0]) for _, s in grouped_truth]
    video_ids = [str(vid) for vid, _ in grouped_truth]
    window_counts = [int(len(s)) for _, s in grouped_truth]

    majority_ev: ModelEvaluationResult | None = None
    maj_preds: list[str] | None = None
    if pred_col is not None and pred_col in oof_df.columns:
        work["_pred"] = oof_df[pred_col].astype(str).values
        grouped_preds = work.groupby(video_col, sort=True)["_pred"]
        maj_preds = []
        for _, s in grouped_preds:
            counts = s.value_counts()
            top_count = counts.iloc[0]
            tied = sorted(str(lbl) for lbl, cnt in counts.items() if cnt == top_count)
            # Deterministic tie-break using canonical target_names order when tied
            chosen = next((lbl for lbl in ordered_labels if lbl in tied), tied[0])
            maj_preds.append(chosen)
        majority_ev = evaluate_predictions(
            model_name=f"{model_name}_video_majority_vote",
            y_true=video_true,
            y_pred=maj_preds,
            target_names=ordered_labels,
            inference_time_ms=inference_time_ms,
        )

    summary_data: dict[str, Any] = {
        video_col: video_ids,
        label_col: video_true,
        "window_count": window_counts,
    }
    if "participant_id" in oof_df.columns:
        work["participant_id"] = oof_df["participant_id"].astype(str).values
        summary_data["participant_id"] = [
            str(s.iloc[0]) for _, s in work.groupby(video_col, sort=True)["participant_id"]
        ]

    if prob_cols_by_class is not None:
        missing_prob_cols = [
            col for lbl in ordered_labels if (col := prob_cols_by_class.get(lbl)) not in oof_df.columns
        ]
        if missing_prob_cols:
            raise ValueError(f"Missing probability columns for OOF video aggregation: {missing_prob_cols}")

        for lbl in ordered_labels:
            col = prob_cols_by_class[lbl]
            work[f"_prob_{lbl}"] = oof_df[col].astype(float).values

        mean_probs = work.groupby(video_col, sort=True)[[f"_prob_{lbl}" for lbl in ordered_labels]].mean()
        mean_prob_preds = [
            str(ordered_labels[int(idx)]) for idx in np.argmax(mean_probs.to_numpy(), axis=1)
        ]
        for lbl in ordered_labels:
            summary_data[f"mean_prob_{lbl}"] = mean_probs[f"_prob_{lbl}"].to_numpy()
        summary_data["pred_mean_prob"] = mean_prob_preds
        if maj_preds is not None:
            summary_data["pred_majority_vote"] = maj_preds

        primary_ev = evaluate_predictions(
            model_name=f"{model_name}_video_aggregated",
            y_true=video_true,
            y_pred=mean_prob_preds,
            target_names=ordered_labels,
            inference_time_ms=inference_time_ms,
        )
        return primary_ev, majority_ev, pd.DataFrame(summary_data)

    if majority_ev is None or maj_preds is None:
        raise ValueError("Either prob_cols_by_class or pred_col must be provided for video aggregation.")

    summary_data["pred_majority_vote"] = maj_preds
    primary_ev = evaluate_predictions(
        model_name=f"{model_name}_video_aggregated",
        y_true=video_true,
        y_pred=maj_preds,
        target_names=ordered_labels,
        inference_time_ms=inference_time_ms,
    )
    return primary_ev, majority_ev, pd.DataFrame(summary_data)


def evaluate_video_level_aggregation(
    model_name: str,
    estimator: Any,
    test_df: pd.DataFrame,
    target_names: list[str] | tuple[str, ...],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    label_col: str = "target_label",
    video_col: str = "sample_id",
) -> ModelEvaluationResult | None:
    """Aggregate window-level predictions to video level (mean probability or majority vote).

    Addresses weak video-level labels (e.g., UTA-RLDD ~10-minute videos) by comparing
    aggregated video predictions directly against the dataset's video-level ground truth.
    """
    if test_df.empty or video_col not in test_df.columns:
        return None

    X_test = test_df.loc[:, list(feature_names)]
    agg_df = pd.DataFrame(
        {
            video_col: test_df[video_col].astype(str).values,
            label_col: test_df[label_col].astype(str).values,
        }
    )
    t0 = time.perf_counter()
    preds = [str(p) for p in estimator.predict(X_test)]
    agg_df["_pred"] = preds

    prob_map: dict[str, str] | None = None
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_test)
        classes = [str(c) for c in estimator.classes_]
        prob_map = {}
        for idx, cls_name in enumerate(classes):
            col_name = f"_prob_{cls_name}"
            agg_df[col_name] = probs[:, idx]
            prob_map[cls_name] = col_name
        # Ensure all target_names exist if estimator saw a subset
        for lbl in target_names:
            if str(lbl) not in prob_map:
                col_name = f"_prob_{lbl}"
                agg_df[col_name] = 0.0
                prob_map[str(lbl)] = col_name

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    primary_ev, _, _ = evaluate_oof_video_aggregation(
        model_name=model_name,
        oof_df=agg_df,
        target_names=target_names,
        prob_cols_by_class=prob_map,
        pred_col="_pred",
        label_col=label_col,
        video_col=video_col,
        inference_time_ms=elapsed_ms,
    )
    return primary_ev


def save_confusion_matrix_plot(
    cm: list[list[int]],
    target_names: tuple[str, ...] | list[str],
    title: str,
    output_path: Path,
) -> Path:
    """Render and save a Matplotlib confusion matrix image."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = list(target_names)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def save_evaluation_report(
    evaluations: list[ModelEvaluationResult],
    dataset_metadata: dict[str, Any],
    split_metadata: dict[str, Any],
    outputs_dir: Path = ML_OUTPUTS_DIR,
    report_name: str = "baseline_evaluation",
) -> Path:
    """Save reproducible evaluation JSON and confusion matrix plots under ``outputs/ml/``."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_paths: dict[str, str] = {}
    for ev in evaluations:
        cm_path = out_dir / f"{report_name}_cm_{ev.model_name}.png"
        save_confusion_matrix_plot(
            cm=ev.confusion_matrix,
            target_names=ev.target_names,
            title=f"Confusion Matrix ({ev.model_name})",
            output_path=cm_path,
        )
        plot_paths[ev.model_name] = str(cm_path)

    payload = {
        "report_name": report_name,
        "dataset_metadata": dataset_metadata,
        "split_metadata": split_metadata,
        "important_error_analysis": (
            "False negatives on HIGHLY_DROWSY (predicting ALERT when the participant is "
            "heavily fatigued) carry the highest attentiveness-miss cost. Accuracy alone "
            "can hide minority-class misses when Alert samples dominate; therefore "
            "balanced_accuracy, macro_f1, and per-class recall are prioritized."
        ),
        "domain_gap_warning": (
            "Metrics evaluated on driving datasets (such as UTA-RLDD) reflect driver "
            "monitoring conditions and do NOT prove generalization to seated meeting environments."
        ),
        "models": {ev.model_name: ev.to_dict() for ev in evaluations},
        "confusion_matrix_plots": plot_paths,
    }

    report_path = out_dir / f"{report_name}.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path
