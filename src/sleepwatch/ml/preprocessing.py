"""Deterministic feature selection, zero-blink imputation, and validation for Phase 4 ML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from sleepwatch.ml.feature_builder import (
    ALL_METADATA_COLUMNS,
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMAS_BY_VERSION,
    FEATURE_SCHEMA_V2_1,
    METADATA_COLUMNS,
    UNBASELINE_EXCLUDED_FEATURES,
)

APPROVED_TARGET_MAPPING: dict[str, int] = {
    "ALERT": 0,
    "SLIGHTLY_DROWSY": 1,
    "HIGHLY_DROWSY": 2,
}


@dataclass(frozen=True)
class PreparedFeatureDataset:
    """Validated ML input matrix paired with metadata series and preprocessing audit."""

    X: pd.DataFrame
    y_label: pd.Series
    y_id: pd.Series
    groups: pd.Series
    session_ids: pd.Series
    source_df: pd.DataFrame
    feature_names: tuple[str, ...]
    excluded_features: tuple[str, ...]
    excluded_metadata_columns: tuple[str, ...]
    preprocessing_summary: dict[str, Any]


class ZeroBlinkDurationImputer(BaseEstimator, TransformerMixin):
    """Fill ``avg_blink_duration_ms`` with 0.0 strictly when blink count/rate == 0.0.

    This transformation is purely row-local (depends only on a single window's own
    ``blink_count`` or ``blink_rate_per_min`` and ``avg_blink_duration_ms``), so placing it inside scikit-learn
    Pipelines ensures identical behavior during cross-validation, evaluation, and live
    ``MLPredictor`` inference without leaking statistics across splits.
    """

    def __init__(
        self,
        feature_names: tuple[str, ...] = CORE_TEMPORAL_FEATURE_NAMES,
        blink_count_col: str = "blink_count",
        blink_rate_col: str = "blink_rate_per_min",
        blink_duration_col: str = "avg_blink_duration_ms",
        zero_value: float = 0.0,
    ) -> None:
        self.feature_names = feature_names
        self.blink_count_col = blink_count_col
        self.blink_rate_col = blink_rate_col
        self.blink_duration_col = blink_duration_col
        self.zero_value = zero_value

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore pickled instances safely, backfilling attributes added after V1."""
        self.__dict__.update(state)
        self.__dict__.setdefault("feature_names", CORE_TEMPORAL_FEATURE_NAMES)
        self.__dict__.setdefault("blink_count_col", "blink_count")
        self.__dict__.setdefault("blink_rate_col", "blink_rate_per_min")
        self.__dict__.setdefault("blink_duration_col", "avg_blink_duration_ms")
        self.__dict__.setdefault("zero_value", 0.0)

    def _resolve_indices(self, columns: list[str] | tuple[str, ...] | None = None) -> tuple[int | None, int | None]:
        feature_names = getattr(self, "feature_names", CORE_TEMPORAL_FEATURE_NAMES)
        blink_count_col = getattr(self, "blink_count_col", "blink_count")
        blink_rate_col = getattr(self, "blink_rate_col", "blink_rate_per_min")
        blink_duration_col = getattr(self, "blink_duration_col", "avg_blink_duration_ms")

        names = list(columns) if columns is not None else list(feature_names)
        if blink_count_col in names:
            blink_idx: int | None = names.index(blink_count_col)
        elif blink_rate_col in names:
            blink_idx = names.index(blink_rate_col)
        else:
            blink_idx = None
        dur_idx = names.index(blink_duration_col) if blink_duration_col in names else None
        return blink_idx, dur_idx

    def fit(self, X: Any, y: Any = None) -> ZeroBlinkDurationImputer:
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        else:
            arr = np.asarray(X, dtype=np.float64)
            self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            columns = list(X.columns)
            arr = X.to_numpy(dtype=np.float64, copy=True)
        else:
            columns = None
            arr = np.asarray(X, dtype=np.float64).copy()

        blink_idx, dur_idx = self._resolve_indices(columns)
        if blink_idx is not None and dur_idx is not None and arr.shape[0] > 0:
            zero_blink_missing = (arr[:, blink_idx] == 0.0) & np.isnan(arr[:, dur_idx])
            arr[zero_blink_missing, dur_idx] = float(self.zero_value)
        return arr


def prepare_unbaseline_dataset(
    features_df: pd.DataFrame,
    feature_names: tuple[str, ...] = CORE_TEMPORAL_FEATURE_NAMES,
    excluded_features: tuple[str, ...] | None = None,
    label_col: str = "target_label",
    target_id_col: str = "target_id",
    group_col: str = "participant_id",
    session_col: str = "session_id",
    expected_label_mapping: dict[str, int] | None = None,
    require_complete: bool = True,
) -> PreparedFeatureDataset:
    """Validate columns/labels, drop baseline-dependent features, and apply zero-blink rule.

    For V1.0 and V2.0, drops the 5 ``relative_*`` columns when ``excluded_features``
    is omitted. For calibration-independent V2.1 (``CORE_TEMPORAL_FEATURE_NAMES_V2_1``),
    excludes all 13 personal-baseline-dependent features (including NaN ``perclos``,
    blink, yawn, and head-nod columns) so uncalibrated training never fails or uses zeros.
    Never mutates ``features_df`` in place or modifies source CSV files.
    """
    if features_df.empty:
        raise ValueError("Input features DataFrame is empty.")

    effective_excluded = (
        tuple(excluded_features)
        if excluded_features is not None
        else (
            BASELINE_DEPENDENT_FEATURES_V2_1
            if tuple(feature_names) == CORE_TEMPORAL_FEATURE_NAMES_V2_1
            else UNBASELINE_EXCLUDED_FEATURES
        )
    )

    metadata_overlap = sorted(set(feature_names) & set(ALL_METADATA_COLUMNS))
    if metadata_overlap:
        raise ValueError(
            f"Data leakage blocked: metadata columns found in model inputs: {metadata_overlap}"
        )

    excluded_overlap = sorted(set(feature_names) & set(effective_excluded))
    if excluded_overlap:
        raise ValueError(
            f"Excluded baseline-dependent features still present in model inputs: {excluded_overlap}"
        )

    required_cols = list(feature_names) + [label_col, group_col]
    missing_cols = sorted(set(required_cols) - set(features_df.columns))
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required columns: {missing_cols}")

    work_df = features_df.reset_index(drop=True).copy()

    # Validate target labels and target ID mapping
    label_mapping = dict(expected_label_mapping or APPROVED_TARGET_MAPPING)
    y_label = work_df[label_col].astype(str)
    unknown_labels = sorted(set(y_label.unique()) - set(label_mapping.keys()))
    if unknown_labels:
        raise ValueError(
            f"Unexpected target labels found: {unknown_labels}. Expected {sorted(label_mapping.keys())}."
        )

    if target_id_col in work_df.columns:
        y_id = work_df[target_id_col].astype(int)
        for lbl, tid in zip(y_label.tolist(), y_id.tolist()):
            if label_mapping[lbl] != tid:
                raise ValueError(
                    f"Label mapping mismatch: {label_col}={lbl!r} paired with {target_id_col}={tid} "
                    f"(expected {label_mapping[lbl]})."
                )
    else:
        y_id = y_label.map(label_mapping).astype(int)

    groups = work_df[group_col].astype(str)
    session_ids = (
        work_df[session_col].astype(str)
        if session_col in work_df.columns
        else work_df.get("sample_id", pd.Series([""] * len(work_df))).astype(str)
    )

    # Extract only approved numeric features
    X = work_df.loc[:, list(feature_names)].apply(pd.to_numeric, errors="coerce").astype(np.float64)

    raw_nan_counts = {col: int(X[col].isna().sum()) for col in feature_names if X[col].isna().any()}
    avg_blink_nan_before = int(X["avg_blink_duration_ms"].isna().sum()) if "avg_blink_duration_ms" in X.columns else 0
    avg_blink_zero_blink_nan = 0
    avg_blink_nonzero_blink_nan = 0

    blink_indicator_col = (
        "blink_count"
        if "blink_count" in X.columns
        else ("blink_rate_per_min" if "blink_rate_per_min" in X.columns else None)
    )
    if "avg_blink_duration_ms" in X.columns and blink_indicator_col is not None:
        zero_blink_mask = (X[blink_indicator_col] == 0.0) & X["avg_blink_duration_ms"].isna()
        nonzero_blink_mask = (X[blink_indicator_col] > 0.0) & X["avg_blink_duration_ms"].isna()
        avg_blink_zero_blink_nan = int(zero_blink_mask.sum())
        avg_blink_nonzero_blink_nan = int(nonzero_blink_mask.sum())
        if avg_blink_nonzero_blink_nan > 0:
            raise ValueError(
                f"Found {avg_blink_nonzero_blink_nan} rows where avg_blink_duration_ms is missing "
                f"even though {blink_indicator_col} > 0."
            )
        X.loc[zero_blink_mask, "avg_blink_duration_ms"] = 0.0
        zero_blink_rule_desc = (
            f"avg_blink_duration_ms filled with 0.0 specifically when {blink_indicator_col} == 0"
        )
    else:
        zero_blink_rule_desc = (
            "Not applicable (blink features excluded as personal-baseline-dependent in selected schema)"
        )

    remaining_nan_counts = {col: int(X[col].isna().sum()) for col in feature_names if X[col].isna().any()}
    remaining_inf_counts = {
        col: int(np.isinf(X[col].to_numpy(dtype=np.float64)).sum())
        for col in feature_names
        if np.isinf(X[col].to_numpy(dtype=np.float64)).any()
    }

    if require_complete and (remaining_nan_counts or remaining_inf_counts):
        raise ValueError(
            f"Prepared ML feature matrix still contains non-finite values: "
            f"nans={remaining_nan_counts}, infs={remaining_inf_counts}."
        )

    present_metadata = tuple(col for col in ALL_METADATA_COLUMNS if col in work_df.columns)
    present_excluded_features = tuple(col for col in effective_excluded if col in work_df.columns)
    if tuple(feature_names) in FEATURE_SCHEMAS_BY_VERSION.get(FEATURE_SCHEMA_V2_1, ()):
        inferred_source_count = len(FEATURE_NAMES_V2_1)
    elif tuple(feature_names) in FEATURE_SCHEMAS_BY_VERSION["2.0"]:
        inferred_source_count = len(FEATURE_NAMES_V2)
    else:
        inferred_source_count = len(FEATURE_NAMES)

    summary: dict[str, Any] = {
        "source_row_count": int(len(work_df)),
        "source_feature_count": inferred_source_count,
        "selected_feature_count": len(feature_names),
        "selected_feature_names": list(feature_names),
        "excluded_baseline_features": list(effective_excluded),
        "present_excluded_baseline_features": list(present_excluded_features),
        "excluded_metadata_columns": list(present_metadata),
        "metadata_leakage_check_passed": True,
        "label_mapping_verified": label_mapping,
        "raw_missing_counts_before_imputation": raw_nan_counts,
        "zero_blink_duration_rule": zero_blink_rule_desc,
        "avg_blink_duration_ms_nan_before": avg_blink_nan_before,
        "avg_blink_duration_ms_filled_zero_count": avg_blink_zero_blink_nan,
        "avg_blink_duration_ms_nonzero_blink_nan_count": avg_blink_nonzero_blink_nan,
        "remaining_nan_count_total": int(sum(remaining_nan_counts.values())),
        "remaining_inf_count_total": int(sum(remaining_inf_counts.values())),
        "in_pipeline_preprocessing": {
            "zero_blink_imputer": "ZeroBlinkDurationImputer (row-local blink_count/rate==0 -> 0.0 when blink columns present)",
            "missing_value_safeguard": "SimpleImputer(strategy='median', keep_empty_features=True) fit per train fold",
            "logistic_regression_scaler": "StandardScaler() fit strictly inside each training fold",
        },
    }

    return PreparedFeatureDataset(
        X=X,
        y_label=y_label,
        y_id=y_id,
        groups=groups,
        session_ids=session_ids,
        source_df=work_df,
        feature_names=tuple(feature_names),
        excluded_features=effective_excluded,
        excluded_metadata_columns=present_metadata,
        preprocessing_summary=summary,
    )
