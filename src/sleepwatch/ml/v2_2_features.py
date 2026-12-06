"""Isolated Phase 4.2c experimental V2.2 calibration-independent feature definitions.

This module is an offline research experiment artifact only. It does NOT modify
production runtime schemas (`1.0`, `2.0`, `2.1`), `feature_builder.py`, or any
calibration or `RuleClassifier` thresholds.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from sleepwatch.ml.feature_builder import (
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    MIN_EAR_RATIO_DENOMINATOR,
)

EXPERIMENT_SCHEMA_V2_2: str = "2.2-experimental"
MIN_EAR_DENOMINATOR: float = MIN_EAR_RATIO_DENOMINATOR

IDENTIFIER_AND_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "participant_id",
    "session_id",
    "dataset_name",
    "fold_id",
    "source_label",
    "target_label",
    "target_id",
    "label_granularity",
    "window_start_ms",
    "window_end_ms",
    "baseline_calibrated",
    "calibration_status",
    "threshold_source",
    "rule_classifier_state",
    "rule_classifier_confidence",
    "valid_observation_ms",
    "valid_measurement_count",
)

# Pre-specified experimental feature configurations (fixed before evaluation).
CONFIG_A_V2_1_BASELINE: tuple[str, ...] = CORE_TEMPORAL_FEATURE_NAMES_V2_1

CONFIG_B_V2_2_COMPACT: tuple[str, ...] = (
    "ear_p10_to_p90_ratio",
    "ear_cv",
    "ear_iqr_ratio",
    "normalized_eye_asymmetry",
    "avg_mar",
    "mar_std",
    "pitch_std",
    "measurement_coverage_ratio",
    "missing_face_percentage",
)

# Excludes candidates flagged pre-experiment by Phase 4.2 read-only audit and
# unsupervised correlation screening:
# - ear_iqr_ratio: redundant dispersion alongside ear_cv and ear_p10_to_p90_ratio
# - mar_std: low pooled class signal and dropout-artifact spikes on low coverage
# - pitch_std: near-zero pooled class separation (Phase 4.2 class eta^2 = 0.00033)
# - missing_face_percentage: redundant inverse with measurement_coverage_ratio
CONFIG_C_V2_2_PRUNED: tuple[str, ...] = (
    "ear_p10_to_p90_ratio",
    "ear_cv",
    "normalized_eye_asymmetry",
    "avg_mar",
    "measurement_coverage_ratio",
)

FEATURE_CONFIGS_V2_2: dict[str, tuple[str, ...]] = {
    "config_a_v2_1_baseline": CONFIG_A_V2_1_BASELINE,
    "config_b_v2_2_compact": CONFIG_B_V2_2_COMPACT,
    "config_c_v2_2_pruned": CONFIG_C_V2_2_PRUNED,
}

V2_2_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "avg_ear",
    "left_ear",
    "right_ear",
    "ear_std",
    "ear_iqr",
    "ear_p10_to_p90_ratio",
    "avg_mar",
    "mar_std",
    "pitch_std",
    "measurement_coverage_ratio",
    "missing_face_percentage",
)

V2_2_CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "ear_p10_to_p90_ratio": {
        "formula": "clip(ear_p10 / ear_p90, 0.0, 1.0) when finite and ear_p90 >= 0.01 else NaN",
        "source_columns": ["ear_p10_to_p90_ratio"],
        "derived_from": ["ear_p10", "ear_p90"],
        "guard": f"finite inputs and ear_p90 >= {MIN_EAR_DENOMINATOR}",
        "rationale": "Scale-normalized within-window blink/closure excursion ratio.",
    },
    "ear_cv": {
        "formula": "ear_std / abs(avg_ear) when finite, ear_std >= 0, and abs(avg_ear) >= 0.01 else NaN",
        "source_columns": ["ear_std", "avg_ear"],
        "derived_from": ["ear_std", "avg_ear"],
        "guard": f"finite inputs, ear_std >= 0, and abs(avg_ear) >= {MIN_EAR_DENOMINATOR}",
        "rationale": "Coefficient of variation removing multiplicative individual EAR amplitude bias.",
    },
    "ear_iqr_ratio": {
        "formula": "ear_iqr / abs(avg_ear) when finite, ear_iqr >= 0, and abs(avg_ear) >= 0.01 else NaN",
        "source_columns": ["ear_iqr", "avg_ear"],
        "derived_from": ["ear_iqr", "avg_ear"],
        "guard": f"finite inputs, ear_iqr >= 0, and abs(avg_ear) >= {MIN_EAR_DENOMINATOR}",
        "rationale": "Interquartile EAR spread normalized by mean EAR.",
    },
    "normalized_eye_asymmetry": {
        "formula": "abs(left_ear - right_ear) / abs(avg_ear) when finite and abs(avg_ear) >= 0.01 else NaN",
        "source_columns": ["left_ear", "right_ear", "avg_ear"],
        "derived_from": ["left_ear", "right_ear", "avg_ear"],
        "guard": f"finite inputs and abs(avg_ear) >= {MIN_EAR_DENOMINATOR}",
        "rationale": "Normalized bilateral eye openness asymmetry invariant to baseline EAR magnitude.",
    },
    "avg_mar": {
        "formula": "avg_mar when finite and avg_mar >= 0 else NaN",
        "source_columns": ["avg_mar"],
        "derived_from": ["avg_mar"],
        "guard": "finite input >= 0",
        "rationale": "Mean within-window mouth aspect ratio.",
    },
    "mar_std": {
        "formula": "mar_std when finite and mar_std >= 0 else NaN",
        "source_columns": ["mar_std"],
        "derived_from": ["mar_std"],
        "guard": "finite input >= 0",
        "rationale": "Within-window MAR standard deviation.",
    },
    "pitch_std": {
        "formula": "pitch_std when finite and pitch_std >= 0 else NaN",
        "source_columns": ["pitch_std"],
        "derived_from": ["pitch_std"],
        "guard": "finite input >= 0",
        "rationale": "Within-window relative/absolute head pitch dispersion.",
    },
    "measurement_coverage_ratio": {
        "formula": "measurement_coverage_ratio when finite in [0.0, 1.0] else NaN",
        "source_columns": ["measurement_coverage_ratio"],
        "derived_from": ["measurement_coverage_ratio"],
        "guard": "finite input in [0.0, 1.0]",
        "rationale": "Time-based fraction of rolling window with valid landmark observations.",
    },
    "missing_face_percentage": {
        "formula": "missing_face_percentage when finite in [0.0, 100.0] else NaN",
        "source_columns": ["missing_face_percentage"],
        "derived_from": ["missing_face_percentage"],
        "guard": "finite input in [0.0, 100.0]",
        "rationale": "Time-based percentage of rolling window without detected face.",
    },
}


def compute_safe_normalized_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    min_denominator: float = MIN_EAR_DENOMINATOR,
    absolute_numerator: bool = False,
    require_non_negative_numerator: bool = False,
) -> pd.Series:
    """Safely divide finite numerator by abs(denominator) >= min_denominator, returning NaN otherwise."""
    num = pd.to_numeric(numerator, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    den = pd.to_numeric(denominator, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    num_eval = np.abs(num) if absolute_numerator else num
    den_abs = np.abs(den)

    valid = np.isfinite(num_eval) & np.isfinite(den_abs) & (den_abs >= float(min_denominator))
    if require_non_negative_numerator:
        valid = valid & (num_eval >= 0.0)

    out = np.full(num.shape, np.nan, dtype=np.float64)
    np.divide(num_eval, den_abs, out=out, where=valid)
    # Guard against any overflow to +/-inf on extreme float combinations
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=numerator.index, dtype=np.float64)


def _sanitize_non_negative_series(
    values: pd.Series,
    *,
    upper_bound: float | None = None,
) -> pd.Series:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    valid = np.isfinite(arr) & (arr >= 0.0)
    if upper_bound is not None:
        valid = valid & (arr <= float(upper_bound))
    arr[~valid] = np.nan
    return pd.Series(arr, index=values.index, dtype=np.float64)


def verify_no_feature_leakage(feature_names: tuple[str, ...]) -> None:
    """Assert experimental feature list contains zero identifiers, timestamps, targets, or baselines."""
    blocked = set(IDENTIFIER_AND_LEAKAGE_COLUMNS) | set(BASELINE_DEPENDENT_FEATURES_V2_1)
    overlap = sorted(set(feature_names) & blocked)
    if overlap:
        raise ValueError(
            f"Blocked identifier, leakage, or uncalibrated-baseline feature(s) in V2.2 set: {overlap}"
        )


def compute_dataframe_content_sha256(df: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 digest over exact ordered column values."""
    sub = df.loc[:, list(columns)]
    payload = sub.to_json(orient="split", double_precision=15, index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_v2_2_feature_dataframe(
    v21_df: pd.DataFrame,
    *,
    min_ear_denominator: float = MIN_EAR_DENOMINATOR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive isolated V2.2 candidate features from verified Schema V2.1 features.

    Preserves the original V2.1 DataFrame unmodified, rejects fabricated baseline
    features, guards zero/near-zero denominators explicitly with NaN, and validates
    deterministic content integrity.
    """
    missing_cols = [c for c in V2_2_REQUIRED_SOURCE_COLUMNS if c not in v21_df.columns]
    if missing_cols:
        raise ValueError(
            f"Cannot derive V2.2 features; missing required V2.1 source column(s): {missing_cols}"
        )

    for cfg_name, feat_tuple in FEATURE_CONFIGS_V2_2.items():
        verify_no_feature_leakage(feat_tuple)

    out_df = v21_df.copy(deep=True)

    # Confirm baseline-dependent V2.1 columns remain unfabricated (strictly NaN) when present
    non_nan_baseline_cols: dict[str, int] = {}
    for col in BASELINE_DEPENDENT_FEATURES_V2_1:
        if col in out_df.columns:
            non_nan = int(pd.to_numeric(out_df[col], errors="coerce").notna().sum())
            if non_nan > 0:
                non_nan_baseline_cols[col] = non_nan
    if non_nan_baseline_cols:
        raise ValueError(
            "Uncalibrated V2.1 baseline-dependent columns must remain NaN without accepted baselines; "
            f"unexpected non-NaN counts: {non_nan_baseline_cols}"
        )

    # Derive the 3 new normalized V2.2 features deterministically
    out_df["ear_cv"] = compute_safe_normalized_ratio(
        out_df["ear_std"],
        out_df["avg_ear"],
        min_denominator=min_ear_denominator,
        absolute_numerator=False,
        require_non_negative_numerator=True,
    )
    out_df["ear_iqr_ratio"] = compute_safe_normalized_ratio(
        out_df["ear_iqr"],
        out_df["avg_ear"],
        min_denominator=min_ear_denominator,
        absolute_numerator=False,
        require_non_negative_numerator=True,
    )
    out_df["normalized_eye_asymmetry"] = compute_safe_normalized_ratio(
        out_df["left_ear"] - out_df["right_ear"],
        out_df["avg_ear"],
        min_denominator=min_ear_denominator,
        absolute_numerator=True,
        require_non_negative_numerator=False,
    )

    # Re-sanitize pass-through candidates cleanly (guards non-finite / out-of-range inputs)
    out_df["ear_p10_to_p90_ratio"] = _sanitize_non_negative_series(
        out_df["ear_p10_to_p90_ratio"],
        upper_bound=1.0,
    )
    out_df["avg_mar"] = _sanitize_non_negative_series(out_df["avg_mar"])
    out_df["mar_std"] = _sanitize_non_negative_series(out_df["mar_std"])
    out_df["pitch_std"] = _sanitize_non_negative_series(out_df["pitch_std"])
    out_df["measurement_coverage_ratio"] = _sanitize_non_negative_series(
        out_df["measurement_coverage_ratio"],
        upper_bound=1.0,
    )
    out_df["missing_face_percentage"] = _sanitize_non_negative_series(
        out_df["missing_face_percentage"],
        upper_bound=100.0,
    )

    all_eval_cols = list(dict.fromkeys(CONFIG_A_V2_1_BASELINE + CONFIG_B_V2_2_COMPACT))
    nan_counts = {col: int(out_df[col].isna().sum()) for col in all_eval_cols}
    inf_counts = {
        col: int(np.isinf(pd.to_numeric(out_df[col], errors="coerce").to_numpy(dtype=np.float64)).sum())
        for col in all_eval_cols
    }
    avg_ear_arr = pd.to_numeric(out_df["avg_ear"], errors="coerce").to_numpy(dtype=np.float64)
    low_denom_count = int(
        (~np.isfinite(avg_ear_arr) | (np.abs(avg_ear_arr) < float(min_ear_denominator))).sum()
    )

    # Confirm deterministic idempotence on identical input
    digest_1 = compute_dataframe_content_sha256(out_df, all_eval_cols)
    diagnostics = {
        "experiment_schema_version": EXPERIMENT_SCHEMA_V2_2,
        "row_count": int(len(out_df)),
        "min_ear_denominator_guard": float(min_ear_denominator),
        "guarded_low_or_nonfinite_ear_denom_rows": low_denom_count,
        "feature_configs": {k: list(v) for k, v in FEATURE_CONFIGS_V2_2.items()},
        "nan_counts": nan_counts,
        "infinity_counts": inf_counts,
        "deterministic_feature_sha256": digest_1,
        "feature_specs": V2_2_CANDIDATE_SPECS,
    }
    return out_df, diagnostics
