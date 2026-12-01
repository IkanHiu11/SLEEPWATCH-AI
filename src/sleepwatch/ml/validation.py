"""Observation-aware missing-value and provenance validation for Schema V2.1 datasets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from sleepwatch.ml.feature_builder import (
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CALIBRATION_STATUS_UNAVAILABLE,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMA_V2_1,
    METADATA_COLUMNS_V2_1,
    MIN_EAR_RATIO_DENOMINATOR,
    THRESHOLD_SOURCE_UNAVAILABLE,
)
from sleepwatch.ml.preprocessing import APPROVED_TARGET_MAPPING


def validate_v21_dataset(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    min_valid_observation_ms: int = 10_000,
    window_duration_ms: int = 30_000,
    expected_sample_count: int | None = None,
    expected_participant_count: int | None = None,
    require_uncalibrated_provenance: bool = True,
    modality_sample_counts: dict[tuple[str, int, int], dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Validate an extracted V2.1 dataset according to observation-aware missing-value rules.

    Separates expected NaNs (uncalibrated baseline-dependent features, empty windows,
    insufficient observation windows, denominator guards, or <1/<2 valid modality samples)
    from unexpected NaNs, infinities, schema mismatches, duplicate windows, or fallback leaks.
    """
    errors: list[str] = []
    expected_columns = list(METADATA_COLUMNS_V2_1) + list(FEATURE_NAMES_V2_1)
    if list(df.columns) != expected_columns:
        errors.append(
            f"Column mismatch: expected {len(expected_columns)} V2.1 columns in exact order, "
            f"got {list(df.columns)}."
        )

    if df.empty:
        errors.append("Extracted DataFrame is empty.")
        return {
            "passed": False,
            "errors": errors,
            "total_windows": 0,
        }

    if metadata is not None:
        if metadata.get("feature_schema_version") != FEATURE_SCHEMA_V2_1:
            errors.append(
                f"Metadata feature_schema_version expected {FEATURE_SCHEMA_V2_1!r}, "
                f"got {metadata.get('feature_schema_version')!r}."
            )
        if require_uncalibrated_provenance and metadata.get("proxy_calibration_enabled") is not False:
            errors.append(
                f"Expected proxy_calibration_enabled=False in metadata, got {metadata.get('proxy_calibration_enabled')!r}."
            )

    n_rows = int(len(df))
    n_videos = int(df["sample_id"].astype(str).nunique()) if "sample_id" in df.columns else 0
    n_sessions = int(df["session_id"].astype(str).nunique()) if "session_id" in df.columns else 0
    n_participants = int(df["participant_id"].astype(str).nunique()) if "participant_id" in df.columns else 0

    if expected_sample_count is not None and n_videos != expected_sample_count:
        errors.append(f"Expected {expected_sample_count} unique videos (sample_id), found {n_videos}.")
    if expected_participant_count is not None and n_participants != expected_participant_count:
        errors.append(
            f"Expected {expected_participant_count} unique participants, found {n_participants}."
        )

    # Class mapping audit
    bad_label_pairs = 0
    for lbl, tid in zip(df["target_label"].astype(str), df["target_id"].astype(int)):
        if lbl not in APPROVED_TARGET_MAPPING or APPROVED_TARGET_MAPPING[lbl] != tid:
            bad_label_pairs += 1
    if bad_label_pairs > 0:
        errors.append(f"Found {bad_label_pairs} row(s) with invalid target_label/target_id mapping.")

    # Duplicate window audit & window boundary audit
    window_keys = list(
        zip(
            df["sample_id"].astype(str),
            df["window_start_ms"].astype(int),
            df["window_end_ms"].astype(int),
        )
    )
    duplicate_window_count = len(window_keys) - len(set(window_keys))
    if duplicate_window_count > 0:
        errors.append(f"Found {duplicate_window_count} duplicate (sample_id, window_start_ms, window_end_ms) rows.")

    w_starts = df["window_start_ms"].to_numpy(dtype=np.int64)
    w_ends = df["window_end_ms"].to_numpy(dtype=np.int64)
    w_spans = w_ends - w_starts
    bad_bounds = int(np.sum((w_starts < 0) | (w_ends <= w_starts) | (w_spans > int(window_duration_ms))))
    if bad_bounds > 0:
        errors.append(f"Found {bad_bounds} row(s) violating window boundary constraints.")

    # Provenance & uncalibrated baseline-dependent invariant checks
    baseline_dep_non_nan_counts: dict[str, int] = {}
    for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
        col_vals = pd.to_numeric(df[bfeat], errors="coerce").to_numpy(dtype=np.float64)
        non_nan_cnt = int(np.sum(~np.isnan(col_vals)))
        baseline_dep_non_nan_counts[bfeat] = non_nan_cnt
        if require_uncalibrated_provenance and non_nan_cnt > 0:
            errors.append(
                f"Uncalibrated V2.1 violation: baseline-dependent feature '{bfeat}' has {non_nan_cnt} non-NaN value(s)."
            )

    if require_uncalibrated_provenance:
        bad_cal_flag = int(np.sum(df["baseline_calibrated"].astype(bool)))
        bad_cal_status = int(np.sum(df["calibration_status"].astype(str) != CALIBRATION_STATUS_UNAVAILABLE))
        bad_thresh_src = int(np.sum(df["threshold_source"].astype(str) != THRESHOLD_SOURCE_UNAVAILABLE))
        if bad_cal_flag or bad_cal_status or bad_thresh_src:
            errors.append(
                f"Uncalibrated provenance violation: bad_cal_flag={bad_cal_flag}, "
                f"bad_cal_status={bad_cal_status}, bad_thresh_src={bad_thresh_src}."
            )

    # Infinity audit across ALL 26 features
    infinity_counts: dict[str, int] = {}
    for feat in FEATURE_NAMES_V2_1:
        arr = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=np.float64)
        inf_cnt = int(np.sum(np.isinf(arr)))
        if inf_cnt > 0:
            infinity_counts[feat] = inf_cnt
            errors.append(f"Feature '{feat}' contains {inf_cnt} infinite value(s).")

    # Coverage & missing face range audit
    cov_arr = pd.to_numeric(df["measurement_coverage_ratio"], errors="coerce").to_numpy(dtype=np.float64)
    miss_face_arr = pd.to_numeric(df["missing_face_percentage"], errors="coerce").to_numpy(dtype=np.float64)
    out_of_range_cov = int(np.sum((~np.isnan(cov_arr)) & ((cov_arr < 0.0) | (cov_arr > 1.0))))
    out_of_range_mf = int(np.sum((~np.isnan(miss_face_arr)) & ((miss_face_arr < 0.0) | (miss_face_arr > 100.0))))
    if out_of_range_cov > 0:
        errors.append(f"Found {out_of_range_cov} row(s) with measurement_coverage_ratio outside [0, 1].")
    if out_of_range_mf > 0:
        errors.append(f"Found {out_of_range_mf} row(s) with missing_face_percentage outside [0, 100].")

    # Row-by-row observation-aware expected vs unexpected NaN classification on calibration-independent features
    min_obs_ratio = min(1.0, float(min_valid_observation_ms) / float(max(1, int(window_duration_ms))))
    expected_nan_counts: dict[str, int] = {feat: 0 for feat in CORE_TEMPORAL_FEATURE_NAMES_V2_1}
    unexpected_nan_counts: dict[str, int] = {feat: 0 for feat in CORE_TEMPORAL_FEATURE_NAMES_V2_1}
    unexpected_non_nan_counts: dict[str, int] = {feat: 0 for feat in CORE_TEMPORAL_FEATURE_NAMES_V2_1}
    fabricated_zero_counts: dict[str, int] = {feat: 0 for feat in CORE_TEMPORAL_FEATURE_NAMES_V2_1}

    phys_feats = (
        "avg_ear",
        "left_ear",
        "right_ear",
        "ear_std",
        "ear_iqr",
        "ear_p10",
        "ear_p90",
        "ear_p10_to_p90_ratio",
        "avg_mar",
        "mar_std",
        "pitch_std",
    )
    dist_feats = (
        "ear_std",
        "ear_iqr",
        "ear_p10",
        "ear_p90",
        "ear_p10_to_p90_ratio",
        "mar_std",
        "pitch_std",
    )
    ear_quartet = ("ear_std", "ear_iqr", "ear_p10", "ear_p90")

    numeric_cols = {
        feat: pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=np.float64)
        for feat in CORE_TEMPORAL_FEATURE_NAMES_V2_1
    }

    for i in range(n_rows):
        key = window_keys[i]
        mod_counts = modality_sample_counts.get(key) if modality_sample_counts is not None else None
        cov = float(numeric_cols["measurement_coverage_ratio"][i])
        mf = float(numeric_cols["missing_face_percentage"][i])

        if math.isnan(cov):
            unexpected_nan_counts["measurement_coverage_ratio"] += 1
        if math.isnan(mf):
            unexpected_nan_counts["missing_face_percentage"] += 1
        if math.isnan(cov):
            continue

        # Regime 1: Empty / zero valid observation window
        if cov <= 0.0:
            for pf in phys_feats:
                v = float(numeric_cols[pf][i])
                if math.isnan(v):
                    expected_nan_counts[pf] += 1
                else:
                    unexpected_non_nan_counts[pf] += 1
            continue

        # Positive EAR features must never be fabricated as <= 0.0
        for pos_feat in ("avg_ear", "left_ear", "right_ear", "ear_p10", "ear_p90"):
            pv = float(numeric_cols[pos_feat][i])
            if not math.isnan(pv) and pv <= 0.0:
                fabricated_zero_counts[pos_feat] += 1

        # Regime 2: Insufficient observation (< min_valid_observation_ms)
        if cov + 1e-9 < min_obs_ratio:
            for df_name in dist_feats:
                v = float(numeric_cols[df_name][i])
                if math.isnan(v):
                    expected_nan_counts[df_name] += 1
                else:
                    unexpected_non_nan_counts[df_name] += 1
            for mean_feat, mod_key in (
                ("avg_ear", "ear"),
                ("left_ear", "left_ear"),
                ("right_ear", "right_ear"),
                ("avg_mar", "mar"),
            ):
                mv = float(numeric_cols[mean_feat][i])
                if math.isnan(mv):
                    if mod_counts is not None and mod_counts.get(mod_key, 0) > 0:
                        unexpected_nan_counts[mean_feat] += 1
                    else:
                        expected_nan_counts[mean_feat] += 1
            continue

        # Regime 3: Sufficient observation (>= min_valid_observation_ms)
        # 3a) EAR quartet consistency: all 4 finite (>=2 EAR samples) or all 4 NaN (<2 samples)
        quartet_nan = [pf for pf in ear_quartet if math.isnan(float(numeric_cols[pf][i]))]
        avg_ear_val = float(numeric_cols["avg_ear"][i])
        if 0 < len(quartet_nan) < len(ear_quartet):
            for pf in quartet_nan:
                unexpected_nan_counts[pf] += 1
        elif len(quartet_nan) == len(ear_quartet):
            if not math.isnan(avg_ear_val) or (mod_counts is not None and mod_counts.get("ear", 0) >= 2):
                for pf in quartet_nan:
                    unexpected_nan_counts[pf] += 1
            else:
                for pf in quartet_nan:
                    expected_nan_counts[pf] += 1
        elif math.isnan(avg_ear_val):
            unexpected_nan_counts["avg_ear"] += 1

        if len(quartet_nan) == len(ear_quartet) and math.isnan(avg_ear_val):
            if mod_counts is not None and mod_counts.get("ear", 0) >= 1:
                unexpected_nan_counts["avg_ear"] += 1
            else:
                expected_nan_counts["avg_ear"] += 1

        # 3b) Left / right EAR availability
        le_val = float(numeric_cols["left_ear"][i])
        re_val = float(numeric_cols["right_ear"][i])
        if math.isnan(le_val):
            if (mod_counts is not None and mod_counts.get("left_ear", 0) >= 1) or (
                not math.isnan(avg_ear_val) and math.isnan(re_val)
            ):
                unexpected_nan_counts["left_ear"] += 1
            else:
                expected_nan_counts["left_ear"] += 1
        if math.isnan(re_val):
            if (mod_counts is not None and mod_counts.get("right_ear", 0) >= 1) or (
                not math.isnan(avg_ear_val) and math.isnan(le_val)
            ):
                unexpected_nan_counts["right_ear"] += 1
            else:
                expected_nan_counts["right_ear"] += 1

        # 3c) EAR p10/p90 denominator guard
        p90_val = float(numeric_cols["ear_p90"][i])
        ratio_val = float(numeric_cols["ear_p10_to_p90_ratio"][i])
        if math.isnan(p90_val) or p90_val < MIN_EAR_RATIO_DENOMINATOR:
            if math.isnan(ratio_val):
                expected_nan_counts["ear_p10_to_p90_ratio"] += 1
            else:
                unexpected_non_nan_counts["ear_p10_to_p90_ratio"] += 1
        else:
            if math.isnan(ratio_val):
                unexpected_nan_counts["ear_p10_to_p90_ratio"] += 1

        # 3d) MAR mean & std consistency
        avg_mar_val = float(numeric_cols["avg_mar"][i])
        mar_std_val = float(numeric_cols["mar_std"][i])
        if math.isnan(mar_std_val):
            if not math.isnan(avg_mar_val) and mod_counts is not None and mod_counts.get("mar", 0) >= 2:
                unexpected_nan_counts["mar_std"] += 1
            else:
                expected_nan_counts["mar_std"] += 1
        elif math.isnan(avg_mar_val):
            unexpected_nan_counts["avg_mar"] += 1

        if math.isnan(avg_mar_val) and not math.isnan(mar_std_val):
            pass  # already counted as unexpected above
        elif math.isnan(avg_mar_val):
            if mod_counts is not None and mod_counts.get("mar", 0) >= 1:
                unexpected_nan_counts["avg_mar"] += 1
            else:
                expected_nan_counts["avg_mar"] += 1

        # 3e) Pitch std (head pose)
        pitch_std_val = float(numeric_cols["pitch_std"][i])
        if math.isnan(pitch_std_val):
            if mod_counts is not None and mod_counts.get("pose", 0) >= 2:
                unexpected_nan_counts["pitch_std"] += 1
            else:
                expected_nan_counts["pitch_std"] += 1

    unexpected_nan_total = int(sum(unexpected_nan_counts.values()))
    unexpected_non_nan_total = int(sum(unexpected_non_nan_counts.values()))
    fabricated_zero_total = int(sum(fabricated_zero_counts.values()))
    expected_nan_total = int(sum(expected_nan_counts.values()))

    if unexpected_nan_total > 0:
        errors.append(
            f"Unexpected NaN values detected in calibration-independent features: "
            f"{ {k: v for k, v in unexpected_nan_counts.items() if v > 0} }."
        )
    if unexpected_non_nan_total > 0:
        errors.append(
            f"Unexpected non-NaN values detected on restricted/empty windows: "
            f"{ {k: v for k, v in unexpected_non_nan_counts.items() if v > 0} }."
        )
    if fabricated_zero_total > 0:
        errors.append(
            f"Possible zero substitution on strictly positive EAR features: "
            f"{ {k: v for k, v in fabricated_zero_counts.items() if v > 0} }."
        )

    participant_dist = {
        str(k): int(v) for k, v in df["participant_id"].astype(str).value_counts().sort_index().items()
    }
    class_dist = {
        str(k): int(v) for k, v in df["target_label"].astype(str).value_counts().items()
    }
    video_window_counts = {
        str(k): int(v) for k, v in df["session_id"].astype(str).value_counts().sort_index().items()
    }

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "total_windows": n_rows,
        "total_videos": n_videos,
        "total_sessions": n_sessions,
        "total_participants": n_participants,
        "duplicate_window_count": duplicate_window_count,
        "infinity_counts": infinity_counts,
        "baseline_dependent_non_nan_counts": baseline_dep_non_nan_counts,
        "expected_missing_counts": {k: v for k, v in expected_nan_counts.items() if v > 0},
        "expected_missing_total": expected_nan_total,
        "unexpected_missing_counts": {k: v for k, v in unexpected_nan_counts.items() if v > 0},
        "unexpected_missing_total": unexpected_nan_total,
        "unexpected_non_nan_counts": {k: v for k, v in unexpected_non_nan_counts.items() if v > 0},
        "unexpected_non_nan_total": unexpected_non_nan_total,
        "fabricated_zero_counts": {k: v for k, v in fabricated_zero_counts.items() if v > 0},
        "coverage_summary": {
            "min": float(np.nanmin(cov_arr)),
            "median": float(np.nanmedian(cov_arr)),
            "max": float(np.nanmax(cov_arr)),
        },
        "missing_face_summary": {
            "min": float(np.nanmin(miss_face_arr)),
            "median": float(np.nanmedian(miss_face_arr)),
            "max": float(np.nanmax(miss_face_arr)),
        },
        "participant_distribution": participant_dist,
        "class_distribution": class_dist,
        "video_window_counts": video_window_counts,
    }
