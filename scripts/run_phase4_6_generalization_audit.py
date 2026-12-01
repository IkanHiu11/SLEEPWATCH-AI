"""Phase 4.1.6 — Cross-Subject Generalization & Feature Strategy Audit (Read-Only Analysis)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import sklearn
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    DATA_PROCESSED_DIR,
    ML_MODELS_DIR,
    ML_OUTPUTS_DIR,
    OUTPUTS_DIR,
    CalibrationQualityConfig,
)
from sleepwatch.ml.feature_builder import (
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
)
from sleepwatch.ml.phase4_5_experiment import PROTECTED_ASSET_PATHS, compute_file_sha256


DEFAULT_AUDIT_OUTPUT_DIR: Path = ML_OUTPUTS_DIR / "phase4_6_generalization_audit"
PHASE45_OUTPUTS_DIR: Path = ML_OUTPUTS_DIR / "phase4_5_v2_1"
PHASE45_MODELS_DIR: Path = ML_MODELS_DIR / "experiments" / "phase4_5_v2_1"

ADDITIONAL_PROTECTED_PHASE45_PATHS: tuple[Path, ...] = (
    PHASE45_OUTPUTS_DIR / "evaluation.json",
    PHASE45_OUTPUTS_DIR / "oof_window_predictions.csv",
    PHASE45_OUTPUTS_DIR / "oof_video_predictions.csv",
    PHASE45_OUTPUTS_DIR / "fold_assignments.json",
    PHASE45_OUTPUTS_DIR / "participant_analysis.csv",
    PHASE45_OUTPUTS_DIR / "model_comparison.md",
    PHASE45_MODELS_DIR / "logistic_regression" / "model.joblib",
    PHASE45_MODELS_DIR / "logistic_regression" / "metadata.json",
    PHASE45_MODELS_DIR / "random_forest" / "model.joblib",
    PHASE45_MODELS_DIR / "random_forest" / "metadata.json",
)

FEATURE_CATEGORIES: dict[str, str] = {
    "avg_ear": "ear_absolute_level",
    "left_ear": "ear_absolute_level",
    "right_ear": "ear_absolute_level",
    "ear_std": "ear_distributional_variability",
    "ear_iqr": "ear_distributional_variability",
    "ear_p10": "ear_absolute_quantile",
    "ear_p90": "ear_absolute_quantile",
    "ear_p10_to_p90_ratio": "ear_distributional_shape",
    "avg_mar": "mouth_aspect_ratio",
    "mar_std": "mouth_aspect_ratio",
    "pitch_std": "head_pose_variability",
    "measurement_coverage_ratio": "observation_quality",
    "missing_face_percentage": "observation_quality",
}

CLASS_ORDER: tuple[str, ...] = ("ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY")


def _safe_iqr(series: pd.Series) -> float:
    arr = series.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def _one_way_anova_stats(values: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Compute one-way ANOVA F, p-value, eta-squared, and ICC(1) safely."""
    mask = np.isfinite(values)
    vals = values[mask]
    grps = groups[mask]
    unique_grps = np.unique(grps)
    n_total = int(vals.size)
    k = int(len(unique_grps))
    if k < 2 or n_total <= k:
        return {"F": float("nan"), "p": float("nan"), "eta_squared": 0.0, "icc1": 0.0}

    grand_mean = float(np.mean(vals))
    ss_total = float(np.sum((vals - grand_mean) ** 2))
    if ss_total <= 1e-15:
        return {"F": 0.0, "p": 1.0, "eta_squared": 0.0, "icc1": 0.0}

    ss_between = 0.0
    ns: list[int] = []
    group_arrays: list[np.ndarray] = []
    for g in unique_grps:
        sub = vals[grps == g]
        ns.append(int(sub.size))
        group_arrays.append(sub)
        ss_between += float(sub.size) * ((float(np.mean(sub)) - grand_mean) ** 2)

    ss_within = max(0.0, ss_total - ss_between)
    eta2 = float(ss_between / ss_total)
    msb = ss_between / (k - 1)
    msw = ss_within / (n_total - k) if (n_total - k) > 0 else 0.0
    f_val = float(msb / msw) if msw > 1e-15 else float("inf")
    f_scipy, p_scipy = stats.f_oneway(*group_arrays)

    # Shrout-Fleiss unbalanced ICC(1)
    sum_n2 = float(sum(n * n for n in ns))
    k0 = (n_total - (sum_n2 / n_total)) / (k - 1)
    denom = msb + (k0 - 1.0) * msw
    icc1 = float((msb - msw) / denom) if abs(denom) > 1e-15 else 0.0

    return {
        "F": float(f_scipy) if np.isfinite(f_scipy) else f_val,
        "p": float(p_scipy) if np.isfinite(p_scipy) else 0.0,
        "eta_squared": eta2,
        "icc1": icc1,
    }


def _compute_vif_map(df: pd.DataFrame, feature_names: tuple[str, ...]) -> dict[str, float]:
    """Compute VIF per feature safely via auxiliary OLS R^2 (avoids singular matrix crash)."""
    X = df.loc[:, list(feature_names)].to_numpy(dtype=float)
    vifs: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        y = X[:, j]
        others = np.delete(X, j, axis=1)
        reg = LinearRegression().fit(others, y)
        r2 = float(reg.score(others, y))
        if r2 >= 0.999999:
            vifs[name] = 1e6  # Effectively exact linear collinearity
        else:
            vifs[name] = float(1.0 / (1.0 - max(0.0, r2)))
    return vifs


def _build_participant_feature_table(
    df: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> pd.DataFrame:
    """Compute per-participant (ALL + each class) feature distribution metrics."""
    rows: list[dict[str, Any]] = []
    participants = sorted(df["participant_id"].astype(str).unique().tolist())
    scopes = ("ALL", *CLASS_ORDER)

    for pid in participants:
        p_sub = df[df["participant_id"].astype(str) == pid]
        for scope in scopes:
            sub = p_sub if scope == "ALL" else p_sub[p_sub["target_label"].astype(str) == scope]
            sess = "ALL_3_VIDEOS" if scope == "ALL" else "|".join(sorted(sub["session_id"].astype(str).unique()))
            row: dict[str, Any] = {
                "participant_id": pid,
                "scope": scope,
                "n_windows": int(len(sub)),
                "session_id": sess,
                "ear_asymmetry_abs_mean": round(float((sub["left_ear"] - sub["right_ear"]).abs().mean()), 5),
                "ear_asymmetry_signed_mean": round(float((sub["left_ear"] - sub["right_ear"]).mean()), 5),
            }
            for feat in feature_names:
                vals = sub[feat].astype(float)
                row[f"{feat}_mean"] = round(float(vals.mean()), 5)
                row[f"{feat}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 5)
                row[f"{feat}_median"] = round(float(vals.median()), 5)
                row[f"{feat}_iqr"] = round(_safe_iqr(vals), 5)
            rows.append(row)
    return pd.DataFrame(rows)


def _build_class_feature_table(
    df: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> pd.DataFrame:
    """Compute pooled class distributions, omnibus tests, and paired within-participant shifts."""
    participants = sorted(df["participant_id"].astype(str).unique().tolist())
    classes_arr = df["target_label"].astype(str).to_numpy()
    pid_arr = df["participant_id"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []

    for feat in feature_names:
        vals_all = df[feat].to_numpy(dtype=float)
        row: dict[str, Any] = {"feature": feat, "category": FEATURE_CATEGORIES[feat]}
        groups = []
        for cls_name in CLASS_ORDER:
            sub = df.loc[df["target_label"].astype(str) == cls_name, feat].astype(float)
            groups.append(sub.to_numpy(dtype=float))
            row[f"{cls_name}_mean"] = round(float(sub.mean()), 5)
            row[f"{cls_name}_std"] = round(float(sub.std(ddof=1)), 5)
            row[f"{cls_name}_median"] = round(float(sub.median()), 5)
            row[f"{cls_name}_iqr"] = round(_safe_iqr(sub), 5)
            row[f"{cls_name}_min"] = round(float(sub.min()), 5)
            row[f"{cls_name}_max"] = round(float(sub.max()), 5)

        kw_stat, kw_p = stats.kruskal(*groups)
        anova_cls = _one_way_anova_stats(vals_all, classes_arr)

        # Within-participant paired means & centered class variance
        pid_means = df.groupby("participant_id")[feat].transform("mean").to_numpy(dtype=float)
        centered_vals = vals_all - pid_means
        centered_anova = _one_way_anova_stats(centered_vals, classes_arr)

        hd_minus_al: list[float] = []
        sd_minus_al: list[float] = []
        for pid in participants:
            p_sub = df[pid_arr == pid]
            al_mu = float(p_sub.loc[p_sub["target_label"] == "ALERT", feat].mean())
            sd_mu = float(p_sub.loc[p_sub["target_label"] == "SLIGHTLY_DROWSY", feat].mean())
            hd_mu = float(p_sub.loc[p_sub["target_label"] == "HIGHLY_DROWSY", feat].mean())
            hd_minus_al.append(hd_mu - al_mu)
            sd_minus_al.append(sd_mu - al_mu)

        hd_arr = np.asarray(hd_minus_al, dtype=float)
        sd_arr = np.asarray(sd_minus_al, dtype=float)
        row.update(
            {
                "kruskal_H": round(float(kw_stat), 4),
                "kruskal_p": float(f"{kw_p:.3e}"),
                "class_anova_F": round(anova_cls["F"], 4),
                "class_anova_p": float(f"{anova_cls['p']:.3e}"),
                "class_eta_squared": round(anova_cls["eta_squared"], 5),
                "participant_centered_class_eta_squared": round(centered_anova["eta_squared"], 5),
                "within_pid_hd_minus_alert_mean": round(float(np.mean(hd_arr)), 5),
                "within_pid_hd_minus_alert_std": round(float(np.std(hd_arr, ddof=1)), 5),
                "within_pid_hd_minus_alert_median": round(float(np.median(hd_arr)), 5),
                "within_pid_sd_minus_alert_mean": round(float(np.mean(sd_arr)), 5),
                "within_pid_sd_minus_alert_median": round(float(np.median(sd_arr)), 5),
                "n_participants_hd_gt_alert": int(np.sum(hd_arr > 0)),
                "n_participants_hd_lt_alert": int(np.sum(hd_arr < 0)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _build_bias_and_correlation_tables(
    df: pd.DataFrame,
    class_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    eval_json: dict[str, Any],
    feature_names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build Pearson/Spearman matrices and participant-vs-class variance bias diagnostics."""
    X_df = df.loc[:, list(feature_names)].astype(float)
    corr_pearson = X_df.corr(method="pearson")
    corr_spearman = X_df.corr(method="spearman")
    vifs = _compute_vif_map(df, feature_names)

    pids = df["participant_id"].astype(str).to_numpy()
    sessions = df["session_id"].astype(str).to_numpy()
    cov_vals = df["measurement_coverage_ratio"].to_numpy(dtype=float)
    miss_vals = df["missing_face_percentage"].to_numpy(dtype=float)
    pitch_vals = df["pitch_std"].to_numpy(dtype=float)
    imperfect_mask = cov_vals < 0.99

    # Phase 4.1.5 held-out permutation importance & coef lookups
    rf_perm_map = {
        r["feature"]: r
        for r in eval_json["models"]["random_forest"]["permutation_importance_summary"]["ranked_features"]
    }
    lr_perm_map = {
        r["feature"]: r
        for r in eval_json["models"]["logistic_regression"]["permutation_importance_summary"]["ranked_features"]
    }
    lr_coef_map = {
        r["feature"]: r
        for r in eval_json["models"]["logistic_regression"]["fold_feature_diagnostics"]["features"]
    }

    lr_err = (oof_df["logistic_regression_oof_pred"].astype(str) != oof_df["target_label"].astype(str)).astype(float).to_numpy()
    rf_err = (oof_df["random_forest_oof_pred"].astype(str) != oof_df["target_label"].astype(str)).astype(float).to_numpy()

    class_lookup = class_df.set_index("feature")
    rows: list[dict[str, Any]] = []

    for feat in feature_names:
        vals = df[feat].to_numpy(dtype=float)
        pid_anova = _one_way_anova_stats(vals, pids)
        sess_anova = _one_way_anova_stats(vals, sessions)
        cls_eta2 = float(class_lookup.loc[feat, "class_eta_squared"])
        centered_cls_eta2 = float(class_lookup.loc[feat, "participant_centered_class_eta_squared"])
        eta_ratio = float(pid_anova["eta_squared"] / max(cls_eta2, 1e-6))

        pid_group_means = df.groupby("participant_id")[feat].mean()
        within_stds = df.groupby("participant_id")[feat].std(ddof=1)
        between_std = float(pid_group_means.std(ddof=1))
        within_std_mean = float(within_stds.mean())
        btw_to_within_std = float(between_std / max(within_std_mean, 1e-9))

        other_corrs = corr_pearson.loc[feat].drop(index=feat).abs()
        most_corr_feat = str(other_corrs.idxmax())
        max_abs_corr = float(other_corrs.max())

        std_full = float(np.std(vals, ddof=1))
        std_imp = float(np.std(vals[imperfect_mask], ddof=1)) if np.sum(imperfect_mask) > 1 else float("nan")
        imp_ratio = float(std_imp / max(std_full, 1e-9)) if np.isfinite(std_imp) else float("nan")

        # Heuristic analytical flag describing structural dominance (NOT causal claim)
        if pid_anova["eta_squared"] >= 0.50 and eta_ratio >= 10.0:
            bias_flag = "HIGH_IDENTITY_DOMINANCE"
        elif pid_anova["eta_squared"] >= 0.20 and eta_ratio >= 3.0:
            bias_flag = "MODERATE_IDENTITY_BIAS"
        elif feat in {"measurement_coverage_ratio", "missing_face_percentage"}:
            bias_flag = "SPARSE_OBSERVATION_QUALITY"
        else:
            bias_flag = "LOW_POOLED_CLASS_AND_DISTRIB_OVERLAP"

        r_cov = float(np.corrcoef(vals, cov_vals)[0, 1]) if std_full > 1e-12 else 0.0
        r_miss = float(np.corrcoef(vals, miss_vals)[0, 1]) if std_full > 1e-12 else 0.0
        r_pitch = float(np.corrcoef(vals, pitch_vals)[0, 1]) if std_full > 1e-12 else 0.0
        r_lr_err = float(np.corrcoef(vals, lr_err)[0, 1]) if std_full > 1e-12 else 0.0
        r_rf_err = float(np.corrcoef(vals, rf_err)[0, 1]) if std_full > 1e-12 else 0.0

        rows.append(
            {
                "feature": feat,
                "category": FEATURE_CATEGORIES[feat],
                "global_mean": round(float(np.mean(vals)), 5),
                "global_std": round(std_full, 5),
                "global_iqr": round(_safe_iqr(pd.Series(vals)), 5),
                "global_min": round(float(np.min(vals)), 5),
                "global_max": round(float(np.max(vals)), 5),
                "participant_anova_F": round(pid_anova["F"], 3),
                "participant_anova_p": float(f"{pid_anova['p']:.3e}"),
                "participant_eta_squared": round(pid_anova["eta_squared"], 5),
                "participant_icc1": round(pid_anova["icc1"], 5),
                "session_eta_squared": round(sess_anova["eta_squared"], 5),
                "class_eta_squared": round(cls_eta2, 5),
                "participant_to_class_eta_ratio": round(eta_ratio, 2),
                "participant_centered_class_eta_squared": round(centered_cls_eta2, 5),
                "between_participant_mean_std": round(between_std, 5),
                "between_participant_mean_range": round(float(pid_group_means.max() - pid_group_means.min()), 5),
                "mean_within_participant_std": round(within_std_mean, 5),
                "between_to_within_std_ratio": round(btw_to_within_std, 4),
                "max_abs_pearson_r": round(max_abs_corr, 4),
                "most_correlated_feature": most_corr_feat,
                "vif_capped_1e6": round(vifs[feat], 2),
                "corr_with_coverage": round(r_cov, 4),
                "corr_with_missing_face_pct": round(r_miss, 4),
                "corr_with_pitch_std": round(r_pitch, 4),
                "imperfect_cov_std_ratio": round(imp_ratio, 3) if np.isfinite(imp_ratio) else float("nan"),
                "corr_with_lr_oof_error": round(r_lr_err, 4),
                "corr_with_rf_oof_error": round(r_rf_err, 4),
                "rf_perm_rank": int(rf_perm_map[feat]["rank_by_macro_f1_drop"]),
                "rf_perm_f1_drop_mean": round(float(rf_perm_map[feat]["macro_f1_drop_mean"]), 5),
                "lr_perm_rank": int(lr_perm_map[feat]["rank_by_macro_f1_drop"]),
                "lr_perm_f1_drop_mean": round(float(lr_perm_map[feat]["macro_f1_drop_mean"]), 5),
                "lr_mean_abs_std_coef": round(float(lr_coef_map[feat]["mean_abs_coef_mean"]), 4),
                "bias_assessment_flag": bias_flag,
            }
        )

    bias_df = pd.DataFrame(rows)
    return bias_df, corr_pearson.round(4), corr_spearman.round(4)


def _compute_deep_diagnostics(
    df: pd.DataFrame,
    meta: dict[str, Any],
    part_df: pd.DataFrame,
    bias_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> dict[str, Any]:
    """Compute Sections 4-7 quantitative empirical checks (strictly causal temporal handling)."""
    # --- Section 4: EAR Representation & Failure Modes ---
    ear_level_feats = ["avg_ear", "left_ear", "right_ear", "ear_p10", "ear_p90"]
    ear_dist_feats = ["ear_std", "ear_iqr", "ear_p10_to_p90_ratio"]
    b_idx = bias_df.set_index("feature")

    # U-shape / low-variance EAR failure mode check
    low_ear_mask = df["avg_ear"] < 0.17
    mid_ear_mask = (df["avg_ear"] >= 0.17) & (df["avg_ear"] <= 0.40)
    high_ear_mask = df["avg_ear"] > 0.40

    def _regime_summary(mask: pd.Series) -> dict[str, Any]:
        sub = df[mask]
        cls_counts = {lbl: int((sub["target_label"] == lbl).sum()) for lbl in CLASS_ORDER}
        return {
            "n_windows": int(len(sub)),
            "class_counts": cls_counts,
            "ear_std_mean": round(float(sub["ear_std"].mean()), 5) if len(sub) else None,
            "ear_std_median": round(float(sub["ear_std"].median()), 5) if len(sub) else None,
            "ear_std_p10": round(float(sub["ear_std"].quantile(0.10)), 5) if len(sub) else None,
            "ear_iqr_median": round(float(sub["ear_iqr"].median()), 5) if len(sub) else None,
        }

    # Bilateral asymmetry across participants (camera yaw / lateral geometry check)
    df_tmp = df.copy()
    df_tmp["abs_ear_asym"] = (df_tmp["left_ear"] - df_tmp["right_ear"]).abs()
    df_tmp["signed_ear_asym"] = df_tmp["left_ear"] - df_tmp["right_ear"]
    asym_pid_anova = _one_way_anova_stats(df_tmp["abs_ear_asym"].to_numpy(dtype=float), df_tmp["participant_id"].to_numpy())
    asym_cls_anova = _one_way_anova_stats(df_tmp["abs_ear_asym"].to_numpy(dtype=float), df_tmp["target_label"].to_numpy())
    per_pid_asym = {
        str(pid): {
            "signed_mean": round(float(g["signed_ear_asym"].mean()), 5),
            "abs_mean": round(float(g["abs_ear_asym"].mean()), 5),
        }
        for pid, g in df_tmp.groupby("participant_id")
    }

    # Observation quality & high pitch stress checks
    cov = df["measurement_coverage_ratio"]
    imperfect_n = int((cov < 0.999).sum())
    below_99 = int((cov < 0.99).sum())
    below_95 = int((cov < 0.95).sum())
    high_pitch = df["pitch_std"] > 4.0

    # --- Section 5: Strictly Causal Within-Video Temporal Analysis ---
    sorted_df = df.sort_values(["participant_id", "session_id", "window_start_ms"]).reset_index(drop=True)
    # Build strictly adjacent previous-window delta & causal rolling baseline delta NEVER crossing session/participant
    causal_rows: list[dict[str, Any]] = []
    tercile_records: list[dict[str, Any]] = []
    within_video_stationarity: list[dict[str, Any]] = []

    for (pid, sess), grp in sorted_df.groupby(["participant_id", "session_id"], sort=True):
        grp = grp.sort_values("window_start_ms").reset_index(drop=True)
        # Verify strict non-overlapping contiguous sequence inside video
        diffs = grp["window_start_ms"].diff().dropna()
        strict_step_ok = bool(((diffs >= 29_900) & (diffs <= 30_200)).all())
        cls_name = str(grp["target_label"].iloc[0])
        n_w = len(grp)

        # Within-video variability of raw features across its ~20 windows
        within_video_stationarity.append(
            {
                "participant_id": pid,
                "session_id": sess,
                "target_label": cls_name,
                "n_windows": int(n_w),
                "strict_30s_contiguous": strict_step_ok,
                "avg_ear_within_video_std": round(float(grp["avg_ear"].std(ddof=1)), 5),
                "avg_ear_within_video_range": round(float(grp["avg_ear"].max() - grp["avg_ear"].min()), 5),
                "ear_std_within_video_std": round(float(grp["ear_std"].std(ddof=1)), 5),
                "pitch_std_within_video_std": round(float(grp["pitch_std"].std(ddof=1)), 5),
                "rule_state_transitions": int((grp["rule_classifier_state"].astype(str) != grp["rule_classifier_state"].astype(str).shift(1)).sum() - 1),
            }
        )

        # Early (first third) vs Mid vs Late (last third) progression inside each video
        third = max(1, n_w // 3)
        early_g = grp.iloc[:third]
        mid_g = grp.iloc[third : 2 * third]
        late_g = grp.iloc[2 * third :]
        for stage, st_df in (("early", early_g), ("mid", mid_g), ("late", late_g)):
            tercile_records.append(
                {
                    "participant_id": pid,
                    "session_id": sess,
                    "target_label": cls_name,
                    "stage": stage,
                    "avg_ear_mean": float(st_df["avg_ear"].mean()),
                    "ear_std_mean": float(st_df["ear_std"].mean()),
                    "ear_p10_mean": float(st_df["ear_p10"].mean()),
                    "pitch_std_mean": float(st_df["pitch_std"].mean()),
                    "avg_mar_mean": float(st_df["avg_mar"].mean()),
                }
            )

        # Causal within-video differences (`t >= 1` using ONLY `0..t-1`, never `t+1`)
        for t in range(n_w):
            row_t = grp.iloc[t]
            rec: dict[str, Any] = {
                "participant_id": pid,
                "session_id": sess,
                "target_label": cls_name,
                "window_idx": t,
                "window_start_ms": int(row_t["window_start_ms"]),
            }
            for feat in ("avg_ear", "ear_std", "ear_p90", "ear_p10", "pitch_std", "avg_mar"):
                val_t = float(row_t[feat])
                rec[f"{feat}_raw"] = val_t
                if t == 0:
                    rec[f"{feat}_lag1_diff"] = float("nan")
                    rec[f"{feat}_causal_cummean_diff"] = float("nan")
                    rec[f"{feat}_from_w0_diff"] = 0.0
                else:
                    prev_vals = grp.iloc[:t][feat].to_numpy(dtype=float)
                    rec[f"{feat}_lag1_diff"] = val_t - float(prev_vals[-1])
                    rec[f"{feat}_causal_cummean_diff"] = val_t - float(np.mean(prev_vals))
                    rec[f"{feat}_from_w0_diff"] = val_t - float(prev_vals[0])
            causal_rows.append(rec)

    causal_df = pd.DataFrame(causal_rows)
    tercile_df = pd.DataFrame(tercile_records)
    stationarity_df = pd.DataFrame(within_video_stationarity)

    # Check whether opening 30s window w0 ITSELF already differs across classes (critical non-neutrality check!)
    w0_df = causal_df[causal_df["window_idx"] == 0]
    w0_class_stats: dict[str, Any] = {}
    for feat in ("avg_ear", "ear_std", "ear_p90", "pitch_std", "avg_mar"):
        col = f"{feat}_raw"
        cls_means = {lbl: round(float(w0_df.loc[w0_df["target_label"] == lbl, col].mean()), 5) for lbl in CLASS_ORDER}
        w0_anova = _one_way_anova_stats(w0_df[col].to_numpy(dtype=float), w0_df["target_label"].to_numpy())
        w0_class_stats[feat] = {
            "class_means_at_w0": cls_means,
            "w0_class_anova_F": round(w0_anova["F"], 4),
            "w0_class_anova_p": round(w0_anova["p"], 4),
            "w0_class_eta2": round(w0_anova["eta_squared"], 5),
        }

    # Check eta2 & lag-1 autocorr of strictly causal features (`window_idx >= 1`)
    causal_post0 = causal_df[causal_df["window_idx"] >= 1].copy()
    causal_feature_checks: dict[str, Any] = {}
    for feat in ("avg_ear", "ear_std", "ear_p90", "ear_p10", "pitch_std", "avg_mar"):
        lag_col = f"{feat}_lag1_diff"
        cum_col = f"{feat}_causal_cummean_diff"
        w0d_col = f"{feat}_from_w0_diff"

        lag_pid_eta = _one_way_anova_stats(causal_post0[lag_col].to_numpy(dtype=float), causal_post0["participant_id"].to_numpy())["eta_squared"]
        lag_cls_eta = _one_way_anova_stats(causal_post0[lag_col].to_numpy(dtype=float), causal_post0["target_label"].to_numpy())["eta_squared"]
        cum_pid_eta = _one_way_anova_stats(causal_post0[cum_col].to_numpy(dtype=float), causal_post0["participant_id"].to_numpy())["eta_squared"]
        cum_cls_eta = _one_way_anova_stats(causal_post0[cum_col].to_numpy(dtype=float), causal_post0["target_label"].to_numpy())["eta_squared"]
        w0d_pid_eta = _one_way_anova_stats(causal_post0[w0d_col].to_numpy(dtype=float), causal_post0["participant_id"].to_numpy())["eta_squared"]
        w0d_cls_eta = _one_way_anova_stats(causal_post0[w0d_col].to_numpy(dtype=float), causal_post0["target_label"].to_numpy())["eta_squared"]

        # Pooled within-video lag-1 autocorrelation
        curr_vals = []
        prev_vals = []
        for _sess, g in sorted_df.groupby("session_id"):
            arr = g.sort_values("window_start_ms")[feat].to_numpy(dtype=float)
            if len(arr) > 1:
                curr_vals.extend(arr[1:].tolist())
                prev_vals.extend(arr[:-1].tolist())
        lag1_r = float(np.corrcoef(curr_vals, prev_vals)[0, 1])

        causal_feature_checks[feat] = {
            "within_video_lag1_autocorr_r": round(lag1_r, 4),
            "lag1_diff_pid_eta2": round(lag_pid_eta, 5),
            "lag1_diff_class_eta2": round(lag_cls_eta, 5),
            "causal_cummean_diff_pid_eta2": round(cum_pid_eta, 5),
            "causal_cummean_diff_class_eta2": round(cum_cls_eta, 5),
            "causal_cummean_diff_class_means": {
                lbl: round(float(causal_post0.loc[causal_post0["target_label"] == lbl, cum_col].mean()), 5)
                for lbl in CLASS_ORDER
            },
            "from_w0_diff_pid_eta2": round(w0d_pid_eta, 5),
            "from_w0_diff_class_eta2": round(w0d_cls_eta, 5),
            "from_w0_diff_class_means": {
                lbl: round(float(causal_post0.loc[causal_post0["target_label"] == lbl, w0d_col].mean()), 5)
                for lbl in CLASS_ORDER
            },
        }

    tercile_summary = {}
    for cls_name in CLASS_ORDER:
        tercile_summary[cls_name] = {}
        for stage in ("early", "mid", "late"):
            st = tercile_df[(tercile_df["target_label"] == cls_name) & (tercile_df["stage"] == stage)]
            tercile_summary[cls_name][stage] = {
                "avg_ear": round(float(st["avg_ear_mean"].mean()), 5),
                "ear_std": round(float(st["ear_std_mean"].mean()), 5),
                "ear_p10": round(float(st["ear_p10_mean"].mean()), 5),
                "pitch_std": round(float(st["pitch_std_mean"].mean()), 5),
                "avg_mar": round(float(st["avg_mar_mean"].mean()), 5),
            }

    # --- Section 7: Read-only Check vs CalibrationQualityConfig thresholds ---
    cal_cfg = CalibrationQualityConfig()
    alert_pids = part_df[part_df["scope"] == "ALERT"].sort_values("participant_id")
    below_min_ear = alert_pids[alert_pids["avg_ear_mean"] < cal_cfg.min_ear]["participant_id"].tolist()
    below_min_single_eye = alert_pids[
        (alert_pids["left_ear_mean"] < cal_cfg.min_single_eye_ear)
        | (alert_pids["right_ear_mean"] < cal_cfg.min_single_eye_ear)
    ]["participant_id"].tolist()
    above_max_ear = alert_pids[alert_pids["avg_ear_mean"] > cal_cfg.max_ear]["participant_id"].tolist()
    above_max_ear_std = alert_pids[alert_pids["ear_std_mean"] > cal_cfg.max_ear_std]["participant_id"].tolist()
    above_max_mar = alert_pids[alert_pids["avg_mar_mean"] > cal_cfg.max_mar]["participant_id"].tolist()

    return {
        "dataset_snapshot": {
            "total_windows": int(len(df)),
            "total_videos": int(df["session_id"].nunique()),
            "total_participants": int(df["participant_id"].nunique()),
            "target_fps_extracted": meta.get("target_fps"),
            "window_duration_ms": meta.get("window_duration_ms"),
            "window_step_ms": meta.get("window_step_ms"),
            "total_valid_frames_processed": meta.get("sampling_audit", {}).get("total_frames_processed"),
        },
        "ear_representation_audit": {
            "absolute_ear_mean_participant_eta2": round(float(b_idx.loc[ear_level_feats, "participant_eta_squared"].mean()), 4),
            "absolute_ear_mean_class_eta2": round(float(b_idx.loc[ear_level_feats, "class_eta_squared"].mean()), 5),
            "absolute_ear_mean_centered_class_eta2": round(float(b_idx.loc[ear_level_feats, "participant_centered_class_eta_squared"].mean()), 4),
            "distributional_ear_mean_participant_eta2": round(float(b_idx.loc[ear_dist_feats, "participant_eta_squared"].mean()), 4),
            "distributional_ear_mean_class_eta2": round(float(b_idx.loc[ear_dist_feats, "class_eta_squared"].mean()), 5),
            "distributional_ear_mean_centered_class_eta2": round(float(b_idx.loc[ear_dist_feats, "participant_centered_class_eta_squared"].mean()), 4),
            "ear_std_by_aperture_regime": {
                "low_ear_lt_0_17": _regime_summary(low_ear_mask),
                "mid_ear_0_17_to_0_40": _regime_summary(mid_ear_mask),
                "high_ear_gt_0_40": _regime_summary(high_ear_mask),
            },
            "bilateral_asymmetry_audit": {
                "global_abs_asym_mean": round(float(df_tmp["abs_ear_asym"].mean()), 5),
                "global_abs_asym_max": round(float(df_tmp["abs_ear_asym"].max()), 5),
                "abs_asym_participant_eta2": round(asym_pid_anova["eta_squared"], 5),
                "abs_asym_class_eta2": round(asym_cls_anova["eta_squared"], 5),
                "per_participant": per_pid_asym,
            },
            "observation_quality_and_motion": {
                "coverage_min": round(float(cov.min()), 5),
                "coverage_p05": round(float(cov.quantile(0.05)), 5),
                "coverage_median": round(float(cov.median()), 5),
                "windows_coverage_lt_1_0": imperfect_n,
                "windows_coverage_lt_0_99": below_99,
                "windows_coverage_lt_0_95": below_95,
                "windows_pitch_std_gt_4deg": int(high_pitch.sum()),
            },
        },
        "temporal_dynamics_audit": {
            "all_videos_contiguous_30s_within_100ms_frame_step": bool(stationarity_df["strict_30s_contiguous"].all()),
            "within_video_variability_by_class": {
                lbl: {
                    "avg_ear_within_video_std_mean": round(float(stationarity_df.loc[stationarity_df["target_label"] == lbl, "avg_ear_within_video_std"].mean()), 5),
                    "avg_ear_within_video_range_mean": round(float(stationarity_df.loc[stationarity_df["target_label"] == lbl, "avg_ear_within_video_range"].mean()), 5),
                    "ear_std_within_video_std_mean": round(float(stationarity_df.loc[stationarity_df["target_label"] == lbl, "ear_std_within_video_std"].mean()), 5),
                    "pitch_std_within_video_std_mean": round(float(stationarity_df.loc[stationarity_df["target_label"] == lbl, "pitch_std_within_video_std"].mean()), 5),
                    "mean_rule_state_transitions": round(float(stationarity_df.loc[stationarity_df["target_label"] == lbl, "rule_state_transitions"].mean()), 2),
                }
                for lbl in CLASS_ORDER
            },
            "opening_window_w0_non_neutrality": w0_class_stats,
            "causal_within_video_features_post_w0": causal_feature_checks,
            "within_video_tercile_trajectories": tercile_summary,
        },
        "window_duration_tradeoff_projections": {
            "current_30s_windows": int(len(df)),
            "projected_15s_non_overlapping": int(len(df) * 2),
            "projected_10s_non_overlapping": int(len(df) * 3),
            "projected_5s_non_overlapping": int(len(df) * 6),
            "independent_participant_count_invariant": int(df["participant_id"].nunique()),
            "independent_video_count_invariant": int(df["session_id"].nunique()),
        },
        "calibration_gate_read_only_check": {
            "calibration_quality_config": {
                "schema_version": CALIBRATION_SCHEMA_VERSION,
                "min_ear": cal_cfg.min_ear,
                "min_single_eye_ear": cal_cfg.min_single_eye_ear,
                "max_ear": cal_cfg.max_ear,
                "max_ear_std": cal_cfg.max_ear_std,
                "max_mar": cal_cfg.max_mar,
                "max_pose_std_deg": cal_cfg.max_pose_std_deg,
            },
            "fold1_alert_videos_below_min_ear_0_18": below_min_ear,
            "fold1_alert_videos_below_min_ear_count": len(below_min_ear),
            "fold1_alert_videos_below_single_eye_0_12": below_min_single_eye,
            "fold1_alert_videos_above_max_ear": above_max_ear,
            "fold1_alert_videos_above_max_ear_std": above_max_ear_std,
            "fold1_alert_videos_above_max_mar": above_max_mar,
        },
    }


def _generate_plots(
    df: pd.DataFrame,
    bias_df: pd.DataFrame,
    corr_pearson: pd.DataFrame,
    part_df: pd.DataFrame,
    deep_stats: dict[str, Any],
    part_eval_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, str]:
    """Generate clean, non-overclaiming scientific visualizations under Phase 4.1.6 outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_paths: dict[str, str] = {}

    # 1. Participant vs Class Eta-Squared Decomposition
    b_sorted = bias_df.sort_values("participant_eta_squared", ascending=True)
    y_pos = np.arange(len(b_sorted))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    h = 0.36
    ax.barh(y_pos + h / 2, b_sorted["participant_eta_squared"], height=h, label="Participant ID η² (Between-Subject)", color="#2b5c8f")
    ax.barh(y_pos - h / 2, b_sorted["class_eta_squared"], height=h, label="Pooled Class Label η²", color="#d95f02")
    ax.barh(y_pos - h / 2, b_sorted["participant_centered_class_eta_squared"], height=h * 0.45, label="Within-Participant Centered Class η² (Diagnostic)", color="#1b9e77", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(b_sorted["feature"])
    ax.set_xlabel("Proportion of Variance Explained (η²)")
    ax.set_title("Schema V2.1 (n=702, 12 Participants): Participant Variance Dominance vs Class Variance")
    ax.set_xlim(0.0, 1.05)
    for idx, (_, r) in enumerate(b_sorted.iterrows()):
        ax.text(
            max(r["participant_eta_squared"], r["class_eta_squared"]) + 0.012,
            idx,
            f"ratio={r['participant_to_class_eta_ratio']:.1f}x",
            va="center",
            fontsize=8,
            color="#333333",
        )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = out_dir / "plot_01_participant_vs_class_eta2.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    plot_paths["participant_vs_class_eta2"] = str(p1)

    # 2. EAR Across Participants & Classes (Absolute avg_ear vs Distributional ear_std)
    pids = sorted(df["participant_id"].astype(str).unique().tolist())
    class_colors = {"ALERT": "#1b9e77", "SLIGHTLY_DROWSY": "#e6ab02", "HIGHLY_DROWSY": "#d95f02"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 8.2), sharex=True)
    x_idx = np.arange(len(pids))
    offsets = {"ALERT": -0.22, "SLIGHTLY_DROWSY": 0.0, "HIGHLY_DROWSY": 0.22}

    for cls_name in CLASS_ORDER:
        sub_cls = part_df[part_df["scope"] == cls_name].set_index("participant_id").loc[pids]
        ax1.errorbar(
            x_idx + offsets[cls_name],
            sub_cls["avg_ear_mean"],
            yerr=sub_cls["avg_ear_std"],
            fmt="o",
            capsize=3,
            color=class_colors[cls_name],
            label=cls_name,
        )
        ax2.errorbar(
            x_idx + offsets[cls_name],
            sub_cls["ear_std_mean"],
            yerr=sub_cls["ear_std_std"],
            fmt="s",
            capsize=3,
            color=class_colors[cls_name],
            label=cls_name,
        )

    ax1.axhline(CalibrationQualityConfig().min_ear, color="#555555", linestyle="--", linewidth=1.1, label="CalibrationQualityConfig min_ear=0.18")
    ax1.set_ylabel("Mean avg_ear (±1 SD)")
    ax1.set_title("Between-Participant Baseline Spread Dwarfs Within-Participant Class Shifts (UTA-RLDD Fold1)")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.set_ylabel("Within-Window ear_std (±1 SD)")
    ax2.set_xlabel("Participant ID (Fold1)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(pids)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p2 = out_dir / "plot_02_ear_across_participants_and_classes.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    plot_paths["ear_across_participants_and_classes"] = str(p2)

    # 3. 13x13 Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10.2, 8.6))
    mat = corr_pearson.to_numpy(dtype=float)
    im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    labels = list(corr_pearson.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if abs(val) > 0.58 else "black",
            )
    ax.set_title("Pearson Correlation Matrix Across 13 Schema V2.1 Features (n=702)")
    fig.tight_layout()
    p3 = out_dir / "plot_03_feature_correlation_heatmap.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    plot_paths["feature_correlation_heatmap"] = str(p3)

    # 4. Within-Participant (HIGHLY_DROWSY - ALERT) Shifts & OOF Errors
    alert_rows = part_df[part_df["scope"] == "ALERT"].set_index("participant_id").loc[pids]
    hd_rows = part_df[part_df["scope"] == "HIGHLY_DROWSY"].set_index("participant_id").loc[pids]
    pe = part_eval_df.set_index("participant_id").loc[pids]

    d_ear = (hd_rows["avg_ear_mean"] - alert_rows["avg_ear_mean"]).to_numpy(dtype=float)
    d_estd = (hd_rows["ear_std_mean"] - alert_rows["ear_std_mean"]).to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    bar_colors_ear = ["#1b9e77" if v < 0 else "#d95f02" for v in d_ear]
    ax1.bar(x_idx, d_ear, color=bar_colors_ear, alpha=0.85)
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(pids)
    ax1.set_xlabel("Participant ID")
    ax1.set_ylabel("HIGHLY_DROWSY minus ALERT avg_ear")
    ax1.set_title("Within-Participant Δavg_ear (HD - ALERT)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.bar(x_idx - 0.18, pe["lr_window_acc"], width=0.35, label="LR OOF Window Acc", color="#7570b3")
    ax2.bar(x_idx + 0.18, pe["rf_window_acc"], width=0.35, label="RF OOF Window Acc", color="#e7298a")
    ax2.axhline(1.0 / 3.0, color="#444444", linestyle="--", linewidth=1.0, label="3-Class Chance (0.333)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(pids)
    ax2.set_xlabel("Participant ID")
    ax2.set_ylabel("Phase 4.1.5 OOF Window Accuracy")
    ax2.set_title("OOF Generalization Performance by Participant (n=12)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p4 = out_dir / "plot_04_within_participant_class_shifts.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    plot_paths["within_participant_class_shifts"] = str(p4)

    # 5. Within-Video Temporal Progression (Terciles) & Bilateral Eye Asymmetry
    terc = deep_stats["temporal_dynamics_audit"]["within_video_tercile_trajectories"]
    asym_map = deep_stats["ear_representation_audit"]["bilateral_asymmetry_audit"]["per_participant"]
    stages = ["early", "mid", "late"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for cls_name in CLASS_ORDER:
        y_ear = [terc[cls_name][st]["avg_ear"] for st in stages]
        ax1.plot(stages, y_ear, marker="o", linewidth=2.0, color=class_colors[cls_name], label=cls_name)
    ax1.set_ylabel("Mean avg_ear Across Videos")
    ax1.set_xlabel("Within-Video Stage (~10-Min Recording Terciles)")
    ax1.set_title("Mean Within-Video avg_ear Trajectory (Start Already Diverges)")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(linestyle="--", alpha=0.35)

    signed_asym = [asym_map[p]["signed_mean"] for p in pids]
    asym_cols = ["#2b5c8f" if v >= 0 else "#a63603" for v in signed_asym]
    ax2.bar(x_idx, signed_asym, color=asym_cols, alpha=0.85)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(pids)
    ax2.set_xlabel("Participant ID")
    ax2.set_ylabel("Mean (left_ear - right_ear)")
    ax2.set_title("Participant Bilateral EAR Asymmetry (Camera/Yaw Bias)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p5 = out_dir / "plot_05_temporal_trajectory_and_bilateral_asymmetry.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    plot_paths["temporal_trajectory_and_bilateral_asymmetry"] = str(p5)

    return plot_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 4.1.6 generalization & feature strategy audit.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.csv",
        help="Read-only V2.1 features CSV.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.metadata.json",
        help="Read-only V2.1 metadata JSON.",
    )
    parser.add_argument(
        "--phase45-dir",
        type=Path,
        default=PHASE45_OUTPUTS_DIR,
        help="Read-only Phase 4.1.5 evaluation outputs directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_AUDIT_OUTPUT_DIR,
        help="Target directory for Phase 4.1.6 audit artifacts.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, dtype={"sample_id": str, "participant_id": str, "session_id": str})
    meta = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    oof_df = pd.read_csv(
        Path(args.phase45_dir) / "oof_window_predictions.csv",
        dtype={"sample_id": str, "participant_id": str, "session_id": str},
    )
    part_eval_df = pd.read_csv(
        Path(args.phase45_dir) / "participant_analysis.csv",
        dtype={"participant_id": str},
    )
    eval_json = json.loads((Path(args.phase45_dir) / "evaluation.json").read_text(encoding="utf-8"))

    # Align OOF predictions strictly on immutable window key without modifying source CSVs
    merged_oof = df[["sample_id", "window_start_ms", "window_end_ms"]].merge(
        oof_df,
        on=["sample_id", "window_start_ms", "window_end_ms"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged_oof) != len(df):
        raise RuntimeError(f"Window alignment mismatch between V2.1 CSV ({len(df)}) and OOF CSV ({len(merged_oof)}).")

    part_df = _build_participant_feature_table(df, CORE_TEMPORAL_FEATURE_NAMES_V2_1)
    class_df = _build_class_feature_table(df, CORE_TEMPORAL_FEATURE_NAMES_V2_1)
    bias_df, corr_pearson, corr_spearman = _build_bias_and_correlation_tables(
        df=df,
        class_df=class_df,
        oof_df=merged_oof,
        eval_json=eval_json,
        feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    )
    deep_stats = _compute_deep_diagnostics(
        df=df,
        meta=meta,
        part_df=part_df,
        bias_df=bias_df,
        oof_df=merged_oof,
        feature_names=CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    )
    plot_paths = _generate_plots(
        df=df,
        bias_df=bias_df,
        corr_pearson=corr_pearson,
        part_df=part_df,
        deep_stats=deep_stats,
        part_eval_df=part_eval_df,
        out_dir=out_dir,
    )

    # Save exact required CSV deliverables
    part_csv = out_dir / "participant_feature_analysis.csv"
    class_csv = out_dir / "class_feature_analysis.csv"
    corr_csv = out_dir / "feature_correlation.csv"
    spearman_csv = out_dir / "feature_spearman_correlation.csv"
    bias_csv = out_dir / "feature_bias_analysis.csv"

    part_df.to_csv(part_csv, index=False)
    class_df.to_csv(class_csv, index=False)
    corr_pearson.to_csv(corr_csv, index_label="feature")
    corr_spearman.to_csv(spearman_csv, index_label="feature")
    bias_df.to_csv(bias_csv, index=False)

    # Verify all protected hashes remained intact
    all_protected = [*PROTECTED_ASSET_PATHS, *ADDITIONAL_PROTECTED_PHASE45_PATHS]
    protected_hashes = {str(p): compute_file_sha256(p) for p in all_protected if p.exists()}

    # Cross-check against Phase 4.1.5 recorded protected hashes
    mismatches: list[str] = []
    for p_str, old_digest in eval_json.get("protected_asset_sha256", {}).items():
        cur_digest = protected_hashes.get(p_str)
        if cur_digest != old_digest:
            mismatches.append(p_str)
    for p_str, old_digest in eval_json.get("artifact_sha256", {}).items():
        if Path(p_str).exists():
            if compute_file_sha256(Path(p_str)) != old_digest:
                mismatches.append(p_str)
    if mismatches:
        raise RuntimeError(f"Protected asset SHA-256 mismatch detected: {mismatches}")

    generated_files = [part_csv, class_csv, corr_csv, spearman_csv, bias_csv, *[Path(p) for p in plot_paths.values()]]
    summary_payload = {
        "audit_phase": "4.1.6_cross_subject_generalization_and_feature_strategy_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scipy_version": sys.modules["scipy"].__version__,
        },
        "source_inputs": {
            "v21_csv": str(args.csv),
            "v21_csv_sha256": compute_file_sha256(args.csv),
            "phase45_evaluation_json": str(Path(args.phase45_dir) / "evaluation.json"),
        },
        "protected_assets_verified_count": len(protected_hashes),
        "protected_asset_mismatches": mismatches,
        "generated_data_and_plot_hashes": {str(p): compute_file_sha256(p) for p in generated_files},
        "diagnostics": deep_stats,
        "plots": plot_paths,
    }
    stats_json = out_dir / "audit_summary_stats.json"
    stats_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"[OK] Phase 4.1.6 quantitative audit completed -> {out_dir}")
    print(f"     Protected assets verified intact : {len(protected_hashes)} (mismatches={len(mismatches)})")
    print("     Top Participant-Bias Features (participant_eta2 / class_eta2):")
    for _, r in bias_df.sort_values("participant_eta_squared", ascending=False).head(6).iterrows():
        print(
            f"       - {r['feature']:<26}: pid_eta2={r['participant_eta_squared']:.4f} | "
            f"cls_eta2={r['class_eta_squared']:.4f} | centered_cls_eta2={r['participant_centered_class_eta_squared']:.4f} | "
            f"ratio={r['participant_to_class_eta_ratio']:>6.1f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
