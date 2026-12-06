"""Phase 4.2c — Isolated Offline V2.2 Feature Engineering & Evaluation Runner.

Strictly offline experimental benchmarking on UTA-RLDD Fold1 V2.1 features.
Does NOT alter production schemas, runtime behavior, saved models, datasets,
calibration files, or Stage A pilot captures.
"""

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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sleepwatch.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, ML_OUTPUTS_DIR, OUTPUTS_DIR
from sleepwatch.ml.data_splitter import DataSplitError, assert_disjoint_groups
from sleepwatch.ml.evaluate import (
    ModelEvaluationResult,
    evaluate_oof_video_aggregation,
    evaluate_predictions,
    save_confusion_matrix_plot,
)
from sleepwatch.ml.feature_builder import BASELINE_DEPENDENT_FEATURES_V2_1
from sleepwatch.ml.label_mapping import get_label_mapping_metadata
from sleepwatch.ml.phase4_5_experiment import PROTECTED_ASSET_PATHS, collect_existing_sha256, compute_file_sha256
from sleepwatch.ml.v2_2_features import (
    EXPERIMENT_SCHEMA_V2_2,
    FEATURE_CONFIGS_V2_2,
    build_v2_2_feature_dataframe,
    verify_no_feature_leakage,
)
from sleepwatch.ml.validation import validate_v21_dataset


DEFAULT_V21_CSV_PATH: Path = DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.csv"
DEFAULT_V21_METADATA_PATH: Path = DATA_PROCESSED_DIR / "uta_rldd_features_v2_1.metadata.json"
DEFAULT_V22_OUTPUTS_DIR: Path = ML_OUTPUTS_DIR / "phase4_2_v2_2"
DEFAULT_V21_SPLIT_JSON: Path = ML_OUTPUTS_DIR / "phase4_5_v2_1" / "fold_assignments.json"
DEFAULT_CANONICAL_FOLD1_SPLIT_JSON: Path = ML_OUTPUTS_DIR / "fold1_cv_split_assignments.json"

ALL_PROTECTED_ASSETS_V2_2: tuple[Path, ...] = PROTECTED_ASSET_PATHS + (
    ML_MODELS_DIR / "experiments" / "phase4_5_v2_1" / "logistic_regression" / "model.joblib",
    ML_MODELS_DIR / "experiments" / "phase4_5_v2_1" / "logistic_regression" / "metadata.json",
    ML_MODELS_DIR / "experiments" / "phase4_5_v2_1" / "random_forest" / "model.joblib",
    ML_MODELS_DIR / "experiments" / "phase4_5_v2_1" / "random_forest" / "metadata.json",
    ML_OUTPUTS_DIR / "phase4_5_v2_1" / "evaluation.json",
    ML_OUTPUTS_DIR / "phase4_5_v2_1" / "fold_assignments.json",
)


@dataclass(frozen=True)
class V22ExperimentSummary:
    """Summary metadata and artifact paths for a completed V2.2 offline run."""

    outputs_dir: Path
    evaluation_json_path: Path
    summary_csv_path: Path
    fold_metrics_csv_path: Path
    schema_json_path: Path
    reproducibility_json_path: Path
    results_payload: dict[str, Any]
    protected_hashes_before: dict[str, str]
    protected_hashes_after: dict[str, str]


def _assert_isolated_output_dir(outputs_dir: Path) -> Path:
    resolved = Path(outputs_dir).resolve()
    forbidden = {
        Path(ML_OUTPUTS_DIR).resolve(),
        (ML_OUTPUTS_DIR / "phase4_5_v2_1").resolve(),
        Path(DATA_PROCESSED_DIR).resolve(),
        Path(ML_MODELS_DIR).resolve(),
        (ML_MODELS_DIR / "experiments" / "phase4_5_v2_1").resolve(),
        (OUTPUTS_DIR / "calibration").resolve(),
    }
    if resolved in forbidden:
        raise ValueError(
            f"Refusing non-isolated output directory {resolved}; use an isolated directory "
            "such as outputs/ml/phase4_2_v2_2/."
        )
    return resolved


def build_v2_2_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build fixed, pre-specified scikit-learn candidate pipelines (no test-fold tuning)."""
    return {
        "dummy_most_frequent": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "dummy_stratified": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("classifier", DummyClassifier(strategy="stratified", random_state=random_state)),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=4,
                        min_samples_leaf=10,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_depth=4,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _load_explicit_cv_splits(
    df: pd.DataFrame,
    split_json_path: Path,
    protocol_name: str,
    group_col: str = "participant_id",
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(Path(split_json_path).read_text(encoding="utf-8"))
    raw_folds = payload.get("folds")
    if not isinstance(raw_folds, list) or not raw_folds:
        raise DataSplitError(f"Expected non-empty 'folds' list in {split_json_path}.")

    groups = df[group_col].astype(str)
    all_idx = np.arange(len(df))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    fold_meta: list[dict[str, Any]] = []
    seen_val_idx: list[int] = []

    for entry in raw_folds:
        fold_idx = int(entry["fold_index"])
        val_parts = sorted(str(p) for p in entry["val_participants"])
        val_mask = groups.isin(val_parts).to_numpy()
        val_idx = all_idx[val_mask]
        tr_idx = all_idx[~val_mask]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            raise DataSplitError(f"Protocol {protocol_name} fold {fold_idx} produced empty partition.")
        assert_disjoint_groups(
            df.iloc[tr_idx],
            df.iloc[val_idx],
            group_col=group_col,
        )
        splits.append((tr_idx, val_idx))
        seen_val_idx.extend(int(i) for i in val_idx)
        fold_meta.append(
            {
                "fold_index": fold_idx,
                "train_participants": sorted(groups.iloc[tr_idx].unique().tolist()),
                "val_participants": val_parts,
                "train_window_count": int(len(tr_idx)),
                "val_window_count": int(len(val_idx)),
                "val_session_count": int(df.iloc[val_idx]["session_id"].astype(str).nunique()),
            }
        )

    if len(seen_val_idx) != len(df) or len(set(seen_val_idx)) != len(df):
        raise DataSplitError(
            f"Protocol {protocol_name} ({split_json_path}) does not cover every row exactly once."
        )

    return splits, fold_meta, {
        "protocol_name": protocol_name,
        "strategy": str(payload.get("cv_strategy", "StratifiedGroupKFold")),
        "source_split_json": str(split_json_path),
        "n_folds": len(splits),
        "participant_leakage_verified_zero": True,
        "folds": fold_meta,
    }


def _build_lopo_splits(
    df: pd.DataFrame,
    group_col: str = "participant_id",
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]], dict[str, Any]]:
    groups = df[group_col].astype(str)
    logo = LeaveOneGroupOut()
    dummy_x = np.zeros((len(df), 1), dtype=float)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    fold_meta: list[dict[str, Any]] = []

    raw_splits = list(logo.split(dummy_x, df["target_label"].astype(str), groups))
    # Sort deterministically by held-out participant_id
    ordered = sorted(
        raw_splits,
        key=lambda pair: sorted(groups.iloc[pair[1]].unique().tolist())[0],
    )
    for fold_idx, (tr_idx, val_idx) in enumerate(ordered, start=1):
        assert_disjoint_groups(df.iloc[tr_idx], df.iloc[val_idx], group_col=group_col)
        val_parts = sorted(groups.iloc[val_idx].unique().tolist())
        splits.append((tr_idx, val_idx))
        fold_meta.append(
            {
                "fold_index": fold_idx,
                "train_participants": sorted(groups.iloc[tr_idx].unique().tolist()),
                "val_participants": val_parts,
                "train_window_count": int(len(tr_idx)),
                "val_window_count": int(len(val_idx)),
                "val_session_count": int(df.iloc[val_idx]["session_id"].astype(str).nunique()),
            }
        )

    return splits, fold_meta, {
        "protocol_name": "lopo_supplementary",
        "strategy": "LeaveOneGroupOut(group=participant_id)",
        "n_folds": len(splits),
        "participant_leakage_verified_zero": True,
        "folds": fold_meta,
    }


def _highly_drowsy_error_stats(
    ev: ModelEvaluationResult,
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    hd_i = list(target_names).index("HIGHLY_DROWSY")
    al_i = list(target_names).index("ALERT")
    sd_i = list(target_names).index("SLIGHTLY_DROWSY")
    cm = ev.confusion_matrix
    support = int(sum(cm[hd_i]))
    missed_alert = int(cm[hd_i][al_i])
    missed_slightly = int(cm[hd_i][sd_i])
    return {
        "support": support,
        "true_positives": int(cm[hd_i][hd_i]),
        "recall": float(ev.per_class_metrics["HIGHLY_DROWSY"]["recall"]),
        "precision": float(ev.per_class_metrics["HIGHLY_DROWSY"]["precision"]),
        "f1": float(ev.per_class_metrics["HIGHLY_DROWSY"]["f1"]),
        "missed_as_alert": missed_alert,
        "missed_as_alert_rate": float(missed_alert / support) if support else 0.0,
        "missed_as_slightly_drowsy": missed_slightly,
    }


def _extract_model_internals_summary(
    fold_pipelines: list[Pipeline],
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    if not fold_pipelines:
        return {}
    clf0 = fold_pipelines[0].named_steps["classifier"]
    if hasattr(clf0, "coef_"):
        abs_mats = [np.mean(np.abs(np.asarray(p.named_steps["classifier"].coef_, dtype=float)), axis=0) for p in fold_pipelines]
        mat = np.vstack(abs_mats)
        ddof = 1 if mat.shape[0] > 1 else 0
        per_class_lists: dict[str, list[np.ndarray]] = {lbl: [] for lbl in target_names}
        for p in fold_pipelines:
            clf = p.named_steps["classifier"]
            cls_map = {str(c): idx for idx, c in enumerate(clf.classes_)}
            cmat = np.asarray(clf.coef_, dtype=float)
            for lbl in target_names:
                per_class_lists[lbl].append(cmat[cls_map[lbl]])

        rows: list[dict[str, Any]] = []
        for col_i, feat in enumerate(feature_names):
            item: dict[str, Any] = {
                "feature": feat,
                "mean_abs_coef_mean": float(np.mean(mat[:, col_i])),
                "mean_abs_coef_std": float(np.std(mat[:, col_i], ddof=ddof)),
            }
            for lbl in target_names:
                arr = np.vstack(per_class_lists[lbl])
                item[f"coef_{lbl}_mean"] = float(np.mean(arr[:, col_i]))
            rows.append(item)
        rows.sort(key=lambda r: r["mean_abs_coef_mean"], reverse=True)
        return {"type": "standardized_logistic_coefficients", "features": rows}

    if hasattr(clf0, "feature_importances_"):
        mat = np.vstack(
            [np.asarray(p.named_steps["classifier"].feature_importances_, dtype=float) for p in fold_pipelines]
        )
        ddof = 1 if mat.shape[0] > 1 else 0
        rows = [
            {
                "feature": feat,
                "gini_importance_mean": float(np.mean(mat[:, col_i])),
                "gini_importance_std": float(np.std(mat[:, col_i], ddof=ddof)),
            }
            for col_i, feat in enumerate(feature_names)
        ]
        rows.sort(key=lambda r: r["gini_importance_mean"], reverse=True)
        return {"type": "gini_feature_importances", "features": rows}
    return {}


def _run_cv_for_config_and_protocol(
    df: pd.DataFrame,
    feature_names: tuple[str, ...],
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_meta: list[dict[str, Any]],
    target_names: tuple[str, ...],
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    verify_no_feature_leakage(feature_names)
    X_all = df.loc[:, list(feature_names)].copy()
    y_all = df["target_label"].astype(str).reset_index(drop=True)
    n_rows = len(df)

    oof_base = df.loc[
        :,
        [
            c
            for c in ("sample_id", "participant_id", "session_id", "target_label", "target_id", "window_start_ms", "window_end_ms")
            if c in df.columns
        ],
    ].copy()
    fold_ids = np.zeros(n_rows, dtype=int)
    for f_i, (_tr, va) in enumerate(splits, start=1):
        fold_ids[va] = f_i
    oof_base["cv_fold"] = fold_ids

    pipelines = build_v2_2_candidate_pipelines(random_state=random_state)
    model_results: dict[str, Any] = {}
    fold_detail_rows: list[dict[str, Any]] = []
    video_merged_df: pd.DataFrame | None = None

    for model_name, template in pipelines.items():
        oof_preds = np.empty(n_rows, dtype=object)
        oof_probs = np.zeros((n_rows, len(target_names)), dtype=np.float64)
        fold_pipelines: list[Pipeline] = []
        fold_win_accs: list[float] = []
        fold_win_bals: list[float] = []
        fold_win_f1s: list[float] = []
        fold_vid_accs: list[float] = []
        fold_vid_bals: list[float] = []
        fold_vid_f1s: list[float] = []
        total_train_s = 0.0
        total_inf_ms = 0.0

        for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
            est = sklearn.base.clone(template)
            X_tr = X_all.iloc[tr_idx]
            y_tr = y_all.iloc[tr_idx]
            X_va = X_all.iloc[val_idx]
            y_va = y_all.iloc[val_idx]

            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            total_train_s += fit_s
            fold_pipelines.append(est)

            t1 = time.perf_counter()
            raw_probs = est.predict_proba(X_va)
            inf_ms = (time.perf_counter() - t1) * 1000.0
            total_inf_ms += inf_ms

            classes = [str(c) for c in est.classes_]
            class_to_col = {c: idx for idx, c in enumerate(classes)}
            pred_indices = np.argmax(raw_probs, axis=1)
            val_pred = np.asarray([classes[int(idx)] for idx in pred_indices], dtype=object)

            oof_preds[val_idx] = val_pred
            for t_i, lbl in enumerate(target_names):
                src_col = class_to_col.get(lbl)
                if src_col is not None:
                    oof_probs[val_idx, t_i] = raw_probs[:, src_col]

            win_ev = evaluate_predictions(
                model_name=f"{model_name}_f{fold_idx}_win",
                y_true=y_va,
                y_pred=val_pred,
                target_names=target_names,
                train_time_sec=fit_s,
                inference_time_ms=inf_ms,
            )

            fold_oof = pd.DataFrame(
                {
                    "session_id": df.iloc[val_idx]["session_id"].astype(str).values,
                    "participant_id": df.iloc[val_idx]["participant_id"].astype(str).values,
                    "target_label": y_va.values,
                    "_pred": val_pred,
                    **{
                        f"_prob_{lbl}": (
                            raw_probs[:, class_to_col[lbl]] if lbl in class_to_col else np.zeros(len(val_idx))
                        )
                        for lbl in target_names
                    },
                }
            )
            vid_ev, _vid_maj, _vid_tbl = evaluate_oof_video_aggregation(
                model_name=f"{model_name}_f{fold_idx}",
                oof_df=fold_oof,
                target_names=target_names,
                prob_cols_by_class={lbl: f"_prob_{lbl}" for lbl in target_names},
                pred_col="_pred",
                label_col="target_label",
                video_col="session_id",
            )
            vid_hd = _highly_drowsy_error_stats(vid_ev, target_names)

            fold_win_accs.append(win_ev.accuracy)
            fold_win_bals.append(win_ev.balanced_accuracy)
            fold_win_f1s.append(win_ev.macro_f1)
            fold_vid_accs.append(vid_ev.accuracy)
            fold_vid_bals.append(vid_ev.balanced_accuracy)
            fold_vid_f1s.append(vid_ev.macro_f1)

            fold_detail_rows.append(
                {
                    "model_name": model_name,
                    "fold_index": fold_idx,
                    "val_participants": "|".join(fold_meta[fold_idx - 1]["val_participants"]),
                    "val_videos": int(fold_meta[fold_idx - 1]["val_session_count"]),
                    "val_windows": int(len(val_idx)),
                    "video_acc": float(vid_ev.accuracy),
                    "video_balanced_acc": float(vid_ev.balanced_accuracy),
                    "video_macro_f1": float(vid_ev.macro_f1),
                    "video_hd_recall": float(vid_hd["recall"]),
                    "video_hd_missed_as_alert": int(vid_hd["missed_as_alert"]),
                    "window_acc": float(win_ev.accuracy),
                    "window_balanced_acc": float(win_ev.balanced_accuracy),
                    "window_macro_f1": float(win_ev.macro_f1),
                }
            )

        pred_col = f"{model_name}_oof_pred"
        oof_base[pred_col] = pd.Series(oof_preds, dtype=str).values
        prob_map: dict[str, str] = {}
        for t_i, lbl in enumerate(target_names):
            pcol = f"{model_name}_prob_{lbl}"
            oof_base[pcol] = oof_probs[:, t_i]
            prob_map[lbl] = pcol

        window_oof_ev = evaluate_predictions(
            model_name=f"{model_name}_oof_window",
            y_true=y_all,
            y_pred=oof_base[pred_col],
            target_names=target_names,
            train_time_sec=total_train_s,
            inference_time_ms=total_inf_ms,
        )
        video_oof_ev, video_maj_ev, video_tbl = evaluate_oof_video_aggregation(
            model_name=f"{model_name}_oof",
            oof_df=oof_base,
            target_names=target_names,
            prob_cols_by_class=prob_map,
            pred_col=pred_col,
            label_col="target_label",
            video_col="session_id",
            inference_time_ms=total_inf_ms,
        )

        renamed = {f"mean_prob_{lbl}": f"{model_name}_mean_prob_{lbl}" for lbl in target_names}
        renamed["pred_mean_prob"] = f"{model_name}_video_pred_mean_prob"
        if "pred_majority_vote" in video_tbl.columns:
            renamed["pred_majority_vote"] = f"{model_name}_video_pred_majority_vote"
        vid_slice = video_tbl.rename(columns=renamed)
        if video_merged_df is None:
            meta_cols = oof_base[["session_id", "cv_fold"]].drop_duplicates("session_id")
            video_merged_df = vid_slice.merge(meta_cols, on="session_id", how="left")
        else:
            add_cols = [c for c in renamed.values() if c in vid_slice.columns]
            video_merged_df = video_merged_df.merge(
                vid_slice[["session_id"] + add_cols],
                on="session_id",
                how="left",
            )

        ddof = 1 if len(fold_vid_accs) > 1 else 0
        fold_summary = {
            "n_folds": len(fold_vid_accs),
            "video_accuracy_mean": float(np.mean(fold_vid_accs)),
            "video_accuracy_std": float(np.std(fold_vid_accs, ddof=ddof)),
            "video_accuracy_min": float(np.min(fold_vid_accs)),
            "video_accuracy_max": float(np.max(fold_vid_accs)),
            "video_balanced_accuracy_mean": float(np.mean(fold_vid_bals)),
            "video_balanced_accuracy_std": float(np.std(fold_vid_bals, ddof=ddof)),
            "video_macro_f1_mean": float(np.mean(fold_vid_f1s)),
            "video_macro_f1_std": float(np.std(fold_vid_f1s, ddof=ddof)),
            "window_accuracy_mean": float(np.mean(fold_win_accs)),
            "window_accuracy_std": float(np.std(fold_win_accs, ddof=ddof)),
            "window_balanced_accuracy_mean": float(np.mean(fold_win_bals)),
            "window_balanced_accuracy_std": float(np.std(fold_win_bals, ddof=ddof)),
            "window_macro_f1_mean": float(np.mean(fold_win_f1s)),
            "window_macro_f1_std": float(np.std(fold_win_f1s, ddof=ddof)),
        }

        internals = _extract_model_internals_summary(fold_pipelines, feature_names, target_names)
        model_results[model_name] = {
            "video_oof_mean_prob": video_oof_ev.to_dict(),
            "video_oof_majority_vote": video_maj_ev.to_dict() if video_maj_ev is not None else None,
            "window_oof_supplementary": window_oof_ev.to_dict(),
            "highly_drowsy_video": _highly_drowsy_error_stats(video_oof_ev, target_names),
            "highly_drowsy_window": _highly_drowsy_error_stats(window_oof_ev, target_names),
            "fold_variability": fold_summary,
            "fold_diagnostics": internals,
        }

    assert video_merged_df is not None
    return model_results, oof_base, video_merged_df, fold_detail_rows


def run_v2_2_experiment(
    *,
    v21_csv_path: Path = DEFAULT_V21_CSV_PATH,
    v21_metadata_path: Path = DEFAULT_V21_METADATA_PATH,
    v21_split_json_path: Path | None = DEFAULT_V21_SPLIT_JSON,
    canonical_fold1_split_json_path: Path | None = DEFAULT_CANONICAL_FOLD1_SPLIT_JSON,
    outputs_dir: Path = DEFAULT_V22_OUTPUTS_DIR,
    random_state: int = 42,
    save_confusion_matrices: bool = True,
) -> V22ExperimentSummary:
    """Run the isolated Phase 4.2c V2.2 offline evaluation suite and save structured artifacts."""
    out_dir = _assert_isolated_output_dir(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protected_before = collect_existing_sha256(ALL_PROTECTED_ASSETS_V2_2)

    df_raw = pd.read_csv(
        v21_csv_path,
        dtype={"sample_id": str, "participant_id": str, "session_id": str},
    )
    meta_payload = (
        json.loads(Path(v21_metadata_path).read_text(encoding="utf-8"))
        if v21_metadata_path is not None and Path(v21_metadata_path).exists()
        else None
    )
    v21_validation = validate_v21_dataset(
        df=df_raw,
        metadata=meta_payload,
        require_uncalibrated_provenance=True,
    )
    if not v21_validation.get("passed", False):
        raise ValueError(f"V2.1 source CSV validation failed: {v21_validation.get('errors')}")

    if "dataset_name" in df_raw.columns:
        ds_names = sorted(df_raw["dataset_name"].astype(str).unique().tolist())
        if ds_names != ["UTA-RLDD"]:
            raise ValueError(f"Unexpected dataset contamination in source CSV: {ds_names}")

    label_meta = get_label_mapping_metadata(dataset_name="UTA-RLDD", task_name="alertness_3class")
    target_names = tuple(str(c) for c in label_meta["target_classes"])

    v22_df, feature_diag = build_v2_2_feature_dataframe(df_raw)
    # Double-check deterministic repeatability on separate derivation pass
    v22_df_repeat, feature_diag_repeat = build_v2_2_feature_dataframe(df_raw)
    if feature_diag["deterministic_feature_sha256"] != feature_diag_repeat["deterministic_feature_sha256"]:
        raise RuntimeError("V2.2 feature generation failed determinism check.")

    v22_csv_out = out_dir / "uta_rldd_features_v2_2_candidates.csv"
    v22_meta_out = out_dir / "uta_rldd_features_v2_2_candidates.metadata.json"
    v22_df.to_csv(v22_csv_out, index=False)

    dataset_info = {
        "experiment_schema_version": EXPERIMENT_SCHEMA_V2_2,
        "dataset_name": "UTA-RLDD",
        "dataset_subset": "Fold1_only",
        "source_v21_csv_path": str(v21_csv_path),
        "source_v21_csv_sha256": compute_file_sha256(Path(v21_csv_path)),
        "derived_v22_csv_path": str(v22_csv_out),
        "derived_v22_csv_sha256": compute_file_sha256(v22_csv_out),
        "n_participants": int(v22_df["participant_id"].nunique()),
        "participant_ids": sorted(v22_df["participant_id"].astype(str).unique().tolist()),
        "n_videos": int(v22_df["session_id"].nunique()),
        "n_windows": int(len(v22_df)),
        "window_class_distribution": {
            str(k): int(v) for k, v in v22_df["target_label"].value_counts().items()
        },
        "weak_supervision_note": (
            "12 participants, 36 videos, 702 correlated 30s windows carrying weak video-level labels; "
            "video-level mean-probability OOF (36 videos) is primary and window metrics are supplementary only."
        ),
    }

    schema_json_path = out_dir / "feature_schema_v2_2.json"
    schema_json_path.write_text(
        json.dumps(
            {
                "experiment_schema_version": EXPERIMENT_SCHEMA_V2_2,
                "dataset_metadata": dataset_info,
                "feature_diagnostics": feature_diag,
                "excluded_baseline_dependent_features": list(BASELINE_DEPENDENT_FEATURES_V2_1),
                "feature_configurations": {
                    "config_a_v2_1_baseline": {
                        "count": len(FEATURE_CONFIGS_V2_2["config_a_v2_1_baseline"]),
                        "features": list(FEATURE_CONFIGS_V2_2["config_a_v2_1_baseline"]),
                        "description": "Existing V2.1 13 calibration-independent features.",
                    },
                    "config_b_v2_2_compact": {
                        "count": len(FEATURE_CONFIGS_V2_2["config_b_v2_2_compact"]),
                        "features": list(FEATURE_CONFIGS_V2_2["config_b_v2_2_compact"]),
                        "description": "Compact 9 normalized/scale-invariant V2.2 candidate set.",
                    },
                    "config_c_v2_2_pruned": {
                        "count": len(FEATURE_CONFIGS_V2_2["config_c_v2_2_pruned"]),
                        "features": list(FEATURE_CONFIGS_V2_2["config_c_v2_2_pruned"]),
                        "description": (
                            "5 non-redundant core normalized features excluding ear_iqr_ratio, "
                            "mar_std, pitch_std, and missing_face_percentage based on Phase 4.2 audit."
                        ),
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    v22_meta_out.write_text(
        json.dumps(
            {
                "experiment_schema_version": EXPERIMENT_SCHEMA_V2_2,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_metadata": dataset_info,
                "validation_summary": v21_validation,
                "feature_diagnostics": feature_diag,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Assemble evaluation protocols
    protocol_specs: list[tuple[str, list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]], dict[str, Any]]] = []
    if v21_split_json_path is not None and Path(v21_split_json_path).exists():
        sp, fm, pmeta = _load_explicit_cv_splits(v22_df, Path(v21_split_json_path), "sgkf_v21_primary")
        protocol_specs.append(("sgkf_v21_primary", sp, fm, pmeta))
    if canonical_fold1_split_json_path is not None and Path(canonical_fold1_split_json_path).exists():
        sp, fm, pmeta = _load_explicit_cv_splits(
            v22_df,
            Path(canonical_fold1_split_json_path),
            "sgkf_fold1_canonical",
        )
        protocol_specs.append(("sgkf_fold1_canonical", sp, fm, pmeta))

    lopo_sp, lopo_fm, lopo_meta = _build_lopo_splits(v22_df)
    protocol_specs.append(("lopo_supplementary", lopo_sp, lopo_fm, lopo_meta))

    evaluations: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    cm_paths: dict[str, str] = {}

    for proto_name, splits, fold_meta, proto_meta in protocol_specs:
        proto_block: dict[str, Any] = {
            "protocol_metadata": proto_meta,
            "feature_configs": {},
        }
        for cfg_name, feat_names in FEATURE_CONFIGS_V2_2.items():
            cfg_res, oof_df, video_df, fold_rows = _run_cv_for_config_and_protocol(
                df=v22_df,
                feature_names=feat_names,
                splits=splits,
                fold_meta=fold_meta,
                target_names=target_names,
                random_state=random_state,
            )
            proto_block["feature_configs"][cfg_name] = {
                "feature_names": list(feat_names),
                "n_features": len(feat_names),
                "models": cfg_res,
            }

            if proto_name == protocol_specs[0][0]:
                oof_df.to_csv(out_dir / f"oof_window_{cfg_name}_{proto_name}.csv", index=False)
                video_df.to_csv(out_dir / f"oof_video_{cfg_name}_{proto_name}.csv", index=False)

            for r in fold_rows:
                all_fold_rows.append(
                    {
                        "protocol": proto_name,
                        "feature_config": cfg_name,
                        **r,
                    }
                )

            for model_name, m_data in cfg_res.items():
                v_oof = m_data["video_oof_mean_prob"]
                w_oof = m_data["window_oof_supplementary"]
                hd_v = m_data["highly_drowsy_video"]
                fv = m_data["fold_variability"]
                summary_rows.append(
                    {
                        "protocol": proto_name,
                        "feature_config": cfg_name,
                        "n_features": len(feat_names),
                        "model_name": model_name,
                        "n_participants": dataset_info["n_participants"],
                        "n_videos": dataset_info["n_videos"],
                        "n_windows": dataset_info["n_windows"],
                        "video_acc": round(float(v_oof["accuracy"]), 4),
                        "video_bal_acc": round(float(v_oof["balanced_accuracy"]), 4),
                        "video_macro_f1": round(float(v_oof["macro_f1"]), 4),
                        "video_hd_recall": round(float(hd_v["recall"]), 4),
                        "video_hd_to_alert": int(hd_v["missed_as_alert"]),
                        "fold_video_acc_mean": round(float(fv["video_accuracy_mean"]), 4),
                        "fold_video_acc_std": round(float(fv["video_accuracy_std"]), 4),
                        "fold_video_f1_mean": round(float(fv["video_macro_f1_mean"]), 4),
                        "fold_video_f1_std": round(float(fv["video_macro_f1_std"]), 4),
                        "window_acc_supp": round(float(w_oof["accuracy"]), 4),
                        "window_bal_acc_supp": round(float(w_oof["balanced_accuracy"]), 4),
                        "window_macro_f1_supp": round(float(w_oof["macro_f1"]), 4),
                    }
                )

                if save_confusion_matrices and proto_name == protocol_specs[0][0] and not model_name.startswith("dummy_"):
                    cm_path = out_dir / f"cm_video_{proto_name}_{cfg_name}_{model_name}.png"
                    save_confusion_matrix_plot(
                        cm=v_oof["confusion_matrix"],
                        target_names=target_names,
                        title=f"Video OOF: {cfg_name} / {model_name} ({proto_name})",
                        output_path=cm_path,
                    )
                    cm_paths[f"{proto_name}:{cfg_name}:{model_name}"] = str(cm_path)

        evaluations[proto_name] = proto_block

    summary_csv_path = out_dir / "model_comparison_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    fold_metrics_csv_path = out_dir / "fold_and_participant_metrics.csv"
    pd.DataFrame(all_fold_rows).to_csv(fold_metrics_csv_path, index=False)

    results_payload = {
        "experiment_name": "Phase 4.2c V2.2 Feature Engineering Experiment",
        "experiment_schema_version": EXPERIMENT_SCHEMA_V2_2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "random_state": int(random_state),
            "model_hyperparameters": {
                "dummy_most_frequent": {"strategy": "most_frequent"},
                "dummy_stratified": {"strategy": "stratified", "random_state": int(random_state)},
                "logistic_regression": {"C": 0.5, "penalty": "l2", "class_weight": "balanced", "max_iter": 1000, "scaler": "StandardScaler (fold-local)"},
                "random_forest": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 10, "class_weight": "balanced_subsample"},
                "extra_trees": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 10, "class_weight": "balanced"},
            },
        },
        "dataset_metadata": dataset_info,
        "feature_diagnostics": feature_diag,
        "protocols": evaluations,
        "confusion_matrix_paths": cm_paths,
    }
    evaluation_json_path = out_dir / "evaluation_results.json"
    evaluation_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    protected_after = collect_existing_sha256(ALL_PROTECTED_ASSETS_V2_2)
    mismatches = [
        p for p in protected_before if protected_before[p] != protected_after.get(p)
    ]
    if mismatches:
        raise RuntimeError(f"Protected asset SHA-256 mismatch after experiment: {mismatches}")

    generated_hashes = collect_existing_sha256(
        [
            evaluation_json_path,
            summary_csv_path,
            fold_metrics_csv_path,
            schema_json_path,
            v22_csv_out,
            v22_meta_out,
        ]
    )
    repro_json_path = out_dir / "reproducibility_hashes.json"
    repro_json_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "protected_assets_verified_unchanged": True,
                "protected_hashes_before": protected_before,
                "protected_hashes_after": protected_after,
                "generated_output_hashes": generated_hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return V22ExperimentSummary(
        outputs_dir=out_dir,
        evaluation_json_path=evaluation_json_path,
        summary_csv_path=summary_csv_path,
        fold_metrics_csv_path=fold_metrics_csv_path,
        schema_json_path=schema_json_path,
        reproducibility_json_path=repro_json_path,
        results_payload=results_payload,
        protected_hashes_before=protected_before,
        protected_hashes_after=protected_after,
    )
