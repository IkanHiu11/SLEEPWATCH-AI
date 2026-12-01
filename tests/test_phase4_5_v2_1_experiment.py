"""Automated tests for Phase 4.1.5 — Schema V2.1 ML Retraining & Grouped CV Experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sleepwatch.config import ML_MODELS_DIR, ML_OUTPUTS_DIR, MLConfig
from sleepwatch.dashboard.monitor_service import discover_available_ml_models
from sleepwatch.ml import (
    ALL_METADATA_COLUMNS,
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CALIBRATION_STATUS_UNAVAILABLE,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMA_V2_1,
    METADATA_COLUMNS_V2_1,
    MLPredictor,
    THRESHOLD_SOURCE_UNAVAILABLE,
    load_model_bundle,
    run_phase4_5_v21_experiment,
)
from sleepwatch.ml.phase4_5_experiment import (
    DEFAULT_PHASE45_MODELS_DIR,
    DEFAULT_PHASE45_OUTPUTS_DIR,
    DEFAULT_V1_EVALUATION_PATH,
    DEFAULT_V1_SPLIT_PATH,
    compute_file_sha256,
)


def _synthetic_v21_dataset(
    seed: int = 123,
    n_participants: int = 12,
    windows_per_video: int = 4,
    extreme_participant_id: str | None = None,
) -> pd.DataFrame:
    """Create a synthetic Schema V2.1 dataset (uncalibrated, all 13 baseline cols NaN)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    class_specs = [
        ("Alert", "ALERT", 0, 0.36, 0.014, 0.34, 0.39, 0.010, 0.7),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 0.30, 0.030, 0.25, 0.35, 0.030, 1.5),
        ("Drowsy", "HIGHLY_DROWSY", 2, 0.22, 0.055, 0.14, 0.31, 0.075, 3.2),
    ]
    for p_idx in range(1, n_participants + 1):
        pid = f"{p_idx:02d}"
        offset = 100.0 if extreme_participant_id == pid else 0.0
        for src_lbl, tgt_lbl, tgt_id, ear_mu, ear_sd, p10_mu, p90_mu, mar_sd, pitch_sd in class_specs:
            code = {"Alert": "0", "Low Vigilant": "5", "Drowsy": "10"}[src_lbl]
            sess = f"{pid}_{code}"
            for w_idx in range(windows_per_video):
                p10 = float(max(0.05, p10_mu + rng.normal(0.0, 0.004)))
                p90 = float(max(p10 + 0.02, p90_mu + rng.normal(0.0, 0.004)))
                row: dict[str, Any] = {
                    "sample_id": f"uta_rldd_{sess}",
                    "participant_id": pid,
                    "session_id": sess,
                    "dataset_name": "UTA-RLDD",
                    "fold_id": 1,
                    "source_label": src_lbl,
                    "target_label": tgt_lbl,
                    "target_id": tgt_id,
                    "label_granularity": "video_level_weak_label",
                    "window_start_ms": w_idx * 30_000,
                    "window_end_ms": (w_idx + 1) * 30_000,
                    "baseline_calibrated": False,
                    "calibration_status": CALIBRATION_STATUS_UNAVAILABLE,
                    "threshold_source": THRESHOLD_SOURCE_UNAVAILABLE,
                    "rule_classifier_state": tgt_lbl,
                    "rule_classifier_confidence": 0.75,
                    "avg_ear": float(ear_mu + offset + rng.normal(0.0, 0.01)),
                    "left_ear": float(ear_mu + 0.008 + offset + rng.normal(0.0, 0.01)),
                    "right_ear": float(ear_mu - 0.008 + offset + rng.normal(0.0, 0.01)),
                    "ear_std": float(max(0.002, ear_sd + rng.normal(0.0, 0.002))),
                    "ear_iqr": float(max(0.002, ear_sd * 1.15 + rng.normal(0.0, 0.002))),
                    "ear_p10": p10,
                    "ear_p90": p90,
                    "ear_p10_to_p90_ratio": float(p10 / p90),
                    "avg_mar": float(0.02 + tgt_id * 0.03 + abs(rng.normal(0.0, 0.004))),
                    "mar_std": float(max(0.001, mar_sd + rng.normal(0.0, 0.003))),
                    "pitch_std": float(max(0.1, pitch_sd + rng.normal(0.0, 0.2))),
                    "measurement_coverage_ratio": 0.96,
                    "missing_face_percentage": 4.0,
                }
                for bfeat in BASELINE_DEPENDENT_FEATURES_V2_1:
                    row[bfeat] = float("nan")
                rows.append(row)
    return pd.DataFrame(rows, columns=list(METADATA_COLUMNS_V2_1) + list(FEATURE_NAMES_V2_1))


def _write_v21_pair(tmp_path: Path, df: pd.DataFrame, stem: str = "synth_v2_1") -> tuple[Path, Path]:
    csv_path = tmp_path / f"{stem}.csv"
    meta_path = tmp_path / f"{stem}.metadata.json"
    df.to_csv(csv_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "feature_schema_version": FEATURE_SCHEMA_V2_1,
                "proxy_calibration_enabled": False,
                "calibration_status_counts": {CALIBRATION_STATUS_UNAVAILABLE: int(len(df))},
                "threshold_source_counts": {THRESHOLD_SOURCE_UNAVAILABLE: int(len(df))},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return csv_path, meta_path


def test_phase45_v21_experiment_pipeline_and_artifacts(tmp_path: Path) -> None:
    """Verify full V2.1 5-fold grouped CV, OOF coverage, perm importance, and isolated artifacts."""
    df = _synthetic_v21_dataset(seed=77, n_participants=12, windows_per_video=4)
    csv_path, meta_path = _write_v21_pair(tmp_path, df)
    out_dir = tmp_path / "outputs" / "phase4_5_v2_1"
    exp_models_dir = tmp_path / "models" / "experiments" / "phase4_5_v2_1"

    result = run_phase4_5_v21_experiment(
        v21_csv_path=csv_path,
        v21_metadata_path=meta_path,
        outputs_dir=out_dir,
        experimental_models_dir=exp_models_dir,
        v1_evaluation_path=None,
        v1_split_path=None,
        n_splits=5,
        random_state=42,
        permutation_n_repeats=5,
        run_matched_v1_split=False,
    )

    assert result.preprocessing_summary["selected_feature_count"] == 13
    assert tuple(result.preprocessing_summary["selected_feature_names"]) == CORE_TEMPORAL_FEATURE_NAMES_V2_1
    assert set(result.preprocessing_summary["selected_feature_names"]).isdisjoint(ALL_METADATA_COLUMNS)
    assert set(result.preprocessing_summary["selected_feature_names"]).isdisjoint(BASELINE_DEPENDENT_FEATURES_V2_1)
    assert result.cv_metadata["participant_leakage_verified_zero"] is True
    assert result.cv_metadata["all_classes_in_all_val_folds_verified"] is True
    assert result.cv_metadata["exact_one_oof_per_window_verified"] is True
    assert result.cv_metadata["official_5fold_protocol_used"] is False

    # Participant disjointness & full participant coverage across all 5 validation folds
    seen_participants: list[str] = []
    for fold in result.cv_metadata["folds"]:
        assert set(fold["train_participants"]).isdisjoint(set(fold["val_participants"]))
        seen_participants.extend(fold["val_participants"])
    assert sorted(seen_participants) == [f"{i:02d}" for i in range(1, 13)]

    # Verify required output files
    for required_file in (
        result.oof_window_predictions_path,
        result.oof_video_predictions_path,
        result.fold_assignments_path,
        result.evaluation_json_path,
        result.model_comparison_md_path,
        result.participant_analysis_csv_path,
    ):
        assert required_file.is_file()

    oof_df = pd.read_csv(result.oof_window_predictions_path, dtype={"participant_id": str, "session_id": str})
    vid_df = pd.read_csv(result.oof_video_predictions_path, dtype={"participant_id": str, "session_id": str})
    part_df = pd.read_csv(result.participant_analysis_csv_path, dtype={"participant_id": str})

    assert len(oof_df) == len(df)
    assert len(vid_df) == 36
    assert len(part_df) == 12
    assert set(oof_df["cv_fold"].unique()) == {1, 2, 3, 4, 5}
    assert vid_df["session_id"].nunique() == 36

    for model_name in ("logistic_regression", "random_forest"):
        rec = result.models[model_name]
        assert 0.0 <= rec.window_oof_evaluation.macro_f1 <= 1.0
        assert 0.0 <= rec.video_oof_evaluation.macro_f1 <= 1.0
        assert "recall" in rec.highly_drowsy_focus["video_oof_mean_prob"]

        # Held-out permutation importance strictly covers the 13 calibration-independent features
        ranked = rec.permutation_importance_summary["ranked_features"]
        assert len(ranked) == 13
        assert {item["feature"] for item in ranked} == set(CORE_TEMPORAL_FEATURE_NAMES_V2_1)
        assert all(len(item["fold_macro_f1_drops"]) == 5 for item in ranked)

        # Experimental bundle loads with schema 2.1 and live_deployment_approved=False
        bundle = load_model_bundle(
            model_name=model_name,
            models_dir=exp_models_dir,
            expected_schema_version=FEATURE_SCHEMA_V2_1,
        )
        assert bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES_V2_1
        assert bundle.model_metadata["experimental_phase"] == "4.1.5_v2_1"
        assert bundle.model_metadata["live_deployment_approved"] is False

        pred = MLPredictor.from_saved_model(
            model_name=model_name,
            models_dir=exp_models_dir,
            ml_config=MLConfig(feature_schema_version=FEATURE_SCHEMA_V2_1),
        )
        sample_row = {name: float(df.iloc[0][name]) for name in CORE_TEMPORAL_FEATURE_NAMES_V2_1}
        res = pred.predict_from_feature_dict(sample_row)
        assert res.sufficient_data is True

    # Verify stored SHA-256 digests match files on disk
    for path_str, expected_digest in result.artifact_hashes.items():
        assert compute_file_sha256(Path(path_str)) == expected_digest


def test_phase45_blocks_baseline_leak_live_leak_and_protected_paths(tmp_path: Path) -> None:
    """Reject corrupted provenance, non-UTA rows, or attempts to target production directories."""
    df_ok = _synthetic_v21_dataset(seed=11)
    csv_ok, meta_ok = _write_v21_pair(tmp_path, df_ok, stem="ok")

    # Block targeting top-level production outputs_dir or models_dir
    with pytest.raises(ValueError, match="isolated subdirectory"):
        run_phase4_5_v21_experiment(
            v21_csv_path=csv_ok,
            v21_metadata_path=meta_ok,
            outputs_dir=ML_OUTPUTS_DIR,
            experimental_models_dir=tmp_path / "exp_models",
        )
    with pytest.raises(ValueError, match="experiments subdirectory"):
        run_phase4_5_v21_experiment(
            v21_csv_path=csv_ok,
            v21_metadata_path=meta_ok,
            outputs_dir=tmp_path / "exp_outputs",
            experimental_models_dir=ML_MODELS_DIR,
        )

    # Reject leaked baseline-dependent feature value (non-NaN perclos)
    df_leak = df_ok.copy()
    df_leak.loc[0, "perclos"] = 18.0
    csv_leak, meta_leak = _write_v21_pair(tmp_path, df_leak, stem="leak")
    with pytest.raises(ValueError, match="validation failed"):
        run_phase4_5_v21_experiment(
            v21_csv_path=csv_leak,
            v21_metadata_path=meta_leak,
            outputs_dir=tmp_path / "out_leak",
            experimental_models_dir=tmp_path / "mod_leak",
            run_matched_v1_split=False,
        )

    # Reject live-monitoring contamination inside training dataset
    df_live = df_ok.copy()
    df_live.loc[0, "dataset_name"] = "LiveWebcam"
    csv_live, meta_live = _write_v21_pair(tmp_path, df_live, stem="live")
    with pytest.raises(ValueError, match="Dataset contamination"):
        run_phase4_5_v21_experiment(
            v21_csv_path=csv_live,
            v21_metadata_path=meta_live,
            outputs_dir=tmp_path / "out_live",
            experimental_models_dir=tmp_path / "mod_live",
            run_matched_v1_split=False,
        )


def test_phase45_fold_local_scaling_has_no_validation_leakage(tmp_path: Path) -> None:
    """Training-fold scaler mean/scale must remain unchanged even if held-out participant is extreme."""
    df_base = _synthetic_v21_dataset(seed=21, extreme_participant_id=None)
    df_ext = _synthetic_v21_dataset(seed=21, extreme_participant_id="01")

    csv_b, meta_b = _write_v21_pair(tmp_path, df_base, stem="base")
    csv_e, meta_e = _write_v21_pair(tmp_path, df_ext, stem="ext")

    res_b = run_phase4_5_v21_experiment(
        v21_csv_path=csv_b,
        v21_metadata_path=meta_b,
        outputs_dir=tmp_path / "out_b",
        experimental_models_dir=tmp_path / "mod_b",
        v1_evaluation_path=None,
        v1_split_path=None,
        permutation_n_repeats=2,
        run_matched_v1_split=False,
        save_models=False,
    )
    res_e = run_phase4_5_v21_experiment(
        v21_csv_path=csv_e,
        v21_metadata_path=meta_e,
        outputs_dir=tmp_path / "out_e",
        experimental_models_dir=tmp_path / "mod_e",
        v1_evaluation_path=None,
        v1_split_path=None,
        permutation_n_repeats=2,
        run_matched_v1_split=False,
        save_models=False,
    )

    # Identify validation fold containing participant "01" and compare LR training metrics on non-01 folds vs exact split
    fold_01_b = next(f["fold_index"] for f in res_b.cv_metadata["folds"] if "01" in f["val_participants"])
    fold_01_e = next(f["fold_index"] for f in res_e.cv_metadata["folds"] if "01" in f["val_participants"])
    assert fold_01_b == fold_01_e

    # All non-01 training windows inside participant 01's validation fold produced identical LR classifier predictions
    # on another participant in that same validation fold because participant 01's extreme avg_ear never fitted the scaler
    oof_b = pd.read_csv(res_b.oof_window_predictions_path, dtype={"participant_id": str})
    oof_e = pd.read_csv(res_e.oof_window_predictions_path, dtype={"participant_id": str})
    same_fold_other_parts = (oof_b["cv_fold"] == fold_01_b) & (oof_b["participant_id"] != "01")
    assert (
        oof_b.loc[same_fold_other_parts, "logistic_regression_oof_pred"].tolist()
        == oof_e.loc[same_fold_other_parts, "logistic_regression_oof_pred"].tolist()
    )


def test_live_discovery_ignores_experimental_phase45_models_and_v1_intact() -> None:
    """Confirm discover_available_ml_models still loads ONLY protected V1 models, ignoring experiments/."""
    discovered = discover_available_ml_models(ML_MODELS_DIR)
    assert discovered == ["logistic_regression", "random_forest"]
    assert "experiments" not in discovered

    for model_name in discovered:
        bundle = load_model_bundle(model_name, models_dir=ML_MODELS_DIR, expected_schema_version="1.0")
        assert bundle.feature_schema_version == "1.0"
        assert len(bundle.feature_names) == 17

    if DEFAULT_PHASE45_OUTPUTS_DIR.exists() and DEFAULT_PHASE45_MODELS_DIR.exists():
        eval_payload = json.loads((DEFAULT_PHASE45_OUTPUTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
        assert eval_payload["dataset_metadata"]["total_windows"] == 702
        assert eval_payload["dataset_metadata"]["total_sessions"] == 36
        assert eval_payload["dataset_metadata"]["total_participants"] == 12
        assert eval_payload["preprocessing_summary"]["selected_feature_count"] == 13
        assert eval_payload["cv_metadata"]["participant_leakage_verified_zero"] is True
        if DEFAULT_V1_EVALUATION_PATH.exists() and DEFAULT_V1_SPLIT_PATH.exists():
            assert eval_payload["v1_vs_v21_comparison"] is not None
            assert eval_payload["matched_v1_split_control"] is not None
        for model_name in ("logistic_regression", "random_forest"):
            exp_bundle = load_model_bundle(
                model_name,
                models_dir=DEFAULT_PHASE45_MODELS_DIR,
                expected_schema_version=FEATURE_SCHEMA_V2_1,
            )
            assert exp_bundle.model_metadata["live_deployment_approved"] is False
