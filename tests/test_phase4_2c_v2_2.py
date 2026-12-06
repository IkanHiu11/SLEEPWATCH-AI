"""Automated unit and integration tests for Phase 4.2c V2.2 offline feature experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleepwatch.config import DATA_PROCESSED_DIR, ML_MODELS_DIR, ML_OUTPUTS_DIR, OUTPUTS_DIR, PROJECT_ROOT
from sleepwatch.ml.feature_builder import BASELINE_DEPENDENT_FEATURES_V2_1, FEATURE_NAMES_V2_1, METADATA_COLUMNS_V2_1
from sleepwatch.ml.phase4_2_v2_2_experiment import (
    _build_lopo_splits,
    _load_explicit_cv_splits,
    build_v2_2_candidate_pipelines,
    run_v2_2_experiment,
)
from sleepwatch.ml.v2_2_features import (
    CONFIG_A_V2_1_BASELINE,
    CONFIG_B_V2_2_COMPACT,
    CONFIG_C_V2_2_PRUNED,
    FEATURE_CONFIGS_V2_2,
    build_v2_2_feature_dataframe,
    compute_safe_normalized_ratio,
    verify_no_feature_leakage,
)


def _synthetic_v21_dataframe(n_participants: int = 6, seed: int = 42) -> pd.DataFrame:
    """Create valid isolated synthetic V2.1 feature rows across participants and sessions."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    class_specs = [
        ("Alert", "ALERT", 0, 0.34, 0.025, 0.015, 0.29, 0.39, 0.012, 0.002, 1.4),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 0.28, 0.032, 0.020, 0.21, 0.35, 0.018, 0.004, 1.8),
        ("Drowsy", "HIGHLY_DROWSY", 2, 0.21, 0.041, 0.028, 0.12, 0.31, 0.024, 0.006, 2.2),
    ]
    for p_idx in range(1, n_participants + 1):
        pid = f"{p_idx:02d}"
        offset = (p_idx % 3 - 1) * 0.05
        for src_lbl, tgt_lbl, tgt_id, ear, ear_s, ear_iqr, p10, p90, mar, mar_s, pitch_s in class_specs:
            sess = f"{pid}_{tgt_id * 5}"
            for w_idx in range(4):
                avg_ear = max(0.08, ear + offset + float(rng.normal(0.0, 0.008)))
                left_ear = avg_ear + float(rng.normal(0.0, 0.004))
                right_ear = avg_ear - float(rng.normal(0.0, 0.004))
                ep90 = max(0.09, p90 + offset)
                ep10 = max(0.03, p10 + offset)
                ratio = float(np.clip(ep10 / ep90, 0.0, 1.0))
                row: dict[str, object] = {
                    "sample_id": sess,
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
                    "calibration_status": "uncalibrated_no_baseline",
                    "threshold_source": "none_unavailable",
                    "rule_classifier_state": tgt_lbl,
                    "rule_classifier_confidence": 0.7,
                    "avg_ear": avg_ear,
                    "left_ear": left_ear,
                    "right_ear": right_ear,
                    "ear_std": max(0.001, ear_s + float(rng.normal(0.0, 0.003))),
                    "ear_iqr": max(0.001, ear_iqr + float(rng.normal(0.0, 0.002))),
                    "ear_p10": ep10,
                    "ear_p90": ep90,
                    "ear_p10_to_p90_ratio": ratio,
                    "avg_mar": max(0.001, mar + float(rng.normal(0.0, 0.002))),
                    "mar_std": max(0.0001, mar_s + float(rng.normal(0.0, 0.0005))),
                    "pitch_std": max(0.1, pitch_s + float(rng.normal(0.0, 0.2))),
                    "measurement_coverage_ratio": 1.0,
                    "missing_face_percentage": 0.0,
                }
                for b_col in BASELINE_DEPENDENT_FEATURES_V2_1:
                    row[b_col] = float("nan")
                rows.append(row)
    ordered_cols = list(METADATA_COLUMNS_V2_1) + list(FEATURE_NAMES_V2_1)
    return pd.DataFrame(rows).loc[:, ordered_cols]


def test_v2_2_safe_ratio_zero_denominator_and_non_finite_guards() -> None:
    num = pd.Series([0.04, 0.04, 0.04, -0.02, float("nan"), float("inf")])
    den = pd.Series([0.40, 0.00, 0.005, 0.20, 0.30, 0.30])

    # Non-negative numerator requirement rejects negative numerator and < 0.01 denominator
    res_strict = compute_safe_normalized_ratio(
        num,
        den,
        min_denominator=0.01,
        require_non_negative_numerator=True,
    )
    assert res_strict.iloc[0] == pytest.approx(0.10)
    assert pd.isna(res_strict.iloc[1])
    assert pd.isna(res_strict.iloc[2])
    assert pd.isna(res_strict.iloc[3])
    assert pd.isna(res_strict.iloc[4])
    assert pd.isna(res_strict.iloc[5])

    # Absolute asymmetry preserves magnitude when denominator >= 0.01
    res_abs = compute_safe_normalized_ratio(
        num,
        den,
        min_denominator=0.01,
        absolute_numerator=True,
    )
    assert res_abs.iloc[0] == pytest.approx(0.10)
    assert res_abs.iloc[3] == pytest.approx(0.10)
    assert pd.isna(res_abs.iloc[1])
    assert pd.isna(res_abs.iloc[2])


def test_v2_2_schema_isolation_determinism_and_leakage_guards() -> None:
    df = _synthetic_v21_dataframe()
    original_copy = df.copy(deep=True)

    # Inject edge rows to confirm guarded derivation without mutating source
    edge_df = df.copy(deep=True)
    edge_df.loc[0, "avg_ear"] = 0.0
    edge_df.loc[1, "avg_ear"] = float("nan")
    edge_df.loc[2, "ear_std"] = float("inf")

    out_1, diag_1 = build_v2_2_feature_dataframe(edge_df)
    out_2, diag_2 = build_v2_2_feature_dataframe(edge_df)

    # Exact determinism and zero input mutation
    assert diag_1["deterministic_feature_sha256"] == diag_2["deterministic_feature_sha256"]
    pd.testing.assert_frame_equal(df, original_copy)

    # Zero/NaN denominators produce NaN rather than fabricated values or inf
    assert pd.isna(out_1.loc[0, "ear_cv"])
    assert pd.isna(out_1.loc[0, "ear_iqr_ratio"])
    assert pd.isna(out_1.loc[0, "normalized_eye_asymmetry"])
    assert pd.isna(out_1.loc[1, "ear_cv"])
    assert pd.isna(out_1.loc[2, "ear_cv"])
    assert diag_1["guarded_low_or_nonfinite_ear_denom_rows"] == 2
    assert all(diag_1["infinity_counts"][c] == 0 for c in CONFIG_B_V2_2_COMPACT)

    # Normal row formulas verified exact
    row3 = out_1.iloc[3]
    assert row3["ear_cv"] == pytest.approx(row3["ear_std"] / abs(row3["avg_ear"]))
    assert row3["ear_iqr_ratio"] == pytest.approx(row3["ear_iqr"] / abs(row3["avg_ear"]))
    assert row3["normalized_eye_asymmetry"] == pytest.approx(
        abs(row3["left_ear"] - row3["right_ear"]) / abs(row3["avg_ear"])
    )

    # Verify non-NaN uncalibrated baseline columns fail explicitly instead of silent acceptance
    contaminated = df.copy(deep=True)
    contaminated.loc[0, "perclos"] = 12.5
    with pytest.raises(ValueError, match="baseline-dependent"):
        build_v2_2_feature_dataframe(contaminated)

    # Verify leakage guard blocks identifier, timestamp, FPS, target, and baseline features
    for bad_feat in (
        "participant_id",
        "session_id",
        "target_label",
        "window_start_ms",
        "valid_measurement_count",
        "perclos",
        "relative_ear_to_baseline",
    ):
        with pytest.raises(ValueError, match="Blocked"):
            verify_no_feature_leakage(("ear_cv", bad_feat))

    # Confirm V2.2 configs exclude raw collinear EAR columns
    for raw_ear_col in ("avg_ear", "left_ear", "right_ear", "ear_p10", "ear_p90"):
        assert raw_ear_col not in CONFIG_B_V2_2_COMPACT
        assert raw_ear_col not in CONFIG_C_V2_2_PRUNED
    assert len(CONFIG_A_V2_1_BASELINE) == 13
    assert len(CONFIG_B_V2_2_COMPACT) == 9
    assert len(CONFIG_C_V2_2_PRUNED) == 5
    assert set(FEATURE_CONFIGS_V2_2) == {
        "config_a_v2_1_baseline",
        "config_b_v2_2_compact",
        "config_c_v2_2_pruned",
    }


def test_v2_2_fold_local_preprocessing_and_isolation(tmp_path: Path) -> None:
    clean_df = _synthetic_v21_dataframe(n_participants=6, seed=7)
    # Inject a training NaN vs distinct participant distribution to prove fold-local stats
    df_with_nan = clean_df.copy(deep=True)
    df_with_nan.loc[df_with_nan["participant_id"] == "01", "ear_std"] = float("nan")
    v22_df, _ = build_v2_2_feature_dataframe(df_with_nan)

    lopo_splits, _meta, _pmeta = _build_lopo_splits(v22_df)
    assert len(lopo_splits) == 6
    feat_cols = list(CONFIG_C_V2_2_PRUNED)

    pipelines = build_v2_2_candidate_pipelines(random_state=42)
    lr_pipe = pipelines["logistic_regression"]

    for tr_idx, val_idx in lopo_splits:
        tr_parts = set(v22_df.iloc[tr_idx]["participant_id"].astype(str))
        val_parts = set(v22_df.iloc[val_idx]["participant_id"].astype(str))
        assert tr_parts.isdisjoint(val_parts)

        from sklearn.base import clone

        est = clone(lr_pipe)
        X_tr = v22_df.iloc[tr_idx].loc[:, feat_cols]
        y_tr = v22_df.iloc[tr_idx]["target_label"].astype(str)
        est.fit(X_tr, y_tr)

        # Imputer statistics and scaler means must match strictly training fold X_tr, NOT full dataset
        expected_medians = np.nanmedian(X_tr.to_numpy(dtype=float), axis=0)
        np.testing.assert_allclose(est.named_steps["imputer"].statistics_, expected_medians, rtol=1e-7)

    # Confirm protected directories cannot be targeted
    csv_path = tmp_path / "synth_v21.csv"
    clean_df.to_csv(csv_path, index=False)
    for forbidden_dir in (
        ML_OUTPUTS_DIR,
        ML_OUTPUTS_DIR / "phase4_5_v2_1",
        ML_MODELS_DIR,
        DATA_PROCESSED_DIR,
        OUTPUTS_DIR / "calibration",
    ):
        with pytest.raises(ValueError, match="non-isolated"):
            run_v2_2_experiment(
                v21_csv_path=csv_path,
                v21_metadata_path=tmp_path / "no_meta.json",
                v21_split_json_path=None,
                canonical_fold1_split_json_path=None,
                outputs_dir=forbidden_dir,
            )

    # Synthetic end-to-end isolated execution succeeds cleanly
    split_json = tmp_path / "split.json"
    split_json.write_text(
        json.dumps(
            {
                "cv_strategy": "synthetic_3fold",
                "folds": [
                    {"fold_index": 1, "val_participants": ["01", "02"]},
                    {"fold_index": 2, "val_participants": ["03", "04"]},
                    {"fold_index": 3, "val_participants": ["05", "06"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    res = run_v2_2_experiment(
        v21_csv_path=csv_path,
        v21_metadata_path=tmp_path / "no_meta.json",
        v21_split_json_path=split_json,
        canonical_fold1_split_json_path=None,
        outputs_dir=tmp_path / "v22_out",
        save_confusion_matrices=False,
    )
    assert res.evaluation_json_path.is_file()
    assert res.summary_csv_path.is_file()
    assert res.fold_metrics_csv_path.is_file()
    assert res.reproducibility_json_path.is_file()
    assert res.protected_hashes_before == res.protected_hashes_after


def test_real_fold1_split_assignments_and_v2_2_outputs_consistency() -> None:
    """Verify saved Phase 4.2c outputs match clean Fold1 V2.1 dataset & split integrity."""
    v21_csv = PROJECT_ROOT / "data" / "processed" / "uta_rldd_features_v2_1.csv"
    v22_eval = PROJECT_ROOT / "outputs" / "ml" / "phase4_2_v2_2" / "evaluation_results.json"
    if not v21_csv.is_file() or not v22_eval.is_file():
        pytest.skip("Real Fold1 V2.1 CSV or Phase 4.2c evaluation results not present.")

    df = pd.read_csv(v21_csv, dtype={"sample_id": str, "participant_id": str, "session_id": str})
    for split_file in (
        PROJECT_ROOT / "outputs" / "ml" / "phase4_5_v2_1" / "fold_assignments.json",
        PROJECT_ROOT / "outputs" / "ml" / "fold1_cv_split_assignments.json",
    ):
        splits, fold_meta, _ = _load_explicit_cv_splits(df, split_file, split_file.stem)
        assert len(splits) == 5
        val_parts_all = [p for fm in fold_meta for p in fm["val_participants"]]
        assert len(val_parts_all) == 12
        assert len(set(val_parts_all)) == 12

    payload = json.loads(v22_eval.read_text(encoding="utf-8"))
    assert payload["dataset_metadata"]["n_participants"] == 12
    assert payload["dataset_metadata"]["n_videos"] == 36
    assert payload["dataset_metadata"]["n_windows"] == 702
    assert set(payload["protocols"].keys()) == {
        "sgkf_v21_primary",
        "sgkf_fold1_canonical",
        "lopo_supplementary",
    }
