"""Automated software tests for Phase 4 ML infrastructure (uses synthetic data only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MLConfig,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    PROJECT_ROOT,
    RIGHT_EYE_EAR_INDICES,
)
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.features import FrameFeatures
from sleepwatch.ml import (
    APPROVED_FEATURE_SCHEMAS,
    APPROVED_TARGET_MAPPING,
    CORE_TEMPORAL_FEATURE_NAMES,
    FEATURE_NAMES,
    UNBASELINE_EXCLUDED_FEATURES,
    DataSplitError,
    DatasetManifest,
    ExtractionProgress,
    FeatureSchemaError,
    LabelMappingError,
    MLPredictor,
    ManifestSample,
    ManifestValidationError,
    ModelArtifactBundle,
    ModelArtifactError,
    ModelOverwriteBlockedError,
    ResolvedSplitGroups,
    ZeroBlinkDurationImputer,
    assert_disjoint_groups,
    build_feature_vector,
    build_uta_rldd_manifest_from_dir,
    compare_rule_vs_ml,
    create_cv_splits,
    create_official_fold_split,
    create_train_test_split,
    evaluate_oof_video_aggregation,
    evaluate_video_level_aggregation,
    extract_features_from_manifest,
    extract_windows_from_frame_stream,
    get_label_mapping_metadata,
    has_official_folds,
    has_saved_model,
    load_manifest_csv,
    load_model_bundle,
    load_split_assignments,
    map_to_target_label,
    prepare_unbaseline_dataset,
    resolve_split_evaluation_groups,
    run_grouped_cv_training,
    run_training_pipeline,
    save_manifest_csv,
    save_model_bundle,
    save_split_assignments,
    validate_dataset_compatibility,
    validate_official_folds,
)
from sleepwatch.ml.feature_builder import METADATA_COLUMNS
from sleepwatch.temporal import TemporalAnalysisPipeline
from sleepwatch.video_io import VideoFrame


def _make_dummy_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic-video-placeholder")
    return path


def _make_baseline() -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-23T00:00:00+00:00",
        sample_count=40,
        duration_seconds=6.0,
        ear=0.40,
        mar=0.01,
        pitch=-10.0,
        yaw=0.0,
        roll=0.0,
    )


def _synthetic_feature_dataframe(seed: int = 42) -> pd.DataFrame:
    """Create a synthetic multi-participant imbalanced feature DataFrame for software tests ONLY."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    participants = [f"P{i:02d}" for i in range(1, 11)]
    # Imbalanced class counts per participant: more Alert, fewer Low Vigilant & Drowsy
    class_specs = [
        ("Alert", "ALERT", 0, 5, 0.37, 3.0, 0.02, 0.0, 0, 0, "ALERT"),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 3, 0.30, 19.0, 0.10, -4.0, 1, 0, "SLIGHTLY_DROWSY"),
        ("Drowsy", "HIGHLY_DROWSY", 2, 2, 0.22, 38.0, 0.22, -11.0, 2, 2, "HIGHLY_DROWSY"),
    ]

    for p_idx, pid in enumerate(participants):
        for src_lbl, tgt_lbl, tgt_id, n_win, ear_mu, perclos_mu, mar_mu, pitch_mu, yawns, nods, rule_state in class_specs:
            for w_idx in range(n_win):
                row = {
                    "sample_id": f"{pid}_{tgt_lbl}_{w_idx}",
                    "participant_id": pid,
                    "session_id": f"{pid}_{src_lbl}",
                    "dataset_name": "UTA-RLDD",
                    "source_label": src_lbl,
                    "target_label": tgt_lbl,
                    "target_id": tgt_id,
                    "window_start_ms": w_idx * 10_000,
                    "window_end_ms": (w_idx + 3) * 10_000,
                    "baseline_calibrated": (p_idx % 2 == 0),
                    "rule_classifier_state": rule_state,
                    "rule_classifier_confidence": 0.80,
                    "avg_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                    "left_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                    "right_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                    "relative_ear_to_baseline": (
                        float((ear_mu / 0.40) + rng.normal(0.0, 0.04))
                        if p_idx % 2 == 0
                        else float("nan")
                    ),
                    "perclos": float(np.clip(perclos_mu + rng.normal(0.0, 3.0), 0.0, 100.0)),
                    "blink_count": int(max(0, 4 + tgt_id * 2 + rng.integers(-1, 2))),
                    "blink_rate_per_min": float(8.0 + tgt_id * 4.0 + rng.normal(0.0, 1.0)),
                    "avg_blink_duration_ms": (
                        float(160.0 + tgt_id * 90.0 + rng.normal(0.0, 20.0))
                        if w_idx > 0
                        else float("nan")
                    ),
                    "prolonged_closure_count": int(tgt_id),
                    "max_eye_closure_duration_ms": float(180.0 + tgt_id * 500.0),
                    "avg_mar": float(max(0.0, mar_mu + rng.normal(0.0, 0.01))),
                    "relative_mar_to_baseline": float(mar_mu) if p_idx % 2 == 0 else float("nan"),
                    "possible_yawn_count": int(yawns),
                    "possible_yawn_rate_per_min": float(yawns * 2.0),
                    "relative_pitch_deg": float(pitch_mu + rng.normal(0.0, 1.5)) if p_idx % 2 == 0 else float("nan"),
                    "relative_yaw_deg": float(rng.normal(0.0, 2.0)) if p_idx % 2 == 0 else float("nan"),
                    "relative_roll_deg": float(rng.normal(0.0, 1.5)) if p_idx % 2 == 0 else float("nan"),
                    "head_nod_count": int(nods),
                    "active_head_down_ms": float(nods * 400.0),
                    "valid_observation_ms": 28_000.0,
                    "missing_face_percentage": float(rng.uniform(0.0, 8.0)),
                    "valid_measurement_count": 560.0,
                }
                rows.append(row)

    return pd.DataFrame(rows)


def test_dataset_manifest_validation_save_load_and_duplicates(tmp_path: Path) -> None:
    vid1 = _make_dummy_video(tmp_path / "p01" / "0.mp4")
    vid2 = _make_dummy_video(tmp_path / "p01" / "10.mp4")

    s1 = ManifestSample(
        sample_id="s1",
        participant_id="P01",
        session_id="P01_alert",
        video_path=vid1,
        start_timestamp_ms=0,
        end_timestamp_ms=60_000,
        label="0",
        dataset_name="UTA-RLDD",
        source_metadata={"lighting": "day"},
    )
    s2 = ManifestSample(
        sample_id="s2",
        participant_id="P01",
        session_id="P01_drowsy",
        video_path=vid2,
        label="Drowsy",
        dataset_name="UTA-RLDD",
    )
    assert s1.label == "Alert"
    assert s2.label == "Drowsy"

    manifest = DatasetManifest([s1, s2], verify_paths=True)
    csv_path = save_manifest_csv(manifest, tmp_path / "manifest.csv")
    loaded = load_manifest_csv(csv_path, verify_paths=True)
    assert len(loaded.samples) == 2
    assert loaded.participants == ("P01",)
    assert loaded.samples[0].source_metadata == {"lighting": "day"}

    # Missing participant_id rejected (never fabricated)
    with pytest.raises(ManifestValidationError, match="participant_id"):
        ManifestSample("s3", "", "sess", vid1, "Alert", "UTA-RLDD")

    # Missing video file rejected
    with pytest.raises(ManifestValidationError, match="Video file missing"):
        DatasetManifest([ManifestSample("s4", "P01", "sess", tmp_path / "missing.mp4", "Alert", "UTA-RLDD")])

    # Invalid label rejected
    with pytest.raises(ManifestValidationError, match="documented source label"):
        ManifestSample("s5", "P01", "sess", vid1, "POSSIBLE_SLEEP", "UTA-RLDD")

    # Invalid timestamp range rejected
    with pytest.raises(ManifestValidationError, match="end_timestamp_ms"):
        ManifestSample("s6", "P01", "sess", vid1, "Alert", "UTA-RLDD", start_timestamp_ms=5000, end_timestamp_ms=3000)

    # Duplicate sample_id rejected
    with pytest.raises(ManifestValidationError, match="Duplicate sample_id"):
        DatasetManifest([s1, s1], verify_paths=True)

    # Duplicate video + timestamp interval rejected
    dup_interval = ManifestSample("s1_dup", "P01", "P01_alert", vid1, "Alert", "UTA-RLDD", start_timestamp_ms=0, end_timestamp_ms=60_000)
    with pytest.raises(ManifestValidationError, match="Duplicate video/timestamp interval"):
        DatasetManifest([s1, dup_interval], verify_paths=True)

    # Corrupt CSV metadata rejected
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        f"sample_id,participant_id,session_id,video_path,start_timestamp_ms,end_timestamp_ms,label,dataset_name,source_metadata\n"
        f"x,P01,sess,{vid1},,,Alert,UTA-RLDD,{{bad json\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestValidationError, match="Invalid JSON"):
        load_manifest_csv(bad_csv, verify_paths=True)


def test_uta_rldd_directory_scanner_rejects_unlabeled_files(tmp_path: Path) -> None:
    _make_dummy_video(tmp_path / "P01" / "0.mp4")
    _make_dummy_video(tmp_path / "P01" / "5.mp4")
    _make_dummy_video(tmp_path / "P01" / "10.mp4")
    manifest = build_uta_rldd_manifest_from_dir(tmp_path, verify_paths=True)
    assert manifest.label_counts() == {"Alert": 1, "Low Vigilant": 1, "Drowsy": 1}

    _make_dummy_video(tmp_path / "P01" / "mystery_clip.mp4")
    with pytest.raises(ManifestValidationError, match="Could not determine documented UTA-RLDD label"):
        build_uta_rldd_manifest_from_dir(tmp_path, verify_paths=True)


def test_label_mapping_rules_and_safety_guards() -> None:
    assert map_to_target_label("UTA-RLDD", "0").target_label == "ALERT"
    assert map_to_target_label("UTA-RLDD", "5").target_label == "SLIGHTLY_DROWSY"
    assert map_to_target_label("UTA-RLDD", "10").target_label == "HIGHLY_DROWSY"

    meta = get_label_mapping_metadata("UTA-RLDD", "alertness_3class")
    assert meta["target_classes"] == ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"]
    assert meta["includes_possible_sleep"] is False

    # YawDD cannot be mapped into drowsiness targets
    with pytest.raises(LabelMappingError, match="must NOT be mapped to drowsiness"):
        map_to_target_label("YawDD", "Yawning", task_name="alertness_3class")

    assert map_to_target_label("YawDD", "Yawning", task_name="yawn_behavior").target_label == "YAWNING"
    assert map_to_target_label("YawDD", "Talking", task_name="yawn_behavior").target_label == "NO_YAWN"

    # Refusing silent mixing of different datasets
    with pytest.raises(LabelMappingError, match="incompatible label definitions"):
        validate_dataset_compatibility(["UTA-RLDD", "NTHU-DDD"])


def test_feature_builder_schema_missing_and_non_finite_handling(tmp_path: Path) -> None:
    vid = _make_dummy_video(tmp_path / "p01_alert.mp4")
    sample = ManifestSample("s1", "P01", "P01_alert", vid, "Alert", "UTA-RLDD")

    # 35 seconds of frames at 500ms step, with one NaN MAR and NO calibration baseline
    frames = []
    for t in range(0, 35_500, 500):
        mar = float("nan") if t == 5_000 else 0.02
        frames.append(
            FrameFeatures(
                timestamp_ms=t,
                face_detected=True,
                left_ear=0.38,
                right_ear=0.36,
                average_ear=0.37,
                mar=mar,
                pitch=-8.0,
                yaw=1.0,
                roll=0.5,
            )
        )

    # Without baseline: relative_* features must stay NaN (not faked as 0.0!)
    rows_uncal = extract_windows_from_frame_stream(sample, frames, baseline=None)
    assert len(rows_uncal) >= 1
    first = rows_uncal[0]
    for feat in FEATURE_NAMES:
        assert feat in first
    assert math.isnan(first["relative_ear_to_baseline"])
    assert math.isnan(first["relative_mar_to_baseline"])
    assert math.isnan(first["relative_pitch_deg"])
    assert math.isnan(first["avg_blink_duration_ms"])  # 0 blinks -> NaN, not 0.0ms
    assert first["baseline_calibrated"] is False
    assert first["rule_classifier_state"] == "ALERT"

    # With calibration baseline: relative_* features populate accurately
    base = _make_baseline()
    rows_cal = extract_windows_from_frame_stream(sample, frames, baseline=base)
    assert rows_cal[0]["relative_ear_to_baseline"] == pytest.approx(0.37 / 0.40, abs=1e-4)
    assert rows_cal[0]["relative_pitch_deg"] == pytest.approx(2.0, abs=1e-4)

    # Direct schema order check
    pipeline = TemporalAnalysisPipeline(baseline=base)
    for f in frames:
        res = pipeline.process(f)
    vec = build_feature_vector(res.window_summary, frames[-40:], pipeline=pipeline, baseline=base)
    assert vec.feature_names == FEATURE_NAMES
    arr = vec.to_ordered_array()
    assert arr.shape == (len(FEATURE_NAMES),)


def test_participant_disjoint_splitting_and_leakage_guards() -> None:
    df = _synthetic_feature_dataframe()
    split = create_train_test_split(df, group_col="participant_id", label_col="target_label", test_size=0.2, random_state=42)
    assert_disjoint_groups(split.train_df, split.test_df, group_col="participant_id")
    assert set(split.train_groups).isdisjoint(set(split.test_groups))
    assert set(split.train_class_distribution) == {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"}
    assert set(split.test_class_distribution) == {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"}

    folds, strategy = create_cv_splits(split.train_df, n_splits=4, random_state=42)
    assert "GroupKFold" in strategy
    for tr_idx, va_idx in folds:
        tr_p = set(split.train_df.iloc[tr_idx]["participant_id"])
        va_p = set(split.train_df.iloc[va_idx]["participant_id"])
        assert tr_p.isdisjoint(va_p)

    # Missing participant_id fails instead of falling back to random split
    df_missing = df.copy()
    df_missing.loc[0, "participant_id"] = ""
    with pytest.raises(DataSplitError, match="missing/blank"):
        create_train_test_split(df_missing)

    # Single participant cannot be split
    df_one = df[df["participant_id"] == "P01"].copy()
    with pytest.raises(DataSplitError, match="At least 2"):
        create_train_test_split(df_one)


def test_training_evaluation_artifact_management_and_reproducibility(tmp_path: Path) -> None:
    df = _synthetic_feature_dataframe()
    cfg = MLConfig(
        models_dir=tmp_path / "models_ml",
        outputs_dir=tmp_path / "outputs_ml",
        test_size=0.2,
        n_cv_splits=4,
        random_state=42,
    )

    exp1 = run_training_pipeline(df, ml_config=cfg, report_name="exp1")
    assert "logistic_regression" in exp1.trained_models
    assert "random_forest" in exp1.trained_models
    assert exp1.evaluation_report_path.exists()
    assert exp1.split_assignments_path.exists()
    assert has_saved_model("logistic_regression", models_dir=cfg.models_dir)
    assert has_saved_model("random_forest", models_dir=cfg.models_dir)

    # Class imbalance weighting configured on both models
    lr_bundle = load_model_bundle("logistic_regression", models_dir=cfg.models_dir)
    rf_bundle = load_model_bundle("random_forest", models_dir=cfg.models_dir)
    assert lr_bundle.model_metadata["class_weight"] == "balanced"
    assert rf_bundle.model_metadata["class_weight"] == "balanced_subsample"

    # Reproducibility with same random_state
    cfg2 = MLConfig(
        models_dir=tmp_path / "models_ml_2",
        outputs_dir=tmp_path / "outputs_ml_2",
        test_size=0.2,
        n_cv_splits=4,
        random_state=42,
    )
    exp2 = run_training_pipeline(df, ml_config=cfg2, report_name="exp2")
    assert exp1.trained_models["random_forest"].test_evaluation.macro_f1 == pytest.approx(
        exp2.trained_models["random_forest"].test_evaluation.macro_f1
    )

    # Overwrite protection: strictly worse metric cannot overwrite without force=True
    worse_bundle = ModelArtifactBundle(
        model_name="random_forest",
        estimator=rf_bundle.estimator,
        feature_schema_version="1.0",
        feature_names=FEATURE_NAMES,
        label_mapping=rf_bundle.label_mapping,
        model_metadata=rf_bundle.model_metadata,
        training_dataset_info=rf_bundle.training_dataset_info,
        evaluation_metrics={"macro_f1": 0.01},
    )
    with pytest.raises(ModelOverwriteBlockedError, match="higher macro_f1"):
        save_model_bundle(worse_bundle, models_dir=cfg.models_dir)

    # Schema mismatch detection when loading corrupted metadata
    meta_file = cfg.models_dir / "random_forest" / "metadata.json"
    bad_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    bad_meta["feature_names"] = list(reversed(FEATURE_NAMES))
    meta_file.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="Feature schema mismatch"):
        load_model_bundle("random_forest", models_dir=cfg.models_dir)


def test_ml_predictor_validation_insufficient_data_and_comparison(tmp_path: Path) -> None:
    df = _synthetic_feature_dataframe()
    # Test all-NaN optional calibration columns in training too (e.g. uncalibrated dataset)
    df_uncal = df.copy()
    for col in ("relative_ear_to_baseline", "relative_mar_to_baseline", "relative_pitch_deg", "relative_yaw_deg", "relative_roll_deg"):
        df_uncal[col] = float("nan")

    cfg = MLConfig(
        models_dir=tmp_path / "models_ml",
        outputs_dir=tmp_path / "outputs_ml",
        test_size=0.2,
        n_cv_splits=4,
        random_state=42,
    )
    exp = run_training_pipeline(df_uncal, ml_config=cfg)

    # Graceful fallback when model missing
    assert MLPredictor.try_from_saved_model("nonexistent", models_dir=cfg.models_dir) is None

    predictor = MLPredictor.from_saved_model("random_forest", models_dir=cfg.models_dir, ml_config=cfg)

    # Valid sufficient feature dict produces predicted label and probabilities
    sample_row = exp.split_result.test_df.iloc[0]
    feat_dict = {name: float(sample_row[name]) for name in FEATURE_NAMES}
    pred = predictor.predict_from_feature_dict(feat_dict)
    assert pred.sufficient_data is True
    assert pred.predicted_label in {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"}
    assert pred.probabilities is not None
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    # Single-frame / short observation (<10s) returns UNKNOWN cleanly
    short_dict = dict(feat_dict)
    short_dict["valid_observation_ms"] = 2_000.0
    short_dict["valid_measurement_count"] = 1.0
    short_pred = predictor.predict_from_feature_dict(short_dict)
    assert short_pred.sufficient_data is False
    assert short_pred.predicted_label == "UNKNOWN"
    assert short_pred.probabilities is None

    # Schema mismatch on missing feature raises FeatureSchemaError
    incomplete_dict = {k: v for k, v in feat_dict.items() if k != "perclos"}
    with pytest.raises(FeatureSchemaError, match="mismatch"):
        predictor.predict_from_feature_dict(incomplete_dict)

    # Rule vs ML comparison on held-out test set
    bundle = load_model_bundle("random_forest", models_dir=cfg.models_dir)
    comp = compare_rule_vs_ml(exp.split_result.test_df, bundle)
    assert comp.eligible_windows == len(exp.split_result.test_df)
    assert 0.0 <= comp.agreement_rate <= 1.0
    assert comp.ml_evaluation.macro_f1 >= 0.0
    assert comp.rule_evaluation.macro_f1 >= 0.0


def test_official_uta_rldd_fold_scanning_and_splitting(tmp_path: Path) -> None:
    # 1. Official Fold1..Fold3 layout with leading-zero participant IDs ("01", "02", ...)
    fold_root = tmp_path / "uta_rldd_folds"
    for fold_num, pids in ((1, ["01", "02"]), (2, ["03", "04"]), (3, ["05", "06"])):
        for pid in pids:
            for lbl in ("0.mov", "5.mp4", "10.mp4"):
                _make_dummy_video(fold_root / f"Fold{fold_num}" / pid / lbl)

    manifest = build_uta_rldd_manifest_from_dir(fold_root, verify_paths=True)
    assert len(manifest.samples) == 18
    assert manifest.participants == ("01", "02", "03", "04", "05", "06")
    assert all(s.fold_id is not None for s in manifest.samples)

    # Save & reload preserves fold_id and leading-zero participant IDs
    csv_path = save_manifest_csv(manifest, tmp_path / "fold_manifest.csv")
    reloaded = load_manifest_csv(csv_path, verify_paths=True)
    assert reloaded.participants == ("01", "02", "03", "04", "05", "06")
    assert reloaded.samples[0].fold_id == 1

    # 2. Reject genuinely invalid class/split directories while accepting numeric participant IDs 01..12
    class_sorted = tmp_path / "bad_class_layout"
    _make_dummy_video(class_sorted / "Alert" / "01.mp4")
    with pytest.raises(ManifestValidationError, match="looks like a class or split folder"):
        build_uta_rldd_manifest_from_dir(class_sorted, verify_paths=True)

    numeric_class_sorted = tmp_path / "bad_numeric_class_layout"
    for cls_dir in ("0", "5", "10"):
        _make_dummy_video(numeric_class_sorted / cls_dir / "01.mp4")
    with pytest.raises(ManifestValidationError, match="looks like a class or split folder"):
        build_uta_rldd_manifest_from_dir(numeric_class_sorted, verify_paths=True)

    nested_class_dir = tmp_path / "bad_nested_10"
    _make_dummy_video(nested_class_dir / "Fold1" / "10" / "01" / "0.mp4")
    with pytest.raises(ManifestValidationError, match="looks like a class or split folder"):
        build_uta_rldd_manifest_from_dir(nested_class_dir, verify_paths=True)

    # Regression test: official UTA-RLDD Fold1 layout with participants 01..12 (including 01, 09, 10, 12)
    fold1_root = tmp_path / "uta_rldd_fold1_12p"
    expected_pids = [f"{i:02d}" for i in range(1, 13)]
    for pid in expected_pids:
        _make_dummy_video(fold1_root / "Fold1" / pid / "0.mov")
        _make_dummy_video(fold1_root / "Fold1" / pid / "5.MOV")
        _make_dummy_video(fold1_root / "Fold1" / pid / "10.MOV")

    fold1_manifest = build_uta_rldd_manifest_from_dir(fold1_root, verify_paths=True)
    assert len(fold1_manifest.samples) == 36
    assert fold1_manifest.participants == tuple(expected_pids)
    for key_pid in ("01", "09", "10", "12"):
        assert key_pid in fold1_manifest.participants
        assert sum(1 for s in fold1_manifest.samples if s.participant_id == key_pid) == 3
    assert fold1_manifest.label_counts() == {"Alert": 12, "Low Vigilant": 12, "Drowsy": 12}

    # Preserves leading zeros ("01", "09") and string IDs ("10", "12") on CSV save/load
    fold1_csv = save_manifest_csv(fold1_manifest, tmp_path / "fold1_manifest.csv")
    reloaded_fold1 = load_manifest_csv(fold1_csv, verify_paths=True)
    assert reloaded_fold1.participants == tuple(expected_pids)
    assert all(isinstance(s.participant_id, str) for s in reloaded_fold1.samples)
    assert all(s.fold_id == 1 for s in reloaded_fold1.samples)

    # Single participant directory named "10" containing multiple class videos must also work
    solo_10_root = tmp_path / "solo_participant_10"
    _make_dummy_video(solo_10_root / "Fold1" / "10" / "0.mov")
    _make_dummy_video(solo_10_root / "Fold1" / "10" / "5.mov")
    _make_dummy_video(solo_10_root / "Fold1" / "10" / "10.MOV")
    solo_10_manifest = build_uta_rldd_manifest_from_dir(solo_10_root, verify_paths=True)
    assert solo_10_manifest.participants == ("10",)
    assert solo_10_manifest.label_counts() == {"Alert": 1, "Low Vigilant": 1, "Drowsy": 1}

    # 3. Official fold split & training integration + video-level aggregation
    df = _synthetic_feature_dataframe()
    fold_map = {f"P{i:02d}": ((i - 1) // 2) + 1 for i in range(1, 11)}
    df["fold_id"] = df["participant_id"].map(fold_map)
    assert has_official_folds(df) is True
    assert validate_official_folds(df) == [1, 2, 3, 4, 5]

    split = create_official_fold_split(df, test_fold=2)
    assert split.test_groups == ("P03", "P04")
    assert "OfficialDatasetFold(test_fold=2" in split.split_strategy
    assert_disjoint_groups(split.train_df, split.test_df)

    # Participant spanning 2 official folds must fail loudly
    bad_df = df.copy()
    bad_df.loc[0, "fold_id"] = 5
    with pytest.raises(DataSplitError, match="span multiple official folds"):
        validate_official_folds(bad_df)

    # Missing fold_id rows cannot invent folds
    nan_fold_df = df.copy()
    nan_fold_df.loc[0, "fold_id"] = float("nan")
    with pytest.raises(DataSplitError, match="refusing to invent"):
        validate_official_folds(nan_fold_df)

    cfg = MLConfig(
        models_dir=tmp_path / "models_official",
        outputs_dir=tmp_path / "outputs_official",
        n_cv_splits=4,
        random_state=42,
    )
    exp = run_training_pipeline(df, official_test_fold=1, ml_config=cfg, report_name="official_fold1")
    assert exp.split_result.test_groups == ("P01", "P02")
    rf_rec = exp.trained_models["random_forest"]
    assert rf_rec.video_level_evaluation is not None
    assert rf_rec.video_level_evaluation.model_name == "random_forest_video_aggregated"

    # Weak-label metadata explicitly recorded on extracted windows
    vid = _make_dummy_video(tmp_path / "weak_check.mp4")
    weak_sample = ManifestSample("ws1", "01", "01_0", vid, "Alert", "UTA-RLDD", fold_id=1)
    frames = [
        FrameFeatures(t, True, 0.37, 0.37, 0.37, 0.02, -8.0, 0.0, 0.0)
        for t in range(0, 32_000, 500)
    ]
    rows = extract_windows_from_frame_stream(weak_sample, frames)
    assert rows[0]["fold_id"] == 1
    assert rows[0]["label_granularity"] == "video_level_weak_label"


def _synthetic_face_landmarks() -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.50, y=0.50, z=0.0) for _ in range(478)]
    pts[1] = LandmarkPoint(x=0.50, y=0.52, z=-0.04)
    pts[152] = LandmarkPoint(x=0.50, y=0.72, z=0.01)
    dy = 0.012
    for idx, (px, py) in zip(
        RIGHT_EYE_EAR_INDICES,
        [(0.40, 0.42), (0.42, 0.42 - dy), (0.44, 0.42 - dy), (0.46, 0.42), (0.44, 0.42 + dy), (0.42, 0.42 + dy)],
    ):
        pts[idx] = LandmarkPoint(x=px, y=py, z=0.0)
    for idx, (px, py) in zip(
        LEFT_EYE_EAR_INDICES,
        [(0.54, 0.42), (0.56, 0.42 - dy), (0.58, 0.42 - dy), (0.60, 0.42), (0.58, 0.42 + dy), (0.56, 0.42 + dy)],
    ):
        pts[idx] = LandmarkPoint(x=px, y=py, z=0.0)
    pts[HEAD_POSE_LANDMARK_INDICES[2]] = LandmarkPoint(x=0.40, y=0.42, z=0.02)
    pts[HEAD_POSE_LANDMARK_INDICES[3]] = LandmarkPoint(x=0.60, y=0.42, z=0.02)
    pts[MOUTH_HORIZONTAL_INDICES[0]] = LandmarkPoint(x=0.44, y=0.60, z=0.02)
    pts[MOUTH_HORIZONTAL_INDICES[1]] = LandmarkPoint(x=0.56, y=0.60, z=0.02)
    for (up_idx, lo_idx), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        pts[up_idx] = LandmarkPoint(x=px, y=0.595, z=0.0)
        pts[lo_idx] = LandmarkPoint(x=px, y=0.605, z=0.0)
    return pts


def test_feature_extraction_checkpoint_resume_interrupt_and_duplicate_guards(tmp_path: Path) -> None:
    root = tmp_path / "fold1_synth"
    samples: list[ManifestSample] = []
    for pid, lbl in (("01", "0.mov"), ("09", "5.mp4"), ("10", "10.MOV")):
        vp = _make_dummy_video(root / "Fold1" / pid / lbl)
        samples.append(
            ManifestSample(
                sample_id=f"uta_rldd_{pid}_{Path(lbl).stem}",
                participant_id=pid,
                session_id=f"{pid}_{Path(lbl).stem}",
                video_path=vp,
                label=Path(lbl).stem,
                dataset_name="UTA-RLDD",
                fold_id=1,
            )
        )
    manifest = DatasetManifest(samples, verify_paths=True)

    video_calls: list[str] = []
    interrupt_on: set[str] = {"10.MOV"}
    landmarks = _synthetic_face_landmarks()

    class _MockVideo:
        def __init__(self, path: Path) -> None:
            self.path = path
            video_calls.append(path.name)

        def __enter__(self) -> _MockVideo:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def __iter__(self):
            bgr = np.zeros((120, 160, 3), dtype=np.uint8)
            rgb = bgr
            # 18s across 500ms ticks (window_ms=10_000, step_ms=5_000 => 2 windows/clip)
            for idx, ts in enumerate(range(0, 18_500, 500)):
                if self.path.name in interrupt_on and idx == 5:
                    raise KeyboardInterrupt()
                yield VideoFrame(
                    bgr_frame=bgr,
                    rgb_frame=rgb,
                    timestamp_ms=ts,
                    frame_index=idx,
                    width=160,
                    height=120,
                )

    class _MockLandmarker:
        def __init__(self, lm_cfg) -> None:
            # Verify unused MediaPipe graphs disabled by default in ML extraction
            assert lm_cfg.output_face_blendshapes is False
            assert lm_cfg.output_facial_transformation_matrixes is False

        def __enter__(self) -> _MockLandmarker:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def detect_video(self, _rgb: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
            return FaceLandmarkerOutput(
                timestamp_ms=timestamp_ms,
                face_detected=True,
                num_faces=1,
                faces=[DetectedFace(landmarks=landmarks, blendshapes={})],
            )

    out_csv = tmp_path / "processed" / "uta_rldd_features.csv"
    ckpt_dir = out_csv.with_suffix(".checkpoints")
    ml_cfg = MLConfig(window_duration_ms=10_000, window_step_ms=5_000, min_valid_observation_ms=4_000)

    # 1. Interrupted run: saves clips 01 & 09 incrementally, NEVER writes incomplete out_csv
    progress_events: list[ExtractionProgress] = []
    with pytest.raises(KeyboardInterrupt):
        extract_features_from_manifest(
            manifest=manifest,
            ml_config=ml_cfg,
            output_csv=out_csv,
            checkpoint_dir=ckpt_dir,
            resume=True,
            workers=2,  # also verifies safe clamping to 1 when custom factories injected
            progress_callback=progress_events.append,
            video_factory=_MockVideo,
            landmarker_factory=_MockLandmarker,
        )

    assert not out_csv.exists(), "Incomplete extraction must NOT write final output CSV"
    assert not out_csv.with_suffix(".metadata.json").exists()
    state_json = json.loads((ckpt_dir / "checkpoint_state.json").read_text(encoding="utf-8"))
    assert state_json["status"] == "interrupted"
    assert set(state_json["completed_samples"].keys()) == {"uta_rldd_01_0", "uta_rldd_09_5"}
    assert [e for e in progress_events if e.event_type == "clip_done"][0].participant_id == "01"

    # 2. Incompatible config change on resume raises clear error (refuses mixed windows)
    bad_cfg = MLConfig(window_duration_ms=15_000, window_step_ms=5_000, min_valid_observation_ms=4_000)
    with pytest.raises(ValueError, match="does not match the current manifest"):
        extract_features_from_manifest(
            manifest=manifest,
            ml_config=bad_cfg,
            output_csv=out_csv,
            checkpoint_dir=ckpt_dir,
            resume=True,
            video_factory=_MockVideo,
            landmarker_factory=_MockLandmarker,
        )

    # 3. Resume remaining clip ("10.MOV"): completed clips 01 & 09 MUST NOT be reprocessed
    video_calls.clear()
    interrupt_on.clear()
    resumed_events: list[ExtractionProgress] = []
    df, meta = extract_features_from_manifest(
        manifest=manifest,
        ml_config=ml_cfg,
        output_csv=out_csv,
        checkpoint_dir=ckpt_dir,
        resume=True,
        progress_callback=resumed_events.append,
        video_factory=_MockVideo,
        landmarker_factory=_MockLandmarker,
    )

    assert video_calls == ["10.MOV"]  # 01 and 09 skipped via verified checkpoint!
    assert any(e.event_type == "resume" and e.completed_clips == 2 for e in resumed_events)
    assert out_csv.is_file()
    assert meta["extraction_complete"] is True
    assert meta["completed_sample_count"] == 3
    assert len(df) == 6  # 2 windows per clip * 3 clips, zero duplicates
    assert sorted(df["participant_id"].unique().tolist()) == ["01", "09", "10"]
    assert df.duplicated(subset=["sample_id", "window_start_ms", "window_end_ms"]).sum() == 0
    assert not ckpt_dir.exists()  # cleaned up after successful completion

    # Reloaded CSV retains leading-zero string IDs & exact schema
    loaded_df = pd.read_csv(out_csv, dtype={"sample_id": str, "participant_id": str, "session_id": str})
    assert sorted(loaded_df["participant_id"].unique().tolist()) == ["01", "09", "10"]

    # 4. Failed video raises explicitly (never silently discarded) & preserves checkpoint
    class _FailingVideo(_MockVideo):
        def __iter__(self):
            if self.path.name == "10.MOV":
                raise OSError("Simulated decode failure")
            return super().__iter__()

    out_fail = tmp_path / "processed" / "fail_features.csv"
    with pytest.raises(RuntimeError, match="Feature extraction failed on sample_id='uta_rldd_10_10'"):
        extract_features_from_manifest(
            manifest=manifest,
            ml_config=ml_cfg,
            output_csv=out_fail,
            resume=False,
            video_factory=_FailingVideo,
            landmarker_factory=_MockLandmarker,
        )
    assert not out_fail.exists()
    fail_state = json.loads(
        (out_fail.with_suffix(".checkpoints") / "checkpoint_state.json").read_text(encoding="utf-8")
    )
    assert fail_state["status"] == "failed"
    assert "uta_rldd_10_10" in fail_state["failed_samples"]
    assert len(fail_state["completed_samples"]) == 2


def test_feature_extraction_multiprocessing_and_corrupt_part_recovery(tmp_path: Path) -> None:
    import cv2

    def _write_tiny_avi(path: Path, n_frames: int = 12, fps: float = 12.0) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
        assert writer.isOpened()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(n_frames):
            writer.write(frame)
        writer.release()
        return path

    v1 = _write_tiny_avi(tmp_path / "Fold1" / "01" / "0.avi")
    v2 = _write_tiny_avi(tmp_path / "Fold1" / "10" / "10.avi")
    manifest = DatasetManifest(
        [
            ManifestSample("uta_rldd_01_0", "01", "01_0", v1, "Alert", "UTA-RLDD", fold_id=1),
            ManifestSample("uta_rldd_10_10", "10", "10_10", v2, "Drowsy", "UTA-RLDD", fold_id=1),
        ],
        verify_paths=True,
    )

    out_csv = tmp_path / "processed" / "mp_features.csv"
    ckpt_dir = tmp_path / "processed" / "mp_features.checkpoints"
    ml_cfg = MLConfig(window_duration_ms=500, window_step_ms=250, min_valid_observation_ms=200)

    # First run with workers=2 & keep_checkpoints=True using real Windows spawn + MediaPipe
    df1, meta1 = extract_features_from_manifest(
        manifest=manifest,
        ml_config=ml_cfg,
        output_csv=out_csv,
        checkpoint_dir=ckpt_dir,
        workers=2,
        keep_checkpoints=True,
    )
    assert meta1["extraction_complete"] is True
    assert meta1["workers"] == 2
    assert meta1["mediapipe_blendshapes_enabled"] is False
    assert meta1["mediapipe_matrices_enabled"] is False
    assert len(df1) == 0  # blank synthetic frames -> 0 valid face windows, checkpoints recorded safely
    assert out_csv.is_file()

    # Corrupt one saved checkpoint part file, mark in_progress, and confirm resume recovers cleanly
    state_path = ckpt_dir / "checkpoint_state.json"
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    state_data["status"] = "interrupted"
    state_path.write_text(json.dumps(state_data), encoding="utf-8")

    part_files = sorted((ckpt_dir / "parts").glob("*.csv"))
    assert len(part_files) == 2
    part_files[0].write_text("bad,header\n1,2\n", encoding="utf-8")

    events: list[ExtractionProgress] = []
    df2, meta2 = extract_features_from_manifest(
        manifest=manifest,
        ml_config=ml_cfg,
        output_csv=out_csv,
        checkpoint_dir=ckpt_dir,
        resume=True,
        workers=2,
        progress_callback=events.append,
    )
    assert meta2["extraction_complete"] is True
    assert len(df2) == 0
    # Only the corrupted 1 part had to be re-extracted; the intact 1 part resumed cleanly!
    assert any(e.event_type == "resume" and e.completed_clips == 1 for e in events)
    assert sum(1 for e in events if e.event_type == "clip_done") == 1


def _synthetic_unbaseline_fold1_df(seed: int = 123) -> pd.DataFrame:
    """Create synthetic Fold1-like DataFrame with 12 participants, 36 sessions, and zero-blink NaNs."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    class_specs = [
        ("Alert", "ALERT", 0, 5, 0.36, 4.0, 0.02, "ALERT"),
        ("Low Vigilant", "SLIGHTLY_DROWSY", 1, 5, 0.29, 20.0, 0.11, "SLIGHTLY_DROWSY"),
        ("Drowsy", "HIGHLY_DROWSY", 2, 5, 0.22, 42.0, 0.24, "POSSIBLE_SLEEP"),
    ]
    for p_idx in range(1, 13):
        pid = f"{p_idx:02d}"
        for src_lbl, tgt_lbl, tgt_id, n_win, ear_mu, perclos_mu, mar_mu, rule_state in class_specs:
            src_code = {"Alert": "0", "Low Vigilant": "5", "Drowsy": "10"}[src_lbl]
            session_id = f"{pid}_{src_code}"
            for w_idx in range(n_win):
                # Explicitly exercise blink_count == 0 -> avg_blink_duration_ms == NaN
                has_blink = (w_idx % 2 == 1)
                blink_cnt = int(2 + tgt_id) if has_blink else 0
                blink_dur = float(150.0 + tgt_id * 70.0 + rng.normal(0.0, 10.0)) if has_blink else float("nan")
                rows.append(
                    {
                        "sample_id": f"uta_rldd_{session_id}",
                        "participant_id": pid,
                        "session_id": session_id,
                        "dataset_name": "UTA-RLDD",
                        "fold_id": 1,
                        "source_label": src_lbl,
                        "target_label": tgt_lbl,
                        "target_id": tgt_id,
                        "label_granularity": "video_level",
                        "window_start_ms": w_idx * 30_000,
                        "window_end_ms": (w_idx + 1) * 30_000,
                        "baseline_calibrated": False,
                        "rule_classifier_state": rule_state,
                        "rule_classifier_confidence": 0.75,
                        "avg_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                        "left_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                        "right_ear": float(ear_mu + rng.normal(0.0, 0.015)),
                        "relative_ear_to_baseline": float("nan"),
                        "perclos": float(np.clip(perclos_mu + rng.normal(0.0, 4.0), 0.0, 100.0)),
                        "blink_count": blink_cnt,
                        "blink_rate_per_min": float(blink_cnt * 2.0),
                        "avg_blink_duration_ms": blink_dur,
                        "prolonged_closure_count": int(tgt_id),
                        "max_eye_closure_duration_ms": float(140.0 + tgt_id * 450.0),
                        "avg_mar": float(max(0.0, mar_mu + rng.normal(0.0, 0.015))),
                        "relative_mar_to_baseline": float("nan"),
                        "possible_yawn_count": int(tgt_id // 2),
                        "possible_yawn_rate_per_min": float(tgt_id),
                        "relative_pitch_deg": float("nan"),
                        "relative_yaw_deg": float("nan"),
                        "relative_roll_deg": float("nan"),
                        "head_nod_count": int(tgt_id),
                        "active_head_down_ms": float(tgt_id * 600.0),
                        "valid_observation_ms": 28_000.0,
                        "missing_face_percentage": 5.0,
                        "valid_measurement_count": 300.0,
                    }
                )
    return pd.DataFrame(rows)


def test_unbaseline_preprocessing_selection_zero_blink_and_leakage_guards() -> None:
    assert len(UNBASELINE_EXCLUDED_FEATURES) == 5
    assert len(CORE_TEMPORAL_FEATURE_NAMES) == 17
    assert CORE_TEMPORAL_FEATURE_NAMES in APPROVED_FEATURE_SCHEMAS
    assert set(CORE_TEMPORAL_FEATURE_NAMES).isdisjoint(set(UNBASELINE_EXCLUDED_FEATURES))
    assert set(CORE_TEMPORAL_FEATURE_NAMES).isdisjoint(set(METADATA_COLUMNS))
    assert APPROVED_TARGET_MAPPING == {"ALERT": 0, "SLIGHTLY_DROWSY": 1, "HIGHLY_DROWSY": 2}

    df = _synthetic_unbaseline_fold1_df()
    prepared = prepare_unbaseline_dataset(df)

    # Exact 17 columns selected, zero metadata columns, zero remaining NaNs/Infs
    assert tuple(prepared.X.columns) == CORE_TEMPORAL_FEATURE_NAMES
    assert set(prepared.X.columns).isdisjoint(set(METADATA_COLUMNS))
    assert prepared.preprocessing_summary["selected_feature_count"] == 17
    assert prepared.preprocessing_summary["remaining_nan_count_total"] == 0
    assert prepared.preprocessing_summary["remaining_inf_count_total"] == 0
    assert prepared.preprocessing_summary["avg_blink_duration_ms_filled_zero_count"] > 0

    # Zero-blink windows filled with 0.0 while non-zero blink windows retain original values
    zero_blink_mask = df["blink_count"] == 0
    assert (prepared.X.loc[zero_blink_mask, "avg_blink_duration_ms"] == 0.0).all()
    nonzero_mask = ~zero_blink_mask
    assert np.allclose(
        prepared.X.loc[nonzero_mask, "avg_blink_duration_ms"].to_numpy(),
        df.loc[nonzero_mask, "avg_blink_duration_ms"].to_numpy(),
    )

    # ZeroBlinkDurationImputer handles DataFrame and ndarray deterministically without mutating input
    orig_df_copy = df.loc[:, list(CORE_TEMPORAL_FEATURE_NAMES)].copy()
    imputer = ZeroBlinkDurationImputer(feature_names=CORE_TEMPORAL_FEATURE_NAMES)
    transformed_arr = imputer.fit_transform(orig_df_copy)
    assert orig_df_copy.loc[zero_blink_mask, "avg_blink_duration_ms"].isna().all()
    assert np.all(np.isfinite(transformed_arr))

    # Reject NaN avg_blink_duration_ms when blink_count > 0
    bad_blink_df = df.copy()
    first_nonzero_idx = int(np.flatnonzero(nonzero_mask)[0])
    bad_blink_df.loc[first_nonzero_idx, "avg_blink_duration_ms"] = float("nan")
    with pytest.raises(ValueError, match="blink_count > 0"):
        prepare_unbaseline_dataset(bad_blink_df)

    # Reject metadata column leakage
    with pytest.raises(ValueError, match="Data leakage blocked"):
        prepare_unbaseline_dataset(df, feature_names=("participant_id", "avg_ear"))

    # Reject corrupted target_id / target_label mapping
    bad_lbl_df = df.copy()
    bad_lbl_df.loc[0, "target_id"] = 2
    with pytest.raises(ValueError, match="Label mapping mismatch"):
        prepare_unbaseline_dataset(bad_lbl_df)

    # Reject Inf inputs cleanly
    inf_df = df.copy()
    inf_df.loc[0, "avg_ear"] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        prepare_unbaseline_dataset(inf_df)


def test_grouped_cv_training_oof_predictions_and_session_video_aggregation(tmp_path: Path) -> None:
    df = _synthetic_unbaseline_fold1_df(seed=99)
    cfg = MLConfig(
        models_dir=tmp_path / "models_ml",
        outputs_dir=tmp_path / "outputs_ml",
        n_cv_splits=5,
        random_state=42,
    )

    res = run_grouped_cv_training(
        features_df=df,
        dataset_name="UTA-RLDD",
        task_name="alertness_3class",
        dataset_version="synthetic_fold1",
        n_splits=5,
        ml_config=cfg,
        report_prefix="test_fold1_cv",
    )

    assert res.cv_metadata["participant_leakage_verified_zero"] is True
    assert res.cv_metadata["all_classes_in_all_val_folds_verified"] is True
    assert res.cv_metadata["official_5fold_protocol_used"] is False
    assert len(res.cv_metadata["folds"]) == 5

    # Every validation fold must be participant-disjoint and include all 3 classes
    seen_parts: list[str] = []
    for f in res.cv_metadata["folds"]:
        assert set(f["train_participants"]).isdisjoint(set(f["val_participants"]))
        assert all(f["val_class_distribution"][c] > 0 for c in ("ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"))
        seen_parts.extend(f["val_participants"])
    assert len(seen_parts) == 12
    assert len(set(seen_parts)) == 12

    # Verify OOF CSV covers 100% of windows and video OOF CSV covers all 36 sessions
    assert res.oof_predictions_path.is_file()
    assert res.video_oof_predictions_path.is_file()
    assert res.split_assignments_path.is_file()
    assert res.evaluation_report_path.is_file()
    assert res.comparison_report_path.is_file()

    oof_df = pd.read_csv(res.oof_predictions_path, dtype={"participant_id": str, "session_id": str})
    vid_df = pd.read_csv(res.video_oof_predictions_path, dtype={"participant_id": str, "session_id": str})
    assert len(oof_df) == len(df)
    assert len(vid_df) == 36
    assert set(oof_df["cv_fold"].unique()) == {1, 2, 3, 4, 5}

    for model_name in ("logistic_regression", "random_forest"):
        rec = res.trained_models[model_name]
        assert rec.window_oof_evaluation.macro_precision >= 0.0
        assert rec.window_oof_evaluation.macro_recall >= 0.0
        assert rec.video_oof_evaluation.macro_precision >= 0.0
        assert rec.video_oof_evaluation.macro_recall >= 0.0
        assert res.confusion_matrix_paths[f"{model_name}_oof_window"].is_file()
        assert res.confusion_matrix_paths[f"{model_name}_oof_video"].is_file()

        # Reload 17-feature model bundle and verify MLPredictor accepts 22-feature build_feature_vector output
        bundle = load_model_bundle(model_name, models_dir=cfg.models_dir)
        assert bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES
        predictor = MLPredictor.from_saved_model(model_name, models_dir=cfg.models_dir, ml_config=cfg)

        sample_dict_22 = {name: float(df.iloc[0][name]) for name in FEATURE_NAMES}
        # df.iloc[0] has blink_count == 0, avg_blink_duration_ms == NaN, and all relative_* == NaN
        pred = predictor.predict_from_feature_dict(sample_dict_22)
        assert pred.sufficient_data is True
        assert pred.predicted_label in {"ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"}
        assert pred.probabilities is not None
        assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    # Verify session_id aggregation catches inconsistent ground-truth labels cleanly
    inconsistent_oof = oof_df.copy()
    first_session = inconsistent_oof.loc[0, "session_id"]
    same_session_rows = inconsistent_oof.index[inconsistent_oof["session_id"] == first_session].tolist()
    inconsistent_oof.loc[same_session_rows[1], "target_label"] = (
        "HIGHLY_DROWSY" if inconsistent_oof.loc[same_session_rows[0], "target_label"] != "HIGHLY_DROWSY" else "ALERT"
    )
    with pytest.raises(ValueError, match="inconsistent"):
        evaluate_oof_video_aggregation(
            model_name="bad",
            oof_df=inconsistent_oof,
            target_names=("ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"),
            pred_col="logistic_regression_oof_pred",
            video_col="session_id",
        )

    # Verify DataSplitError when participants < n_splits
    too_few_parts_df = df[df["participant_id"].isin(["01", "02", "03"])].copy()
    with pytest.raises(DataSplitError, match="Cannot perform"):
        run_grouped_cv_training(too_few_parts_df, n_splits=5, ml_config=cfg)


def test_zero_blink_duration_imputer_legacy_unpickle_and_clone() -> None:
    import joblib
    import pickle
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    # Construct an imputer state matching legacy V1 artifacts serialized before blink_rate_col existed
    legacy_imputer = ZeroBlinkDurationImputer.__new__(ZeroBlinkDurationImputer)
    legacy_state = {
        "feature_names": CORE_TEMPORAL_FEATURE_NAMES,
        "blink_count_col": "blink_count",
        "blink_duration_col": "avg_blink_duration_ms",
        "zero_value": 0.0,
    }
    legacy_imputer.__setstate__(legacy_state)

    params = legacy_imputer.get_params()
    assert params["blink_rate_col"] == "blink_rate_per_min"
    assert params["blink_count_col"] == "blink_count"

    cloned = clone(legacy_imputer)
    assert cloned.get_params()["blink_rate_col"] == "blink_rate_per_min"

    # Also test raw pickle state missing blink_rate_col inside a Pipeline
    class _LegacyPicklerProxy:
        pass

    sample_df = pd.DataFrame(
        [
            {
                **{name: 0.25 for name in CORE_TEMPORAL_FEATURE_NAMES},
                "blink_count": 0.0,
                "blink_rate_per_min": 0.0,
                "avg_blink_duration_ms": float("nan"),
            },
            {
                **{name: 0.25 for name in CORE_TEMPORAL_FEATURE_NAMES},
                "blink_count": 3.0,
                "blink_rate_per_min": 6.0,
                "avg_blink_duration_ms": 185.0,
            },
        ]
    )
    transformed = legacy_imputer.transform(sample_df)
    dur_idx = CORE_TEMPORAL_FEATURE_NAMES.index("avg_blink_duration_ms")
    assert transformed[0, dur_idx] == pytest.approx(0.0)
    assert transformed[1, dur_idx] == pytest.approx(185.0)

    # Round-trip pickle preserving attribute set and verify legacy model artifacts on disk if present
    roundtripped = pickle.loads(pickle.dumps(legacy_imputer))
    assert roundtripped.get_params()["blink_rate_col"] == "blink_rate_per_min"

    for model_name in ("logistic_regression", "random_forest"):
        model_path = PROJECT_ROOT / "models" / "ml" / model_name / "model.joblib"
        if model_path.is_file():
            loaded_pipe: Pipeline = joblib.load(model_path)
            step = loaded_pipe.named_steps["zero_blink_imputer"]
            assert step.get_params()["blink_rate_col"] == "blink_rate_per_min"
            cloned_pipe = clone(loaded_pipe)
            assert cloned_pipe is not loaded_pipe
            preds = loaded_pipe.predict(sample_df)
            assert len(preds) == 2


def test_ml_predictor_single_pass_predict_proba_and_reordered_classes() -> None:
    class _SpyProbEstimator:
        classes_ = np.array(["HIGHLY_DROWSY", "ALERT", "SLIGHTLY_DROWSY"])

        def __init__(self, proba_row: list[float]) -> None:
            self._proba_row = proba_row
            self.predict_calls = 0
            self.proba_calls = 0

        def predict(self, _x: pd.DataFrame) -> np.ndarray:
            self.predict_calls += 1
            raise AssertionError("predict() must not be called when predict_proba is available")

        def predict_proba(self, _x: pd.DataFrame) -> np.ndarray:
            self.proba_calls += 1
            return np.array([self._proba_row], dtype=float)

    class _PredictOnlyEstimator:
        def __init__(self, label: str = "SLIGHTLY_DROWSY") -> None:
            self._label = label
            self.predict_calls = 0

        def predict(self, _x: pd.DataFrame) -> np.ndarray:
            self.predict_calls += 1
            return np.array([self._label])

    def _make_bundle(estimator: object, name: str = "spy") -> ModelArtifactBundle:
        return ModelArtifactBundle(
            model_name=name,
            estimator=estimator,
            feature_schema_version="1.0",
            feature_names=CORE_TEMPORAL_FEATURE_NAMES,
            label_mapping={
                "target_classes": ["ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY"],
            },
            model_metadata={},
            training_dataset_info={},
            evaluation_metrics={},
            artifact_dir=PROJECT_ROOT / "models" / "ml",
        )

    valid_features = {name: 0.25 for name in CORE_TEMPORAL_FEATURE_NAMES}
    valid_features["blink_count"] = 2.0
    valid_features["avg_blink_duration_ms"] = 180.0
    valid_features["valid_observation_ms"] = 25_000.0
    valid_features["valid_measurement_count"] = 300.0

    # Reordered classes: [HIGHLY_DROWSY=0.10, ALERT=0.25, SLIGHTLY_DROWSY=0.65]
    spy_est = _SpyProbEstimator([0.10, 0.25, 0.65])
    pred = MLPredictor(_make_bundle(spy_est)).predict_from_feature_dict(valid_features)
    assert spy_est.proba_calls == 1
    assert spy_est.predict_calls == 0
    assert pred.sufficient_data is True
    assert pred.predicted_label == "SLIGHTLY_DROWSY"
    assert pred.max_probability == pytest.approx(0.65)
    assert pred.probabilities == {
        "HIGHLY_DROWSY": 0.10,
        "ALERT": 0.25,
        "SLIGHTLY_DROWSY": 0.65,
    }

    # Tied probabilities resolve identically to sklearn classes_[argmax] (first max in classes_)
    tie_est = _SpyProbEstimator([0.45, 0.45, 0.10])
    tie_pred = MLPredictor(_make_bundle(tie_est)).predict_from_feature_dict(valid_features)
    assert tie_pred.predicted_label == "HIGHLY_DROWSY"
    assert tie_pred.max_probability == pytest.approx(0.45)

    # Non-finite probability output returns safe UNKNOWN degradation
    nan_est = _SpyProbEstimator([0.50, float("nan"), 0.50])
    nan_pred = MLPredictor(_make_bundle(nan_est)).predict_from_feature_dict(valid_features)
    assert nan_pred.sufficient_data is False
    assert nan_pred.predicted_label == "UNKNOWN"
    assert nan_pred.probabilities is None
    assert nan_pred.max_probability is None

    # Fallback estimator without predict_proba uses predict()
    fallback_est = _PredictOnlyEstimator("ALERT")
    fb_pred = MLPredictor(_make_bundle(fallback_est)).predict_from_feature_dict(valid_features)
    assert fallback_est.predict_calls == 1
    assert fb_pred.sufficient_data is True
    assert fb_pred.predicted_label == "ALERT"
    assert fb_pred.probabilities is None
    assert fb_pred.max_probability is None


def test_split_loader_supports_held_out_and_cv_folds_and_rejects_invalid_schemas(
    tmp_path: Path,
) -> None:
    # 1. Held-out split schema
    held_out_path = tmp_path / "held_out.json"
    held_out_path.write_text(
        json.dumps(
            {
                "group_col": "participant_id",
                "train_groups": ["P01", "P02"],
                "test_groups": ["P03", "P04"],
            }
        ),
        encoding="utf-8",
    )
    resolved_ho = load_split_assignments(held_out_path)
    assert isinstance(resolved_ho, ResolvedSplitGroups)
    assert resolved_ho.split_format == "held_out_split"
    assert resolved_ho.test_groups == ("P03", "P04")
    assert resolved_ho.train_groups == ("P01", "P02")
    assert resolved_ho.fold_index is None

    with pytest.raises(DataSplitError, match="--fold is only supported"):
        load_split_assignments(held_out_path, fold_index=1)

    # 2. CV fold assignment schema (synthetic + real Fold1 file)
    cv_path = tmp_path / "cv_folds.json"
    cv_path.write_text(
        json.dumps(
            {
                "n_splits": 2,
                "group_col": "participant_id",
                "folds": [
                    {
                        "fold_index": 1,
                        "train_participants": ["P03", "P04"],
                        "val_participants": ["P01", "P02"],
                    },
                    {
                        "fold_index": 2,
                        "train_participants": ["P01", "P02"],
                        "val_participants": ["P03", "P04"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    resolved_cv_all = load_split_assignments(cv_path)
    assert resolved_cv_all.split_format == "cv_folds"
    assert resolved_cv_all.fold_index is None
    assert resolved_cv_all.n_folds == 2
    assert resolved_cv_all.test_groups == ("P01", "P02", "P03", "P04")

    resolved_cv_f1 = load_split_assignments(cv_path, fold_index=1)
    assert resolved_cv_f1.fold_index == 1
    assert resolved_cv_f1.test_groups == ("P01", "P02")
    assert resolved_cv_f1.train_groups == ("P03", "P04")

    real_cv = PROJECT_ROOT / "outputs" / "ml" / "fold1_cv_split_assignments.json"
    if real_cv.is_file():
        real_all = load_split_assignments(real_cv)
        assert real_all.n_folds == 5
        assert len(real_all.test_groups) == 12
        real_f1 = load_split_assignments(real_cv, fold_index=1)
        assert real_f1.test_groups == ("04", "06", "11")

    # 3. Invalid schema cases must fail explicitly without random fallback
    with pytest.raises(DataSplitError, match="not found"):
        load_split_assignments(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(DataSplitError, match="Invalid JSON syntax"):
        load_split_assignments(bad_json)

    for bad_payload in (
        {},
        {"test_groups": [], "group_col": "participant_id"},
        {"test_groups": ["P01"], "train_groups": ["P01"]},
        {"folds": [], "group_col": "participant_id"},
        {"folds": [{"fold_index": 1, "val_participants": ["P01"], "train_participants": ["P01"]}]},
        {"folds": [{"fold_index": 1, "val_participants": ["P01"]}, {"fold_index": 1, "val_participants": ["P02"]}]},
        {"folds": [{"fold_index": 1, "val_participants": ["P01"]}], "test_groups": ["P02"]},
    ):
        with pytest.raises(DataSplitError):
            resolve_split_evaluation_groups(bad_payload)

    with pytest.raises(DataSplitError, match="not found"):
        load_split_assignments(cv_path, fold_index=99)


def test_evaluate_and_compare_clis_with_cv_and_heldout_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys

    df = _synthetic_feature_dataframe(seed=31)
    features_csv = tmp_path / "features.csv"
    df.to_csv(features_csv, index=False)

    cfg = MLConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "train_outputs",
    )
    train_res = run_training_pipeline(df, dataset_version="cli_test", ml_config=cfg)

    held_out_json = train_res.split_assignments_path
    cv_split_json = tmp_path / "cv_split.json"
    cv_split_json.write_text(
        json.dumps(
            {
                "n_splits": 2,
                "group_col": "participant_id",
                "folds": [
                    {
                        "fold_index": 1,
                        "train_participants": ["P01", "P02", "P03", "P04", "P05"],
                        "val_participants": ["P06", "P07", "P08", "P09", "P10"],
                    },
                    {
                        "fold_index": 2,
                        "train_participants": ["P06", "P07", "P08", "P09", "P10"],
                        "val_participants": ["P01", "P02", "P03", "P04", "P05"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    invalid_split_json = tmp_path / "invalid_split.json"
    invalid_split_json.write_text(json.dumps({"unexpected_key": [1, 2, 3]}), encoding="utf-8")

    def _load_script(name: str):
        script_path = PROJECT_ROOT / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"test_script_{name}", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    eval_mod = _load_script("evaluate_ml")
    comp_mod = _load_script("compare_classifiers")
    cli_outputs = tmp_path / "cli_outputs"
    monkeypatch.setattr(eval_mod, "ML_MODELS_DIR", cfg.models_dir)
    monkeypatch.setattr(eval_mod, "ML_OUTPUTS_DIR", cli_outputs)
    monkeypatch.setattr(comp_mod, "ML_MODELS_DIR", cfg.models_dir)
    monkeypatch.setattr(comp_mod, "ML_OUTPUTS_DIR", cli_outputs)

    # Held-out format
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ml.py",
            "--model-name",
            "random_forest",
            "--features-csv",
            str(features_csv),
            "--split-json",
            str(held_out_json),
            "--report-name",
            "eval_heldout",
        ],
    )
    assert eval_mod.main() == 0
    assert (cli_outputs / "eval_heldout.json").is_file()

    # CV folds format with explicit --fold
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ml.py",
            "--model-name",
            "random_forest",
            "--features-csv",
            str(features_csv),
            "--split-json",
            str(cv_split_json),
            "--fold",
            "1",
            "--report-name",
            "eval_cv_fold1",
        ],
    )
    assert eval_mod.main() == 0
    ev_payload = json.loads((cli_outputs / "eval_cv_fold1.json").read_text(encoding="utf-8"))
    assert ev_payload["split_metadata"]["split_format"] == "cv_folds"
    assert ev_payload["split_metadata"]["fold_index"] == 1

    # compare_classifiers on CV folds format (all folds)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_classifiers.py",
            "--model-name",
            "random_forest",
            "--features-csv",
            str(features_csv),
            "--split-json",
            str(cv_split_json),
            "--output-name",
            "comp_cv.json",
        ],
    )
    assert comp_mod.main() == 0
    assert (cli_outputs / "comp_cv.json").is_file()

    # Invalid split JSON fails cleanly without inventing a fallback split or output
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ml.py",
            "--model-name",
            "random_forest",
            "--features-csv",
            str(features_csv),
            "--split-json",
            str(invalid_split_json),
            "--report-name",
            "should_not_exist",
        ],
    )
    assert eval_mod.main() == 1
    assert not (cli_outputs / "should_not_exist.json").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_classifiers.py",
            "--model-name",
            "random_forest",
            "--features-csv",
            str(features_csv),
            "--split-json",
            str(invalid_split_json),
            "--output-name",
            "comp_should_not_exist.json",
        ],
    )
    assert comp_mod.main() == 1
    assert not (cli_outputs / "comp_should_not_exist.json").exists()


def test_video_aggregation_majority_vote_tie_handling() -> None:
    target_names = ("ALERT", "SLIGHTLY_DROWSY", "HIGHLY_DROWSY")
    # Video A: 2 ALERT vs 2 HIGHLY_DROWSY votes (tied majority vote -> target_names order selects ALERT),
    # while mean_prob favors HIGHLY_DROWSY (0.60 vs 0.30).
    # Video B: 2 SLIGHTLY_DROWSY vs 2 HIGHLY_DROWSY votes (tied majority vote -> selects SLIGHTLY_DROWSY),
    # while mean_prob favors HIGHLY_DROWSY (0.55 vs 0.35).
    oof_df = pd.DataFrame(
        [
            {
                "session_id": "vid_A",
                "participant_id": "P01",
                "target_label": "HIGHLY_DROWSY",
                "pred": "ALERT",
                "p_alert": 0.55,
                "p_slightly": 0.10,
                "p_highly": 0.35,
            },
            {
                "session_id": "vid_A",
                "participant_id": "P01",
                "target_label": "HIGHLY_DROWSY",
                "pred": "ALERT",
                "p_alert": 0.45,
                "p_slightly": 0.10,
                "p_highly": 0.45,
            },
            {
                "session_id": "vid_A",
                "participant_id": "P01",
                "target_label": "HIGHLY_DROWSY",
                "pred": "HIGHLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.10,
                "p_highly": 0.80,
            },
            {
                "session_id": "vid_A",
                "participant_id": "P01",
                "target_label": "HIGHLY_DROWSY",
                "pred": "HIGHLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.10,
                "p_highly": 0.80,
            },
            {
                "session_id": "vid_B",
                "participant_id": "P02",
                "target_label": "HIGHLY_DROWSY",
                "pred": "SLIGHTLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.55,
                "p_highly": 0.35,
            },
            {
                "session_id": "vid_B",
                "participant_id": "P02",
                "target_label": "HIGHLY_DROWSY",
                "pred": "SLIGHTLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.45,
                "p_highly": 0.45,
            },
            {
                "session_id": "vid_B",
                "participant_id": "P02",
                "target_label": "HIGHLY_DROWSY",
                "pred": "HIGHLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.20,
                "p_highly": 0.70,
            },
            {
                "session_id": "vid_B",
                "participant_id": "P02",
                "target_label": "HIGHLY_DROWSY",
                "pred": "HIGHLY_DROWSY",
                "p_alert": 0.10,
                "p_slightly": 0.20,
                "p_highly": 0.70,
            },
            {
                "session_id": "vid_C",
                "participant_id": "P03",
                "target_label": "ALERT",
                "pred": "ALERT",
                "p_alert": 0.80,
                "p_slightly": 0.10,
                "p_highly": 0.10,
            },
            {
                "session_id": "vid_D",
                "participant_id": "P04",
                "target_label": "SLIGHTLY_DROWSY",
                "pred": "SLIGHTLY_DROWSY",
                "p_alert": 0.15,
                "p_slightly": 0.75,
                "p_highly": 0.10,
            },
        ]
    )

    primary_ev, majority_ev, vid_df = evaluate_oof_video_aggregation(
        model_name="tie_test",
        oof_df=oof_df,
        target_names=target_names,
        prob_cols_by_class={
            "ALERT": "p_alert",
            "SLIGHTLY_DROWSY": "p_slightly",
            "HIGHLY_DROWSY": "p_highly",
        },
        pred_col="pred",
        video_col="session_id",
    )

    assert majority_ev is not None
    assert list(vid_df["pred_mean_prob"]) == [
        "HIGHLY_DROWSY",
        "HIGHLY_DROWSY",
        "ALERT",
        "SLIGHTLY_DROWSY",
    ]
    assert primary_ev.accuracy == pytest.approx(1.0)
    # Current majority-vote rule deterministically picks earliest tie candidate in target_names order
    assert list(vid_df["pred_majority_vote"]) == [
        "ALERT",
        "SLIGHTLY_DROWSY",
        "ALERT",
        "SLIGHTLY_DROWSY",
    ]
    assert majority_ev.accuracy == pytest.approx(0.5)





