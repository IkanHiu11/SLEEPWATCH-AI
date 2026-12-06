"""Experimental ML inference interface preserving the Phase 3 rule path."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import pandas as pd

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import ML_MODELS_DIR, MLConfig
from sleepwatch.features import FrameFeatures
from sleepwatch.ml.feature_builder import (
    BASELINE_DEPENDENT_FEATURES_V2_1,
    CORE_TEMPORAL_FEATURE_NAMES,
    CORE_TEMPORAL_FEATURE_NAMES_V2,
    CORE_TEMPORAL_FEATURE_NAMES_V2_1,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V2_1,
    FEATURE_SCHEMAS_BY_VERSION,
    FEATURE_SCHEMA_V2_1,
    FeatureSchemaError,
    FeatureVectorResult,
    build_feature_vector,
    validate_feature_schema,
)
from sleepwatch.ml.model_manager import (
    ModelArtifactBundle,
    ModelArtifactError,
    load_model_bundle,
)
from sleepwatch.temporal import TemporalAnalysisPipeline, WindowSummary

EXPERIMENTAL_NOTICE = (
    "Experimental ML output: class probabilities reflect learned training-dataset scores, "
    "not calibrated certainty or medical diagnosis."
)


@dataclass(frozen=True)
class MLPredictionResult:
    """Structured experimental prediction returned by MLPredictor."""

    model_name: str
    predicted_label: str
    probabilities: dict[str, float] | None
    max_probability: float | None
    sufficient_data: bool
    reason: str
    feature_schema_version: str
    experimental_notice: str = EXPERIMENTAL_NOTICE


class MLPredictor:
    """Experimental window-level ML predictor that validates schema and data sufficiency."""

    def __init__(
        self,
        bundle: ModelArtifactBundle,
        min_valid_observation_ms: int = 10_000,
        window_duration_ms: int = 30_000,
    ) -> None:
        valid_for_version = FEATURE_SCHEMAS_BY_VERSION.get(bundle.feature_schema_version, ())
        if tuple(bundle.feature_names) not in valid_for_version:
            raise FeatureSchemaError(
                f"Model feature schema {tuple(bundle.feature_names)} does not match any approved "
                f"schema for version {bundle.feature_schema_version!r}."
            )
        self.bundle = bundle
        self.min_valid_observation_ms = int(min_valid_observation_ms)
        self.window_duration_ms = int(window_duration_ms)

    @classmethod
    def from_saved_model(
        cls,
        model_name: str = "random_forest",
        models_dir: Path = ML_MODELS_DIR,
        ml_config: MLConfig | None = None,
    ) -> MLPredictor:
        """Load a validated ModelArtifactBundle and initialize an MLPredictor."""
        cfg = ml_config or MLConfig()
        bundle = load_model_bundle(
            model_name=model_name,
            models_dir=models_dir,
            expected_feature_names=None,
            expected_schema_version=cfg.feature_schema_version,
        )
        return cls(
            bundle=bundle,
            min_valid_observation_ms=cfg.min_valid_observation_ms,
            window_duration_ms=cfg.window_duration_ms,
        )

    @classmethod
    def try_from_saved_model(
        cls,
        model_name: str = "random_forest",
        models_dir: Path = ML_MODELS_DIR,
        ml_config: MLConfig | None = None,
    ) -> MLPredictor | None:
        """Return an MLPredictor if valid artifacts exist, or None so Phase 3 rules still run."""
        try:
            return cls.from_saved_model(
                model_name=model_name,
                models_dir=models_dir,
                ml_config=ml_config,
            )
        except ModelArtifactError:
            return None

    def _check_sufficiency(self, values: dict[str, float]) -> str | None:
        """Ensure predictions are not made from single frames, empty windows, or missing core signals."""
        avg_ear = values.get("avg_ear", float("nan"))

        if "valid_observation_ms" in self.bundle.feature_names:
            valid_obs = values.get("valid_observation_ms", float("nan"))
            if not math.isfinite(valid_obs) or valid_obs < self.min_valid_observation_ms:
                obs_s = 0.0 if not math.isfinite(valid_obs) else valid_obs / 1000.0
                req_s = self.min_valid_observation_ms / 1000.0
                return f"Insufficient observation window ({obs_s:.1f}s < {req_s:.1f}s required)."
            if "valid_measurement_count" in self.bundle.feature_names:
                valid_count = values.get("valid_measurement_count", float("nan"))
                if not math.isfinite(valid_count) or valid_count < 2:
                    return "Cannot predict ML state from a single frame or empty window."
        elif "measurement_coverage_ratio" in self.bundle.feature_names:
            coverage = values.get("measurement_coverage_ratio", float("nan"))
            min_cov = min(1.0, self.min_valid_observation_ms / float(max(1, self.window_duration_ms)))
            if not math.isfinite(coverage) or coverage <= 0.0:
                return "No valid facial observations in window."
            if coverage < min_cov:
                return (
                    f"Insufficient observation coverage ({coverage:.1%} < {min_cov:.1%} required)."
                )

        if not math.isfinite(avg_ear):
            return "Core eye features (avg_ear) are unavailable."

        if "perclos" in self.bundle.feature_names:
            perclos = values.get("perclos", float("nan"))
            if not math.isfinite(perclos):
                if self.bundle.feature_schema_version == FEATURE_SCHEMA_V2_1:
                    return (
                        "Personal-baseline-dependent features (perclos) are unavailable; "
                        "neutral calibration is required for calibrated V2.1 models."
                    )
                return "Core eye features (PERCLOS / avg_ear) are unavailable."
            if self.bundle.feature_schema_version == FEATURE_SCHEMA_V2_1:
                missing_baseline = [
                    name
                    for name in self.bundle.feature_names
                    if name in BASELINE_DEPENDENT_FEATURES_V2_1
                    and name != "avg_blink_duration_ms"
                    and not math.isfinite(values.get(name, float("nan")))
                ]
                if missing_baseline:
                    return (
                        "Personal-baseline-dependent features are unavailable for calibrated V2.1 model: "
                        f"{', '.join(missing_baseline)}."
                    )
                missing_indep = [
                    name
                    for name in CORE_TEMPORAL_FEATURE_NAMES_V2_1
                    if not math.isfinite(values.get(name, float("nan")))
                ]
                if missing_indep:
                    return (
                        "Calibration-independent V2.1 window signals are unavailable: "
                        f"{', '.join(missing_indep)}."
                    )
        elif tuple(self.bundle.feature_names) == CORE_TEMPORAL_FEATURE_NAMES_V2_1:
            missing_indep = [
                name
                for name in CORE_TEMPORAL_FEATURE_NAMES_V2_1
                if not math.isfinite(values.get(name, float("nan")))
            ]
            if missing_indep:
                return (
                    "Calibration-independent V2.1 window signals are unavailable: "
                    f"{', '.join(missing_indep)}."
                )

        return None

    def predict_from_feature_dict(self, feature_values: dict[str, float]) -> MLPredictionResult:
        """Validate schema & sufficiency on a feature dict and return MLPredictionResult."""
        provided_keys = set(feature_values.keys())
        if (
            self.bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES
            and provided_keys == set(FEATURE_NAMES)
        ):
            # Project v1.0 22-feature vectors onto the v1.0 17-feature core subset.
            selected_input = {name: feature_values[name] for name in self.bundle.feature_names}
        elif (
            self.bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES_V2
            and provided_keys == set(FEATURE_NAMES_V2)
        ):
            # Project v2.0 19-feature vectors onto the v2.0 14-feature core subset.
            selected_input = {name: feature_values[name] for name in self.bundle.feature_names}
        elif (
            self.bundle.feature_names == CORE_TEMPORAL_FEATURE_NAMES_V2_1
            and provided_keys == set(FEATURE_NAMES_V2_1)
        ):
            # Project v2.1 26-feature vectors onto the v2.1 13 calibration-independent features.
            selected_input = {name: feature_values[name] for name in self.bundle.feature_names}
        else:
            validate_feature_schema(
                list(feature_values.keys()),
                expected_names=self.bundle.feature_names,
                require_exact_order=False,
            )
            selected_input = feature_values
        ordered = {name: float(selected_input[name]) for name in self.bundle.feature_names}

        insufficient_reason = self._check_sufficiency(ordered)
        if insufficient_reason is not None:
            return MLPredictionResult(
                model_name=self.bundle.model_name,
                predicted_label="UNKNOWN",
                probabilities=None,
                max_probability=None,
                sufficient_data=False,
                reason=insufficient_reason,
                feature_schema_version=self.bundle.feature_schema_version,
            )

        input_df = pd.DataFrame([ordered], columns=list(self.bundle.feature_names))
        estimator = self.bundle.estimator

        probs_dict: dict[str, float] | None = None
        max_prob: float | None = None
        if (
            hasattr(estimator, "predict_proba")
            and callable(estimator.predict_proba)
            and hasattr(estimator, "classes_")
        ):
            proba_rows = estimator.predict_proba(input_df)
            classes = [str(c) for c in estimator.classes_]
            if len(proba_rows) == 0:
                return MLPredictionResult(
                    model_name=self.bundle.model_name,
                    predicted_label="UNKNOWN",
                    probabilities=None,
                    max_probability=None,
                    sufficient_data=False,
                    reason="Model returned empty probability output.",
                    feature_schema_version=self.bundle.feature_schema_version,
                )
            raw_probs = proba_rows[0]
            float_probs = [float(p) for p in raw_probs]
            if (
                not classes
                or len(float_probs) != len(classes)
                or any((p != p) or abs(p) == float("inf") for p in float_probs)
            ):
                return MLPredictionResult(
                    model_name=self.bundle.model_name,
                    predicted_label="UNKNOWN",
                    probabilities=None,
                    max_probability=None,
                    sufficient_data=False,
                    reason="Model returned invalid or non-finite class probabilities.",
                    feature_schema_version=self.bundle.feature_schema_version,
                )
            best_idx = max(range(len(float_probs)), key=float_probs.__getitem__)
            predicted = classes[best_idx]
            probs_dict = dict(zip(classes, float_probs))
            max_prob = float_probs[best_idx]
        else:
            predicted = str(estimator.predict(input_df)[0])

        return MLPredictionResult(
            model_name=self.bundle.model_name,
            predicted_label=predicted,
            probabilities=probs_dict,
            max_probability=max_prob,
            sufficient_data=True,
            reason=f"Predicted using {len(self.bundle.feature_names)} temporal window features.",
            feature_schema_version=self.bundle.feature_schema_version,
        )

    def predict_from_window(
        self,
        summary: WindowSummary,
        frame_history: list[FrameFeatures],
        pipeline: TemporalAnalysisPipeline | None = None,
        baseline: CalibrationBaseline | None = None,
    ) -> MLPredictionResult:
        """Build canonical feature vector from Phase 2/3 outputs and predict."""
        vec: FeatureVectorResult = build_feature_vector(
            summary=summary,
            frame_history=frame_history,
            pipeline=pipeline,
            baseline=baseline,
            schema_version=self.bundle.feature_schema_version,
        )
        return self.predict_from_feature_dict(vec.values)
