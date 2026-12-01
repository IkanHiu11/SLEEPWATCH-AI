"""Model artifact saving, loading, schema validation, and overwrite protection."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib

from sleepwatch.config import ML_MODELS_DIR
from sleepwatch.ml.feature_builder import FEATURE_SCHEMAS_BY_VERSION


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing, corrupt, or schema-incompatible."""


class ModelOverwriteBlockedError(ModelArtifactError):
    """Raised when saving would overwrite a better existing model without force=True."""


@dataclass(frozen=True)
class ModelArtifactBundle:
    """Validated ML estimator paired with feature schema, labels, and metrics."""

    model_name: str
    estimator: Any
    feature_schema_version: str
    feature_names: tuple[str, ...]
    label_mapping: dict[str, Any]
    model_metadata: dict[str, Any]
    training_dataset_info: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    artifact_dir: Path | None = None


def _artifact_paths(base_dir: Path, model_name: str) -> tuple[Path, Path, Path]:
    model_dir = base_dir / model_name
    return model_dir, model_dir / "model.joblib", model_dir / "metadata.json"


def has_saved_model(model_name: str, models_dir: Path = ML_MODELS_DIR) -> bool:
    """Return True if both model binary and metadata JSON exist for ``model_name``."""
    _dir, joblib_path, meta_path = _artifact_paths(Path(models_dir), model_name)
    return joblib_path.is_file() and meta_path.is_file()


def save_model_bundle(
    bundle: ModelArtifactBundle,
    models_dir: Path = ML_MODELS_DIR,
    comparison_metric: str = "macro_f1",
    overwrite_only_if_better: bool = True,
    force: bool = False,
) -> Path:
    """Persist estimator and validated metadata under ``models/ml/<model_name>/``.

    Refuses to overwrite an existing model with a strictly higher ``comparison_metric``
    unless ``force=True`` is explicitly passed.
    """
    if not bundle.model_name or not bundle.model_name.strip():
        raise ModelArtifactError("model_name cannot be empty.")
    valid_for_version = FEATURE_SCHEMAS_BY_VERSION.get(bundle.feature_schema_version, ())
    if tuple(bundle.feature_names) not in valid_for_version:
        raise ModelArtifactError(
            f"Cannot save model bundle whose feature_names do not match an approved schema "
            f"for version {bundle.feature_schema_version!r}."
        )

    base_dir = Path(models_dir)
    model_dir, joblib_path, meta_path = _artifact_paths(base_dir, bundle.model_name)

    if meta_path.exists() and overwrite_only_if_better and not force:
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_metrics = existing_meta.get("evaluation_metrics", {})
            existing_score = existing_metrics.get(comparison_metric)
            new_score = bundle.evaluation_metrics.get(comparison_metric)
            if (
                existing_score is not None
                and new_score is not None
                and float(new_score) < float(existing_score)
            ):
                raise ModelOverwriteBlockedError(
                    f"Existing model '{bundle.model_name}' has higher {comparison_metric} "
                    f"({float(existing_score):.4f} > {float(new_score):.4f}). "
                    "Pass force=True to overwrite explicitly."
                )
        except json.JSONDecodeError:
            pass

    model_dir.mkdir(parents=True, exist_ok=True)
    metadata_payload = {
        "model_name": bundle.model_name,
        "feature_schema_version": bundle.feature_schema_version,
        "feature_names": list(bundle.feature_names),
        "label_mapping": bundle.label_mapping,
        "model_metadata": bundle.model_metadata,
        "training_dataset_info": bundle.training_dataset_info,
        "evaluation_metrics": bundle.evaluation_metrics,
    }

    joblib.dump(bundle.estimator, joblib_path)
    meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return model_dir


def load_model_bundle(
    model_name: str,
    models_dir: Path = ML_MODELS_DIR,
    expected_feature_names: tuple[str, ...] | None = None,
    expected_schema_version: str | tuple[str, ...] | None = "1.0",
) -> ModelArtifactBundle:
    """Load and validate a saved ML model bundle, raising ModelArtifactError on mismatch."""
    model_dir, joblib_path, meta_path = _artifact_paths(Path(models_dir), model_name)
    if not joblib_path.is_file() or not meta_path.is_file():
        raise ModelArtifactError(
            f"ML model artifacts for '{model_name}' not found under {model_dir}. "
            "Phase 3 rule-based classification remains available."
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelArtifactError(f"Corrupt metadata JSON at {meta_path}: {exc}") from exc

    required_keys = {
        "model_name",
        "feature_schema_version",
        "feature_names",
        "label_mapping",
        "model_metadata",
        "training_dataset_info",
        "evaluation_metrics",
    }
    missing = required_keys - set(metadata.keys())
    if missing:
        raise ModelArtifactError(
            f"Model metadata {meta_path} is missing required fields: {sorted(missing)}."
        )

    artifact_version = str(metadata["feature_schema_version"])
    if artifact_version not in FEATURE_SCHEMAS_BY_VERSION:
        raise ModelArtifactError(
            f"Unsupported artifact feature schema version {artifact_version!r}; "
            f"known versions: {sorted(FEATURE_SCHEMAS_BY_VERSION)}."
        )

    if expected_schema_version is not None:
        allowed_versions = (
            (expected_schema_version,)
            if isinstance(expected_schema_version, str)
            else tuple(expected_schema_version)
        )
        if artifact_version not in allowed_versions:
            raise ModelArtifactError(
                f"Feature schema version mismatch: expected {expected_schema_version!r}, "
                f"found {artifact_version!r}."
            )

    loaded_features = tuple(metadata["feature_names"])
    valid_schemas = (
        (tuple(expected_feature_names),)
        if expected_feature_names is not None
        else FEATURE_SCHEMAS_BY_VERSION[artifact_version]
    )
    if loaded_features not in valid_schemas:
        raise ModelArtifactError(
            f"Feature schema mismatch for '{model_name}' (schema v{artifact_version}).\n"
            f"Approved: {valid_schemas}\n"
            f"Artifact: {loaded_features}"
        )

    try:
        estimator = joblib.load(joblib_path)
    except Exception as exc:
        raise ModelArtifactError(f"Could not load estimator from {joblib_path}: {exc}") from exc

    if not hasattr(estimator, "predict"):
        raise ModelArtifactError(f"Loaded object from {joblib_path} is not a valid estimator.")

    return ModelArtifactBundle(
        model_name=str(metadata["model_name"]),
        estimator=estimator,
        feature_schema_version=str(metadata["feature_schema_version"]),
        feature_names=loaded_features,
        label_mapping=dict(metadata["label_mapping"]),
        model_metadata=dict(metadata["model_metadata"]),
        training_dataset_info=dict(metadata["training_dataset_info"]),
        evaluation_metrics=dict(metadata["evaluation_metrics"]),
        artifact_dir=model_dir,
    )
