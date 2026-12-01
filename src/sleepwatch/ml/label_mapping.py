"""Explicit, documented dataset label validation and mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LabelMappingError(ValueError):
    """Raised when a label is unknown, incompatible with a task, or invalid."""


@dataclass(frozen=True)
class LabelMappingResult:
    """Result of mapping a raw dataset label into a supervised ML target class."""

    dataset_name: str
    task_name: str
    original_label: str
    canonical_source_label: str
    target_label: str
    target_id: int
    is_merged: bool
    notes: str


# Documented source label aliases -> canonical source label per dataset
_DATASET_SOURCE_ALIASES: dict[str, dict[str, str]] = {
    "UTA-RLDD": {
        "0": "Alert",
        "alert": "Alert",
        "0_alert": "Alert",
        "5": "Low Vigilant",
        "low vigilant": "Low Vigilant",
        "low_vigilant": "Low Vigilant",
        "low vigilance": "Low Vigilant",
        "low_vigilance": "Low Vigilant",
        "5_low_vigilant": "Low Vigilant",
        "10": "Drowsy",
        "drowsy": "Drowsy",
        "10_drowsy": "Drowsy",
    },
    "YawDD": {
        "normal": "Normal",
        "normal driving": "Normal",
        "talking": "Talking",
        "singing": "Talking",
        "yawning": "Yawning",
        "yawn": "Yawning",
        "no-yawn": "No-Yawn",
        "no_yawn": "No-Yawn",
    },
    "NTHU-DDD": {
        "nonsleepy": "Nonsleepy",
        "alert": "Nonsleepy",
        "sleepy": "Sleepy",
        "drowsy": "Sleepy",
    },
}

# Explicit supervised mappings per (dataset_name, task_name)
_TASK_MAPPINGS: dict[tuple[str, str], dict[str, tuple[str, int, bool, str]]] = {
    ("UTA-RLDD", "alertness_3class"): {
        "Alert": ("ALERT", 0, False, "Direct 1:1 mapping from UTA-RLDD class 0 (Alert)."),
        "Low Vigilant": (
            "SLIGHTLY_DROWSY",
            1,
            False,
            "Direct 1:1 mapping from UTA-RLDD class 5 (Low Vigilant).",
        ),
        "Drowsy": (
            "HIGHLY_DROWSY",
            2,
            False,
            "Direct 1:1 mapping from UTA-RLDD class 10 (Drowsy). Does NOT include POSSIBLE_SLEEP.",
        ),
    },
    ("YawDD", "yawn_behavior"): {
        "Normal": ("NO_YAWN", 0, True, "Merged Normal with Talking under binary NO_YAWN."),
        "Talking": ("NO_YAWN", 0, True, "Merged Talking/Singing with Normal under NO_YAWN."),
        "No-Yawn": ("NO_YAWN", 0, False, "Direct binary YawDD+ No-Yawn label."),
        "Yawning": ("YAWNING", 1, False, "Direct Yawning label (NOT a drowsiness label)."),
    },
    ("NTHU-DDD", "binary_drowsiness"): {
        "Nonsleepy": ("ALERT", 0, False, "Direct mapping from NTHU-DDD nonsleepy."),
        "Sleepy": ("DROWSY", 1, False, "Direct mapping from NTHU-DDD sleepy."),
    },
}

_DATASET_NAME_ALIASES: dict[str, str] = {
    "uta-rldd": "UTA-RLDD",
    "utarldd": "UTA-RLDD",
    "uta_rldd": "UTA-RLDD",
    "yawdd": "YawDD",
    "yawdd+": "YawDD",
    "nthu-ddd": "NTHU-DDD",
    "nthuddd": "NTHU-DDD",
    "nthu_ddd": "NTHU-DDD",
}


def normalize_dataset_name(dataset_name: str) -> str:
    """Return canonical documented dataset name or raise LabelMappingError."""
    if not dataset_name or not str(dataset_name).strip():
        raise LabelMappingError("dataset_name cannot be empty.")
    key = str(dataset_name).strip().lower()
    if key not in _DATASET_NAME_ALIASES:
        supported = sorted(set(_DATASET_NAME_ALIASES.values()))
        raise LabelMappingError(
            f"Unsupported dataset_name {dataset_name!r}. Supported datasets: {supported}."
        )
    return _DATASET_NAME_ALIASES[key]


def get_documented_source_labels(dataset_name: str) -> tuple[str, ...]:
    """Return unique canonical source labels documented for ``dataset_name``."""
    canonical_ds = normalize_dataset_name(dataset_name)
    unique_labels = dict.fromkeys(_DATASET_SOURCE_ALIASES[canonical_ds].values())
    return tuple(unique_labels.keys())


def validate_source_label(dataset_name: str, raw_label: str) -> str:
    """Validate ``raw_label`` against ``dataset_name``'s documented labels.

    Returns the canonical source label name while preserving source semantics.
    """
    canonical_ds = normalize_dataset_name(dataset_name)
    if raw_label is None or not str(raw_label).strip():
        raise LabelMappingError(f"Empty label for dataset {canonical_ds}.")
    lookup_key = str(raw_label).strip().lower()
    aliases = _DATASET_SOURCE_ALIASES[canonical_ds]
    if lookup_key not in aliases:
        raise LabelMappingError(
            f"Label {raw_label!r} is not a documented source label for {canonical_ds}. "
            f"Allowed canonical source labels: {get_documented_source_labels(canonical_ds)}."
        )
    return aliases[lookup_key]


def map_to_target_label(
    dataset_name: str,
    raw_label: str,
    task_name: str = "alertness_3class",
) -> LabelMappingResult:
    """Map a documented source label into an explicit ML target class.

    Explicitly prevents treating YawDD yawning labels as drowsiness classes and
    never invents a ``POSSIBLE_SLEEP`` training label when absent in the dataset.
    """
    canonical_ds = normalize_dataset_name(dataset_name)
    canonical_src = validate_source_label(canonical_ds, raw_label)

    if canonical_ds == "YawDD" and task_name != "yawn_behavior":
        raise LabelMappingError(
            "YawDD provides mouth-behavior labels (Normal/Talking/Yawning) and must NOT be "
            f"mapped to drowsiness task {task_name!r}. Use task_name='yawn_behavior' instead."
        )

    mapping_key = (canonical_ds, task_name)
    if mapping_key not in _TASK_MAPPINGS:
        available_tasks = [t for (ds, t) in _TASK_MAPPINGS if ds == canonical_ds]
        raise LabelMappingError(
            f"No explicit mapping defined for dataset={canonical_ds!r}, task={task_name!r}. "
            f"Available tasks for {canonical_ds}: {available_tasks}."
        )

    target_label, target_id, is_merged, notes = _TASK_MAPPINGS[mapping_key][canonical_src]
    return LabelMappingResult(
        dataset_name=canonical_ds,
        task_name=task_name,
        original_label=str(raw_label).strip(),
        canonical_source_label=canonical_src,
        target_label=target_label,
        target_id=target_id,
        is_merged=is_merged,
        notes=notes,
    )


def validate_dataset_compatibility(
    dataset_names: list[str] | tuple[str, ...],
    task_name: str = "alertness_3class",
) -> None:
    """Prevent mixing incompatible datasets under one training run without justification."""
    canonical = sorted({normalize_dataset_name(name) for name in dataset_names})
    if not canonical:
        raise LabelMappingError("At least one dataset_name is required.")
    for ds in canonical:
        if (ds, task_name) not in _TASK_MAPPINGS:
            raise LabelMappingError(
                f"Dataset {ds!r} does not support task {task_name!r}; "
                "cannot mix datasets with incompatible label definitions."
            )
    if len(canonical) > 1:
        raise LabelMappingError(
            f"Refusing to silently mix multiple datasets ({canonical}) in one baseline run; "
            "train on one primary dataset and evaluate others cross-dataset."
        )


def get_label_mapping_metadata(
    dataset_name: str,
    task_name: str = "alertness_3class",
) -> dict[str, Any]:
    """Return serializable metadata describing the target classes and source mappings."""
    canonical_ds = normalize_dataset_name(dataset_name)
    mapping_key = (canonical_ds, task_name)
    if mapping_key not in _TASK_MAPPINGS:
        raise LabelMappingError(f"Unsupported mapping: dataset={canonical_ds!r}, task={task_name!r}.")

    raw_map = _TASK_MAPPINGS[mapping_key]
    id_to_target: dict[int, str] = {}
    source_to_target: dict[str, str] = {}
    merged_classes: dict[str, list[str]] = {}

    for src_label, (tgt_label, tgt_id, is_merged, _notes) in raw_map.items():
        id_to_target[tgt_id] = tgt_label
        source_to_target[src_label] = tgt_label
        if is_merged:
            merged_classes.setdefault(tgt_label, []).append(src_label)

    ordered_targets = [id_to_target[idx] for idx in sorted(id_to_target)]
    return {
        "dataset_name": canonical_ds,
        "task_name": task_name,
        "target_classes": ordered_targets,
        "class_to_id": {label: idx for idx, label in enumerate(ordered_targets)},
        "source_to_target": source_to_target,
        "merged_source_classes": merged_classes,
        "includes_possible_sleep": False,
        "notes": (
            "POSSIBLE_SLEEP is intentionally excluded from supervised ML labels because "
            "supported datasets do not provide verified sleep ground truth."
        ),
    }
