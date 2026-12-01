"""Validated dataset manifest management for SLEEPWATCH AI ML pipelines."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from sleepwatch.ml.label_mapping import (
    LabelMappingError,
    normalize_dataset_name,
    validate_source_label,
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "participant_id",
    "session_id",
    "video_path",
    "start_timestamp_ms",
    "end_timestamp_ms",
    "label",
    "dataset_name",
    "fold_id",
    "source_metadata",
)

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "participant_id",
    "session_id",
    "video_path",
    "start_timestamp_ms",
    "end_timestamp_ms",
    "label",
    "dataset_name",
    "source_metadata",
)

_UNCONDITIONAL_NON_PARTICIPANT_DIR_NAMES: frozenset[str] = frozenset(
    {
        "alert",
        "low_vigilant",
        "low vigilant",
        "low_vigilance",
        "low vigilance",
        "drowsy",
        "0",
        "train",
        "test",
        "val",
        "validation",
        "raw",
        "videos",
        "normal",
        "talking",
        "yawning",
    }
)

# UTA-RLDD uses numeric class codes ("0", "5", "10") while also numbering participants
# "01".."60" (where "10" collides with class code 10). Only treat "5"/"10" as class
# directories when sibling/content context indicates a class layout rather than a participant.
_AMBIGUOUS_NUMERIC_CLASS_DIR_NAMES: frozenset[str] = frozenset({"5", "10"})
_NUMERIC_CLASS_DIR_NAMES: frozenset[str] = frozenset({"0", "5", "10"})

_FOLD_DIR_PATTERN = re.compile(r"^fold[_\-\s]*(\d+)$", re.IGNORECASE)

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
)


class ManifestValidationError(ValueError):
    """Raised when a dataset manifest row or file violates validation rules."""


@dataclass(frozen=True)
class ManifestSample:
    """Single labeled video or clip interval entry in a dataset manifest."""

    sample_id: str
    participant_id: str
    session_id: str
    video_path: Path
    label: str
    dataset_name: str
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    fold_id: int | None = None
    source_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for req_name in ("sample_id", "participant_id", "session_id", "label", "dataset_name"):
            val = getattr(self, req_name)
            if val is None or not str(val).strip():
                raise ManifestValidationError(
                    f"Manifest field '{req_name}' is required and cannot be empty "
                    "(never fabricate missing participant or session identifiers)."
                )

        object.__setattr__(self, "sample_id", str(self.sample_id).strip())
        object.__setattr__(self, "participant_id", str(self.participant_id).strip())
        object.__setattr__(self, "session_id", str(self.session_id).strip())
        object.__setattr__(self, "video_path", Path(self.video_path))

        if not str(self.video_path).strip():
            raise ManifestValidationError("Manifest field 'video_path' cannot be empty.")

        try:
            canonical_ds = normalize_dataset_name(self.dataset_name)
            canonical_label = validate_source_label(canonical_ds, self.label)
        except LabelMappingError as exc:
            raise ManifestValidationError(str(exc)) from exc

        object.__setattr__(self, "dataset_name", canonical_ds)
        object.__setattr__(self, "label", canonical_label)

        if self.start_timestamp_ms is not None and self.start_timestamp_ms < 0:
            raise ManifestValidationError(
                f"start_timestamp_ms must be >= 0, got {self.start_timestamp_ms}."
            )
        if self.end_timestamp_ms is not None:
            if self.end_timestamp_ms <= 0:
                raise ManifestValidationError(
                    f"end_timestamp_ms must be > 0, got {self.end_timestamp_ms}."
                )
            if (
                self.start_timestamp_ms is not None
                and self.end_timestamp_ms <= self.start_timestamp_ms
            ):
                raise ManifestValidationError(
                    f"end_timestamp_ms ({self.end_timestamp_ms}) must exceed "
                    f"start_timestamp_ms ({self.start_timestamp_ms})."
                )

        if self.fold_id is not None:
            if isinstance(self.fold_id, bool) or self.fold_id < 1:
                raise ManifestValidationError(
                    f"fold_id must be a positive integer when provided, got {self.fold_id!r}."
                )

        if not isinstance(self.source_metadata, dict):
            raise ManifestValidationError("source_metadata must be a dictionary.")

    def validate_video_exists(self) -> None:
        """Raise ManifestValidationError if ``video_path`` does not exist on disk."""
        if not self.video_path.exists() or not self.video_path.is_file():
            raise ManifestValidationError(
                f"Video file missing for sample_id={self.sample_id!r}: {self.video_path}"
            )


class DatasetManifest:
    """Validated collection of ManifestSample records without duplicate clips."""

    def __init__(
        self,
        samples: list[ManifestSample] | tuple[ManifestSample, ...],
        verify_paths: bool = True,
    ) -> None:
        if not samples:
            raise ManifestValidationError("DatasetManifest cannot be empty.")

        seen_ids: set[str] = set()
        seen_intervals: set[tuple[str, int | None, int | None]] = set()
        validated: list[ManifestSample] = []

        for sample in samples:
            if verify_paths:
                sample.validate_video_exists()

            if sample.sample_id in seen_ids:
                raise ManifestValidationError(
                    f"Duplicate sample_id detected in manifest: {sample.sample_id!r}."
                )
            seen_ids.add(sample.sample_id)

            interval_key = (
                str(sample.video_path.resolve()) if verify_paths else str(sample.video_path),
                sample.start_timestamp_ms,
                sample.end_timestamp_ms,
            )
            if interval_key in seen_intervals:
                raise ManifestValidationError(
                    f"Duplicate video/timestamp interval detected for {sample.video_path} "
                    f"[{sample.start_timestamp_ms}, {sample.end_timestamp_ms}]."
                )
            seen_intervals.add(interval_key)
            validated.append(sample)

        self.samples: tuple[ManifestSample, ...] = tuple(validated)

    @property
    def participants(self) -> tuple[str, ...]:
        """Return sorted unique participant IDs in this manifest."""
        return tuple(sorted({s.participant_id for s in self.samples}))

    @property
    def datasets(self) -> tuple[str, ...]:
        """Return sorted unique dataset names in this manifest."""
        return tuple(sorted({s.dataset_name for s in self.samples}))

    def label_counts(self) -> dict[str, int]:
        """Return counts per canonical source label."""
        counts: dict[str, int] = {}
        for s in self.samples:
            counts[s.label] = counts.get(s.label, 0) + 1
        return counts


def save_manifest_csv(manifest: DatasetManifest, path: str | Path) -> Path:
    """Write a validated DatasetManifest to a UTF-8 CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for s in manifest.samples:
            writer.writerow(
                {
                    "sample_id": s.sample_id,
                    "participant_id": s.participant_id,
                    "session_id": s.session_id,
                    "video_path": str(s.video_path),
                    "start_timestamp_ms": "" if s.start_timestamp_ms is None else s.start_timestamp_ms,
                    "end_timestamp_ms": "" if s.end_timestamp_ms is None else s.end_timestamp_ms,
                    "label": s.label,
                    "dataset_name": s.dataset_name,
                    "fold_id": "" if s.fold_id is None else s.fold_id,
                    "source_metadata": json.dumps(s.source_metadata, sort_keys=True),
                }
            )
    return target


def _parse_optional_int(raw: str | None, field_name: str) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ManifestValidationError(f"Invalid integer for {field_name}: {raw!r}.") from exc


def load_manifest_csv(path: str | Path, verify_paths: bool = True) -> DatasetManifest:
    """Load and validate a DatasetManifest CSV file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Manifest file not found: {source}")

    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ManifestValidationError(f"Manifest CSV is empty: {source}")
        missing_cols = set(REQUIRED_MANIFEST_COLUMNS) - set(reader.fieldnames)
        if missing_cols:
            raise ManifestValidationError(
                f"Manifest CSV is missing required columns: {sorted(missing_cols)}."
            )

        samples: list[ManifestSample] = []
        for row_idx, row in enumerate(reader, start=2):
            raw_meta = (row.get("source_metadata") or "").strip()
            if raw_meta:
                try:
                    metadata = json.loads(raw_meta)
                except json.JSONDecodeError as exc:
                    raise ManifestValidationError(
                        f"Invalid JSON in source_metadata on CSV row {row_idx}: {exc}"
                    ) from exc
            else:
                metadata = {}

            samples.append(
                ManifestSample(
                    sample_id=row.get("sample_id") or "",
                    participant_id=row.get("participant_id") or "",
                    session_id=row.get("session_id") or "",
                    video_path=Path(row.get("video_path") or ""),
                    start_timestamp_ms=_parse_optional_int(
                        row.get("start_timestamp_ms"), "start_timestamp_ms"
                    ),
                    end_timestamp_ms=_parse_optional_int(
                        row.get("end_timestamp_ms"), "end_timestamp_ms"
                    ),
                    label=row.get("label") or "",
                    dataset_name=row.get("dataset_name") or "",
                    fold_id=_parse_optional_int(row.get("fold_id"), "fold_id"),
                    source_metadata=metadata,
                )
            )

    return DatasetManifest(samples=samples, verify_paths=verify_paths)


def _infer_uta_rldd_label_from_stem(stem: str) -> str | None:
    """Extract documented UTA-RLDD label token from filename stem, or return None."""
    lowered = stem.lower()
    if re.search(r"(^|[_\-])10([_\-]|$)|drowsy", lowered):
        return "Drowsy"
    if re.search(r"(^|[_\-])5([_\-]|$)|low[_\-\s]*vigilan", lowered):
        return "Low Vigilant"
    if re.search(r"(^|[_\-])0([_\-]|$)|alert", lowered):
        return "Alert"
    return None


def _parse_fold_id_from_dirname(name: str) -> int | None:
    match = _FOLD_DIR_PATTERN.match(name.strip())
    if not match:
        return None
    fold_num = int(match.group(1))
    return fold_num if fold_num >= 1 else None


def inspect_directory_sample(root_dir: str | Path, max_entries: int = 25) -> list[str]:
    """Return a concise sample of relative paths under ``root_dir`` for structure verification."""
    root = Path(root_dir)
    if not root.exists():
        return []
    entries = sorted(p.relative_to(root) for p in root.rglob("*"))
    return [str(e) for e in entries[:max_entries]]


def _looks_like_non_participant_dir(
    participant_dir: Path,
    sibling_dirs: list[Path] | tuple[Path, ...] | None = None,
) -> bool:
    """Return True when ``participant_dir`` appears to be a class or split folder, not a participant."""
    participant_id = participant_dir.name.strip()
    lowered = participant_id.lower()

    if (
        lowered in _UNCONDITIONAL_NON_PARTICIPANT_DIR_NAMES
        or _parse_fold_id_from_dirname(participant_id) is not None
    ):
        return True

    if lowered not in _AMBIGUOUS_NUMERIC_CLASS_DIR_NAMES:
        return False

    # Nested subdirectories inside "5" or "10" indicate a class container (e.g. root/10/P01/)
    if any(child.is_dir() for child in participant_dir.iterdir()):
        return True

    siblings = (
        list(sibling_dirs)
        if sibling_dirs is not None
        else [p for p in participant_dir.parent.iterdir() if p.is_dir()]
    )
    other_names = {p.name.strip().lower() for p in siblings if p != participant_dir}

    # If any sibling is an unconditional class/split dir (e.g. "0/", "Alert/") or all
    # multiple siblings sit inside {"0", "5", "10"}, reject as a class-sorted directory tree.
    if other_names & _UNCONDITIONAL_NON_PARTICIPANT_DIR_NAMES:
        return True
    if other_names and other_names.issubset(_NUMERIC_CLASS_DIR_NAMES):
        return True

    # Leaf folder named "5" or "10": verify direct videos actually carry UTA-RLDD label names
    # rather than participant IDs (e.g., reject root/10/01.mp4).
    direct_videos = [
        f
        for f in participant_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    ]
    if not direct_videos:
        return True

    inferred_labels = [_infer_uta_rldd_label_from_stem(v.stem) for v in direct_videos]
    if any(lbl is None for lbl in inferred_labels):
        return True

    has_non_class_participant_siblings = bool(
        other_names
        and not (other_names & _NUMERIC_CLASS_DIR_NAMES)
        and not (other_names & _UNCONDITIONAL_NON_PARTICIPANT_DIR_NAMES)
    )
    if has_non_class_participant_siblings:
        return False

    # Sole directory "10" or "5" with no siblings: accept only when multiple class states exist
    # (e.g., 0.mov, 5.mov, 10.MOV) or a label different from the folder number itself.
    expected_same_class = "Drowsy" if lowered == "10" else "Low Vigilant"
    distinct_labels = set(inferred_labels)
    return len(distinct_labels) < 2 and distinct_labels == {expected_same_class}


def _scan_participant_dir(
    participant_dir: Path,
    root: Path,
    fold_id: int | None,
    sibling_dirs: list[Path] | tuple[Path, ...] | None = None,
) -> list[ManifestSample]:
    participant_id = participant_dir.name.strip()
    if not participant_id:
        return []

    if _looks_like_non_participant_dir(participant_dir, sibling_dirs=sibling_dirs):
        raise ManifestValidationError(
            f"Directory '{participant_dir}' looks like a class or split folder rather than a "
            "participant ID. Refusing to treat it as participant_id. Please inspect the raw "
            f"directory layout first (sample entries: {inspect_directory_sample(root, 12)})."
        )

    video_files = sorted(
        f
        for f in participant_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    samples: list[ManifestSample] = []
    for video_file in video_files:
        inferred_label = _infer_uta_rldd_label_from_stem(video_file.stem)
        if inferred_label is None and video_file.parent != participant_dir:
            inferred_label = _infer_uta_rldd_label_from_stem(video_file.parent.name)
        if inferred_label is None:
            raise ManifestValidationError(
                f"Could not determine documented UTA-RLDD label for {video_file}. "
                "Provide a small directory sample or explicit manifest CSV instead of guessing labels."
            )

        session_id = f"{participant_id}_{video_file.stem}"
        sample_id = f"uta_rldd_{session_id}"
        metadata: dict[str, Any] = {
            "relative_path": str(video_file.relative_to(root)),
            "label_granularity": "video_level_predominant_state",
        }
        if fold_id is not None:
            metadata["official_fold"] = f"Fold{fold_id}"

        samples.append(
            ManifestSample(
                sample_id=sample_id,
                participant_id=participant_id,
                session_id=session_id,
                video_path=video_file,
                label=inferred_label,
                dataset_name="UTA-RLDD",
                fold_id=fold_id,
                source_metadata=metadata,
            )
        )
    return samples


def build_uta_rldd_manifest_from_dir(
    root_dir: str | Path,
    verify_paths: bool = True,
) -> DatasetManifest:
    """Build a manifest by scanning a UTA-RLDD directory with or without Fold1..Fold5 folders.

    Supports both:
    - Official fold layout: ``root/Fold1/<participant_id>/<label>.mp4`` (preserves ``fold_id``)
    - Participant layout: ``root/<participant_id>/<label>.mp4`` (leaves ``fold_id=None``)

    Refuses to invent participant IDs or fold numbers, and fails loudly if class folders
    (e.g. ``Alert/``, ``Drowsy/``) sit at the participant level.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise ManifestValidationError(f"UTA-RLDD root directory does not exist: {root}")

    top_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not top_dirs:
        raise ManifestValidationError(
            f"No subdirectories found under {root}. Expected Fold1..Fold5 or participant folders."
        )

    fold_dirs = [(d, _parse_fold_id_from_dirname(d.name)) for d in top_dirs]
    has_folds = any(fid is not None for _d, fid in fold_dirs)

    samples: list[ManifestSample] = []
    if has_folds:
        for folder, fid in fold_dirs:
            if fid is None:
                # Ignore ancillary folders only if they have no video files; otherwise reject ambiguity
                stray_videos = [
                    f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                ]
                if stray_videos:
                    raise ManifestValidationError(
                        f"Mixed fold and non-fold video directory '{folder.name}' under {root}. "
                        f"Sample entries: {inspect_directory_sample(root, 12)}"
                    )
                continue

            participant_dirs = sorted(p for p in folder.iterdir() if p.is_dir())
            direct_videos = [
                f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ]
            if direct_videos and not participant_dirs:
                raise ManifestValidationError(
                    f"Videos sit directly under fold folder '{folder.name}' without participant "
                    "subdirectories. Refusing to guess participant_id from filenames without verifying "
                    f"your directory convention (sample: {[v.name for v in direct_videos[:5]]})."
                )
            for p_dir in participant_dirs:
                samples.extend(
                    _scan_participant_dir(
                        p_dir,
                        root=root,
                        fold_id=fid,
                        sibling_dirs=participant_dirs,
                    )
                )
    else:
        for p_dir in top_dirs:
            samples.extend(
                _scan_participant_dir(
                    p_dir,
                    root=root,
                    fold_id=None,
                    sibling_dirs=top_dirs,
                )
            )

    if not samples:
        raise ManifestValidationError(
            f"No labeled participant videos found under {root}. "
            f"Sample entries: {inspect_directory_sample(root, 12)}"
        )

    return DatasetManifest(samples=samples, verify_paths=verify_paths)
