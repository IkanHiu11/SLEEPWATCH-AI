"""Leakage-free, participant-disjoint dataset splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold


class DataSplitError(ValueError):
    """Raised when a valid participant-disjoint split cannot be constructed."""


@dataclass(frozen=True)
class SplitResult:
    """Participant-disjoint train/test split with verified non-overlapping groups."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    group_col: str
    label_col: str
    train_groups: tuple[str, ...]
    test_groups: tuple[str, ...]
    split_strategy: str
    train_class_distribution: dict[str, int]
    test_class_distribution: dict[str, int]

    def to_assignment_records(self) -> list[dict[str, Any]]:
        """Return group-to-split assignment summary records."""
        records: list[dict[str, Any]] = []
        for grp in self.train_groups:
            sub = self.train_df[self.train_df[self.group_col].astype(str) == grp]
            records.append(
                {
                    "group_id": grp,
                    "split": "train",
                    "window_count": int(len(sub)),
                    "label_counts": {
                        str(k): int(v) for k, v in sub[self.label_col].value_counts().items()
                    },
                }
            )
        for grp in self.test_groups:
            sub = self.test_df[self.test_df[self.group_col].astype(str) == grp]
            records.append(
                {
                    "group_id": grp,
                    "split": "test",
                    "window_count": int(len(sub)),
                    "label_counts": {
                        str(k): int(v) for k, v in sub[self.label_col].value_counts().items()
                    },
                }
            )
        return records


def _validate_grouping_inputs(df: pd.DataFrame, group_col: str, label_col: str) -> pd.Series:
    if df.empty:
        raise DataSplitError("Cannot split an empty DataFrame.")
    if group_col not in df.columns:
        raise DataSplitError(
            f"Missing grouping column {group_col!r}. Never silently fall back to random splitting."
        )
    if label_col not in df.columns:
        raise DataSplitError(f"Missing label column {label_col!r}.")

    groups = df[group_col]
    if groups.isna().any() or (groups.astype(str).str.strip() == "").any():
        raise DataSplitError(
            f"Found missing/blank values in grouping column {group_col!r}; "
            "cannot guarantee leakage-free splitting."
        )

    if df[label_col].isna().any():
        raise DataSplitError(f"Found missing values in label column {label_col!r}.")

    return groups.astype(str).str.strip()


def assert_disjoint_groups(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "participant_id",
) -> None:
    """Assert zero group overlap between training and test DataFrames."""
    train_groups = set(train_df[group_col].astype(str).str.strip())
    test_groups = set(test_df[group_col].astype(str).str.strip())
    overlap = train_groups & test_groups
    if overlap:
        raise DataSplitError(
            f"DATA LEAKAGE DETECTED: overlapping {group_col} values across splits: {sorted(overlap)}"
        )


def create_train_test_split(
    df: pd.DataFrame,
    group_col: str = "participant_id",
    label_col: str = "target_label",
    test_size: float = 0.2,
    random_state: int = 42,
    require_all_classes_in_both_splits: bool = True,
) -> SplitResult:
    """Split ``df`` into participant-disjoint train and test DataFrames.

    Never performs ordinary ungrouped random splitting. Uses ``StratifiedGroupKFold``
    when the target test ratio maps cleanly to >=2 folds to preserve class balance across
    disjoint participants, or ``GroupShuffleSplit`` as grouped fallback.
    """
    if not 0.0 < test_size < 1.0:
        raise DataSplitError(f"test_size must be between 0 and 1, got {test_size}.")

    groups = _validate_grouping_inputs(df, group_col=group_col, label_col=label_col)
    labels = df[label_col].astype(str)
    unique_groups = groups.unique()
    if len(unique_groups) < 2:
        raise DataSplitError(
            f"At least 2 distinct {group_col} values are required for grouped splitting; "
            f"found {len(unique_groups)}."
        )

    all_classes = set(labels.unique())
    n_splits_from_ratio = max(2, min(len(unique_groups), int(round(1.0 / test_size))))

    chosen_train_idx: np.ndarray | None = None
    chosen_test_idx: np.ndarray | None = None
    strategy_used = ""

    # Try StratifiedGroupKFold first to balance class proportions across disjoint groups
    if len(unique_groups) >= n_splits_from_ratio:
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits_from_ratio,
            shuffle=True,
            random_state=random_state,
        )
        best_score: tuple[int, float] | None = None
        for tr_idx, te_idx in sgkf.split(df, labels, groups):
            te_classes = set(labels.iloc[te_idx].unique())
            tr_classes = set(labels.iloc[tr_idx].unique())
            both_cover = int(tr_classes == all_classes and te_classes == all_classes)
            ratio_err = abs((len(te_idx) / float(len(df))) - test_size)
            candidate_score = (both_cover, -ratio_err)
            if best_score is None or candidate_score > best_score:
                best_score = candidate_score
                chosen_train_idx = tr_idx
                chosen_test_idx = te_idx
        strategy_used = f"StratifiedGroupKFold(n_splits={n_splits_from_ratio})"

    # Grouped fallback if StratifiedGroupKFold failed to cover all classes
    if chosen_train_idx is None or chosen_test_idx is None or (
        require_all_classes_in_both_splits
        and (
            set(labels.iloc[chosen_train_idx].unique()) != all_classes
            or set(labels.iloc[chosen_test_idx].unique()) != all_classes
        )
    ):
        gss = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=random_state)
        for tr_idx, te_idx in gss.split(df, labels, groups):
            if not require_all_classes_in_both_splits or (
                set(labels.iloc[tr_idx].unique()) == all_classes
                and set(labels.iloc[te_idx].unique()) == all_classes
            ):
                chosen_train_idx = tr_idx
                chosen_test_idx = te_idx
                strategy_used = f"GroupShuffleSplit(test_size={test_size})"
                break

    if chosen_train_idx is None or chosen_test_idx is None:
        raise DataSplitError(
            f"Could not construct a valid {group_col}-disjoint split covering all classes."
        )

    train_df = df.iloc[chosen_train_idx].reset_index(drop=True)
    test_df = df.iloc[chosen_test_idx].reset_index(drop=True)
    assert_disjoint_groups(train_df, test_df, group_col=group_col)

    if require_all_classes_in_both_splits:
        missing_train = all_classes - set(train_df[label_col].astype(str).unique())
        missing_test = all_classes - set(test_df[label_col].astype(str).unique())
        if missing_train or missing_test:
            raise DataSplitError(
                f"Cannot form a valid grouped split preserving classes "
                f"(missing in train={sorted(missing_train)}, missing in test={sorted(missing_test)})."
            )

    train_groups = tuple(sorted(train_df[group_col].astype(str).unique()))
    test_groups = tuple(sorted(test_df[group_col].astype(str).unique()))

    return SplitResult(
        train_df=train_df,
        test_df=test_df,
        group_col=group_col,
        label_col=label_col,
        train_groups=train_groups,
        test_groups=test_groups,
        split_strategy=strategy_used,
        train_class_distribution={
            str(k): int(v) for k, v in train_df[label_col].value_counts().items()
        },
        test_class_distribution={
            str(k): int(v) for k, v in test_df[label_col].value_counts().items()
        },
    )


def create_cv_splits(
    df: pd.DataFrame,
    group_col: str = "participant_id",
    label_col: str = "target_label",
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Generate participant-disjoint cross-validation folds for training data."""
    groups = _validate_grouping_inputs(df, group_col=group_col, label_col=label_col)
    labels = df[label_col].astype(str)
    n_unique_groups = groups.nunique()
    if n_unique_groups < 2:
        raise DataSplitError(
            f"Need at least 2 distinct {group_col} groups for CV, found {n_unique_groups}."
        )

    effective_splits = min(n_splits, n_unique_groups)
    sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    folds = list(sgkf.split(df, labels, groups))
    all_classes = set(labels.unique())
    if all(set(labels.iloc[tr].unique()) == all_classes for tr, _ in folds):
        return folds, f"StratifiedGroupKFold(n_splits={effective_splits})"

    gkf = GroupKFold(n_splits=effective_splits)
    return list(gkf.split(df, labels, groups)), f"GroupKFold(n_splits={effective_splits})"


def has_official_folds(df: pd.DataFrame, fold_col: str = "fold_id") -> bool:
    """Return True if ``fold_col`` exists and contains at least 2 valid non-null folds."""
    if fold_col not in df.columns or df.empty:
        return False
    series = df[fold_col]
    if series.isna().all():
        return False
    return int(series.dropna().nunique()) >= 2


def validate_official_folds(
    df: pd.DataFrame,
    fold_col: str = "fold_id",
    group_col: str = "participant_id",
    label_col: str = "target_label",
) -> list[int]:
    """Validate official fold column: non-null integers and zero participants spanning folds."""
    _validate_grouping_inputs(df, group_col=group_col, label_col=label_col)
    if fold_col not in df.columns:
        raise DataSplitError(f"Official fold column {fold_col!r} not present.")
    if df[fold_col].isna().any():
        raise DataSplitError(
            f"Official fold column {fold_col!r} has missing entries; refusing to invent fold assignments."
        )

    try:
        fold_series = df[fold_col].astype(int)
    except (TypeError, ValueError) as exc:
        raise DataSplitError(f"Official fold values must be integers: {exc}") from exc

    # Verify each participant belongs to exactly ONE official fold
    folds_per_participant = df.assign(_fold=fold_series).groupby(
        df[group_col].astype(str).str.strip()
    )["_fold"].nunique()
    multi_fold_participants = folds_per_participant[folds_per_participant > 1]
    if not multi_fold_participants.empty:
        raise DataSplitError(
            "Participant(s) span multiple official folds (data leakage): "
            f"{sorted(multi_fold_participants.index.tolist())}"
        )

    folds = sorted(int(v) for v in fold_series.unique())
    if len(folds) < 2:
        raise DataSplitError(f"Need at least 2 distinct official folds, found {folds}.")
    return folds


def create_official_fold_split(
    df: pd.DataFrame,
    test_fold: int,
    fold_col: str = "fold_id",
    group_col: str = "participant_id",
    label_col: str = "target_label",
    require_all_classes_in_both_splits: bool = True,
) -> SplitResult:
    """Create a train/test SplitResult holding out one official dataset fold."""
    folds = validate_official_folds(df, fold_col=fold_col, group_col=group_col, label_col=label_col)
    if int(test_fold) not in folds:
        raise DataSplitError(
            f"Requested official test_fold={test_fold} not found in dataset folds {folds}."
        )

    fold_series = df[fold_col].astype(int)
    train_df = df[fold_series != int(test_fold)].reset_index(drop=True)
    test_df = df[fold_series == int(test_fold)].reset_index(drop=True)
    assert_disjoint_groups(train_df, test_df, group_col=group_col)

    all_classes = set(df[label_col].astype(str).unique())
    if require_all_classes_in_both_splits:
        missing_train = all_classes - set(train_df[label_col].astype(str).unique())
        missing_test = all_classes - set(test_df[label_col].astype(str).unique())
        if missing_train or missing_test:
            raise DataSplitError(
                f"Official fold {test_fold} split lacks classes "
                f"(missing in train={sorted(missing_train)}, missing in test={sorted(missing_test)})."
            )

    return SplitResult(
        train_df=train_df,
        test_df=test_df,
        group_col=group_col,
        label_col=label_col,
        train_groups=tuple(sorted(train_df[group_col].astype(str).unique())),
        test_groups=tuple(sorted(test_df[group_col].astype(str).unique())),
        split_strategy=f"OfficialDatasetFold(test_fold={int(test_fold)}, folds={folds})",
        train_class_distribution={
            str(k): int(v) for k, v in train_df[label_col].value_counts().items()
        },
        test_class_distribution={
            str(k): int(v) for k, v in test_df[label_col].value_counts().items()
        },
    )


def save_split_assignments(split_result: SplitResult, output_path: str | Path) -> Path:
    """Save grouped split assignments and class distributions to JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "group_col": split_result.group_col,
        "label_col": split_result.label_col,
        "split_strategy": split_result.split_strategy,
        "train_group_count": len(split_result.train_groups),
        "test_group_count": len(split_result.test_groups),
        "train_groups": list(split_result.train_groups),
        "test_groups": list(split_result.test_groups),
        "train_class_distribution": split_result.train_class_distribution,
        "test_class_distribution": split_result.test_class_distribution,
        "assignments": split_result.to_assignment_records(),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
