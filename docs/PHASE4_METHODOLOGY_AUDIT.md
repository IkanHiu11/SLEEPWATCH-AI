# SLEEPWATCH AI — Phase 4 Methodological Audit

## Scope

Inspected the existing Phase 4 ML pipeline before any real UTA-RLDD dataset ingestion:

1. `src/sleepwatch/ml/data_splitter.py`
2. `src/sleepwatch/ml/dataset_manifest.py`
3. `src/sleepwatch/ml/feature_builder.py`
4. `src/sleepwatch/ml/train.py`
5. `scripts/build_dataset_manifest.py`
6. `scripts/extract_ml_features.py`
7. `scripts/train_ml_baselines.py`
8. `scripts/evaluate_ml.py`

*(Plus minor safety updates in `src/sleepwatch/ml/evaluate.py`, `src/sleepwatch/ml/__init__.py`, and `scripts/compare_classifiers.py` for video-level evaluation and leading-zero participant ID preservation).*

---

## A. Official UTA-RLDD Five-Fold Participant Split

### Issues Found
1. **Official fold directories were treated as `participant_id` (`src/sleepwatch/ml/dataset_manifest.py` — `build_uta_rldd_manifest_from_dir()`):**
   - Official UTA-RLDD distributions often use a 5-fold layout (`Fold1/`, ..., `Fold5/`, each containing 12 participant folders). Previously, `build_uta_rldd_manifest_from_dir()` iterated directly over `root.iterdir()` and treated every top-level folder name as `participant_id`. On a `Fold1/<participant_id>/` layout, this would have collapsed all 12 participants in `Fold1` under `participant_id = "Fold1"` and failed on duplicate `sample_id`s.
2. **Official fold IDs were neither stored nor consumed (`dataset_manifest.py`, `data_splitter.py`, `train.py`):**
   - `ManifestSample`, `FEATURE_NAMES` metadata, `create_train_test_split()`, and `run_training_pipeline()` had no support for preserving official `fold_id` assignments. Even when official folds existed, `run_training_pipeline()` would generate an ad-hoc `StratifiedGroupKFold` / `GroupShuffleSplit`.
3. **Leading-zero numeric participant IDs risked integer coercion (`scripts/train_ml_baselines.py`, `scripts/evaluate_ml.py`, `scripts/compare_classifiers.py`):**
   - `pd.read_csv(args.features_csv)` without `dtype={"participant_id": str, ...}` turns `"01"` into `1`, risking mismatches against string keys in `split_assignments.json`.

### Corrections Implemented
- **`src/sleepwatch/ml/dataset_manifest.py` (`ManifestSample`, `_scan_participant_dir`, `build_uta_rldd_manifest_from_dir`):**
  - Added optional `fold_id: int | None` (written to CSV `fold_id` and `source_metadata["official_fold"]`).
  - Automatically detects `Fold1`..`Fold5` / `Fold_1`..`Fold_5` directories, descends into participant subdirectories inside each fold, preserves true `participant_id`, and **never** invents `fold_id` when fold directories are absent (`fold_id=None`).
- **`src/sleepwatch/ml/data_splitter.py` (`has_official_folds`, `validate_official_folds`, `create_official_fold_split`):**
  - Verifies `fold_id` has no missing values and asserts that **no participant spans multiple folds**.
  - Holds out one official fold cleanly (`train_df` = other folds, `test_df` = held-out official fold).
- **`src/sleepwatch/ml/train.py` (`run_training_pipeline`) & `scripts/train_ml_baselines.py` (`--official-test-fold`):**
  - Automatically prefers the official fold protocol whenever `fold_id` metadata is present (`split_source = "official_dataset_folds"`), falling back to generated participant-disjoint `StratifiedGroupKFold` / `GroupShuffleSplit` only when `fold_id` is absent (`split_source = "generated_participant_disjoint"`).
  - Enforces `dtype={"sample_id": str, "participant_id": str, "session_id": str}` on CSV loads.

---

## B. Video-Level Weak-Label Limitations

### Findings
- **`src/sleepwatch/ml/feature_builder.py` (`extract_windows_from_frame_stream`, `extract_features_from_manifest`):**
  - Each ~10-minute UTA-RLDD video carries a single predominant vigilance label (`0` Alert, `5` Low Vigilant, `10` Drowsy).
  - `extract_windows_from_frame_stream()` propagates that video-level label to **every** extracted 30-second sliding window (`window_duration_ms=30_000`, `window_step_ms=10_000`).
  - **Weak-label implication:** Not every 30-second segment inside a `Drowsy` video displays continuous drowsiness cues (participants may briefly sit alertly), and overlapping 10s strides create correlated rows sharing one coarse video label. Therefore, window-level labels **must not** be claimed as independently verified window/frame ground truth.

### Corrections & Recommended Evaluation Protocol
1. **Explicit weak-label metadata:** `extract_windows_from_frame_stream()` and `get_feature_extraction_metadata()` now explicitly tag `label_granularity = "video_level_weak_label"` whenever `start_timestamp_ms`/`end_timestamp_ms` are unset, with an explicit documentation warning.
2. **Video-level probability aggregation (`src/sleepwatch/ml/evaluate.py` — `evaluate_video_level_aggregation`):**
   - Alongside window-level metrics, `run_training_pipeline()` and `scripts/evaluate_ml.py` now aggregate window predictions per `sample_id` (mean predicted class probability, or mode when probabilities are unavailable) and evaluate directly against the true video-level labels.
3. **Recommended evaluation protocol for real UTA-RLDD:**
   - Run 5-fold cross-validation across the official `Fold1`..`Fold5` participant splits (`--official-test-fold 1`..`5`) using non-overlapping evaluation windows (`--step-ms 30000`) and report **both**:
     1. **Video-level** Macro-F1, Balanced Accuracy, and Confusion Matrix (primary metric aligned with video-level ground truth), and
     2. **Window-level** Macro-F1 and per-class Recall (diagnostic view acknowledging weak-label noise).
   - Optionally inspect sensitivity on later video segments (e.g., excluding warmup minutes) as an ablation, without cherry-picking metrics.

---

## C. Dataset Ingestion Verification

### Findings
- `build_uta_rldd_manifest_from_dir()` previously risked misclassifying non-participant folders (e.g., `Alert/`, `Low_Vigilant/`, `Drowsy/`, `Fold1/`) as `participant_id`, and failed silently to distinguish flat-in-fold filenames vs. nested participant directories.

### Corrections Implemented
- **`src/sleepwatch/ml/dataset_manifest.py` (`_scan_participant_dir`, `inspect_directory_sample`):**
  - Explicitly rejects label/split folder names (`Alert`, `Drowsy`, `0`, `5`, `10`, `train`, `test`, `Fold1`...) if encountered at the `participant_id` level.
  - Rejects ambiguous direct-in-fold video layouts without participant folders and prints a concise directory sample rather than guessing IDs.
- **`scripts/build_dataset_manifest.py` (`--inspect-only`):**
  - Added `--inspect-only` so you can preview the first 25 paths under `data/raw/uta_rldd` before building a manifest.
- **If your local UTA-RLDD archive uses a different layout** (for example, flat `.mov`/`.mp4` files inside `Fold1/` like `Fold1/01_0.mov` instead of `Fold1/01/0.mov`), run `scripts\build_dataset_manifest.py --inspect-only` and share that small directory listing before running extraction so parsing rules match your exact folder tree without guessing.

---

## D. Readiness Verdict

**Status: Ready for directory-layout inspection and small-sample dry run on real UTA-RLDD — NOT yet tested on real UTA-RLDD video files.**

Before running full 30-hour feature extraction:
1. Place UTA-RLDD manually under `data/raw/uta_rldd/` (do not auto-download).
2. Run `.\.venv\Scripts\python.exe scripts\build_dataset_manifest.py --inspect-only --input-dir data\raw\uta_rldd` to verify the exact folder & filename convention.
3. Run `build_dataset_manifest.py` and test `extract_ml_features.py` on a 1–2 participant subset CSV first before processing all 60 participants.
