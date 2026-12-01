"""Extract ML temporal window features from a validated dataset manifest CSV."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.calibration import CalibrationBaseline, load_calibration
from sleepwatch.config import (
    DATA_MANIFESTS_DIR,
    DATA_PROCESSED_DIR,
    MLConfig,
    RECOMMENDED_EXTRACTION_TARGET_FPS,
    SUPPORTED_ML_SCHEMA_VERSIONS,
)
from sleepwatch.ml.dataset_manifest import ManifestValidationError, load_manifest_csv
from sleepwatch.ml.feature_builder import (
    ExtractionProgress,
    extract_features_from_manifest,
)
from sleepwatch.ml.validation import validate_v21_dataset


def _default_workers() -> int:
    cpus = os.cpu_count() or 2
    return min(4, max(1, cpus // 2))


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "calculating..."
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _print_progress(ev: ExtractionProgress) -> None:
    if ev.event_type == "resume":
        print(
            f"[RESUME] Found {ev.completed_clips}/{ev.total_clips} verified completed clip(s) "
            f"({ev.total_windows_extracted} window(s)) in checkpoint; skipping already completed videos.",
            flush=True,
        )
        return

    pct_str = f"{ev.clip_progress_pct:5.1f}%" if ev.clip_progress_pct is not None else "  N/A "
    frames_str = (
        f"{ev.clip_frames_processed:,}/{ev.clip_expected_frames:,} f"
        if ev.clip_expected_frames
        else f"{ev.clip_frames_processed:,} f"
    )
    elapsed_str = _format_duration(ev.elapsed_sec)
    eta_str = _format_duration(ev.eta_sec) if ev.eta_sec is not None else "calculating..."

    if ev.event_type == "clip_done":
        print(
            f"[OK {ev.completed_clips:2d}/{ev.total_clips} | P={ev.participant_id} | {ev.video_name}] "
            f"{pct_str} ({frames_str}) | +{ev.clip_windows_extracted} win "
            f"(total={ev.total_windows_extracted}) | elapsed={elapsed_str} | ETA={eta_str}",
            flush=True,
        )
    else:
        print(
            f"[.. {ev.completed_clips:2d}/{ev.total_clips} | P={ev.participant_id} | {ev.video_name}] "
            f"{pct_str} ({frames_str}) | total_win={ev.total_windows_extracted} "
            f"| elapsed={elapsed_str} | ETA={eta_str}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Phase 1-3 temporal window ML features from a manifest CSV."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DATA_MANIFESTS_DIR / "uta_rldd_manifest.csv",
        help="Path to validated dataset manifest CSV.",
    )
    parser.add_argument(
        "--task",
        default="alertness_3class",
        help="Target label mapping task (default: alertness_3class).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_PROCESSED_DIR / "uta_rldd_features.csv",
        help="Output CSV path for extracted window features.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=None,
        help="Optional folder with <participant_id>.json calibration baseline files.",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=30_000,
        help="Rolling window length in milliseconds (default: 30000).",
    )
    parser.add_argument(
        "--step-ms",
        type=int,
        default=10_000,
        help="Window emission stride in milliseconds (default: 10000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help=f"Parallel worker processes across videos (default: {_default_workers()}).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Checkpoint directory (default: <output>.checkpoints).",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing verified checkpoints (also active automatically by default).",
    )
    resume_group.add_argument(
        "--fresh",
        action="store_true",
        help="Discard any incomplete checkpoints and extract all manifest videos from scratch.",
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep per-video checkpoint CSV parts even after extraction completes.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=5.0,
        help="Seconds between intra-video progress updates (default: 5.0).",
    )
    parser.add_argument(
        "--schema-version",
        choices=list(SUPPORTED_ML_SCHEMA_VERSIONS),
        default="1.0",
        help=(
            "ML feature schema version ('1.0' legacy 22-feature, '2.0' Phase 4.1.3 19-feature, "
            "or '2.1' Phase 4.1.4 26-feature calibration-aware; default: 1.0)."
        ),
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=None,
        help=(
            "Optional opt-in cap on frame sampling FPS (default: process all native frames). "
            f"Phase 4.1.3 recommends --target-fps {RECOMMENDED_EXTRACTION_TARGET_FPS:.1f} when using schema 2.0."
        ),
    )
    parser.add_argument(
        "--max-frame-dim",
        type=int,
        default=None,
        help=(
            "Optional opt-in max width/height pixels for large frames before MediaPipe "
            "(default: native resolution)."
        ),
    )
    proxy_group = parser.add_mutually_exclusive_group()
    proxy_group.add_argument(
        "--disable-proxy-calibration",
        action="store_true",
        help=(
            "Explicitly guarantee opening-segment proxy calibration is disabled "
            "(mutually exclusive with --proxy-calibration-sec)."
        ),
    )
    proxy_group.add_argument(
        "--proxy-calibration-sec",
        type=float,
        default=None,
        help=(
            "Optional opt-in opening calibration segment duration in seconds for datasets "
            "without dedicated neutral baselines (uses identical NeutralCalibrator gates; "
            "rejected clips keep missing baseline semantics)."
        ),
    )
    return parser.parse_args()


def _load_participant_calibrations(calib_dir: Path | None) -> dict[str, CalibrationBaseline] | None:
    if calib_dir is None:
        return None
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")
    baselines: dict[str, CalibrationBaseline] = {}
    for json_path in sorted(calib_dir.glob("*.json")):
        baselines[json_path.stem] = load_calibration(json_path)
    return baselines


def main() -> int:
    args = parse_args()
    ckpt_dir = args.checkpoint_dir or args.output.with_suffix(".checkpoints")

    try:
        manifest = load_manifest_csv(args.manifest, verify_paths=True)
        baselines = _load_participant_calibrations(args.calibration_dir)
        ml_cfg = MLConfig(
            feature_schema_version=args.schema_version,
            window_duration_ms=args.window_ms,
            window_step_ms=args.step_ms,
        )
        effective_workers = min(args.workers, len(manifest.samples))
        print(
            f"Starting ML feature extraction: {len(manifest.samples)} clip(s) across "
            f"{len(manifest.participants)} participant(s) | schema=v{ml_cfg.feature_schema_version} | "
            f"workers={effective_workers} | window={args.window_ms}ms step={args.step_ms}ms | checkpoint={ckpt_dir}",
            flush=True,
        )
        if args.target_fps is not None:
            print(
                f"[NOTE] Opt-in --target-fps={args.target_fps} active "
                "(downsamples dense video timestamps while preserving ms temporal precision).",
                flush=True,
            )

        if args.proxy_calibration_sec is not None and args.proxy_calibration_sec <= 0.0:
            raise ValueError(
                "--proxy-calibration-sec must be > 0 when provided; pass --disable-proxy-calibration to disable."
            )

        proxy_ms = (
            None
            if (args.disable_proxy_calibration or args.proxy_calibration_sec is None)
            else int(round(args.proxy_calibration_sec * 1000.0))
        )
        print(
            "[NOTE] Proxy calibration: DISABLED (no opening-segment proxy; fixed fallbacks never used as personal calibration)."
            if proxy_ms is None
            else f"[NOTE] Opening-segment proxy calibration enabled ({proxy_ms}ms).",
            flush=True,
        )

        df, meta = extract_features_from_manifest(
            manifest=manifest,
            task_name=args.task,
            baseline_by_participant=baselines,
            ml_config=ml_cfg,
            output_csv=args.output,
            checkpoint_dir=ckpt_dir,
            resume=not args.fresh,
            fresh=args.fresh,
            workers=args.workers,
            target_fps=args.target_fps,
            max_frame_dim=args.max_frame_dim,
            keep_checkpoints=args.keep_checkpoints,
            progress_interval_sec=args.progress_interval,
            progress_callback=_print_progress,
            proxy_calibration_duration_ms=proxy_ms,
            disable_proxy_calibration=(proxy_ms is None),
            manifest_path=args.manifest,
        )
        print(f"[OK] Extracted {len(df)} feature window(s) from {len(manifest.samples)} clip(s).")
        print(f"     Features CSV : {args.output}")
        print(f"     Metadata JSON: {args.output.with_suffix('.metadata.json')}")
        print(f"     Schema v{meta['feature_schema_version']} ({meta['feature_count']} features)")
        if "source_manifest_sha256" in meta:
            print(f"     Manifest SHA : {meta['source_manifest_sha256']}")
        if "output_csv_sha256" in meta:
            print(f"     Output SHA   : {meta['output_csv_sha256']}")
        if ml_cfg.feature_schema_version == "2.1" and baselines is None and proxy_ms is None:
            v21_audit = validate_v21_dataset(
                df,
                metadata=meta,
                min_valid_observation_ms=ml_cfg.min_valid_observation_ms,
                window_duration_ms=ml_cfg.window_duration_ms,
                expected_sample_count=len(manifest.samples),
                expected_participant_count=len(manifest.participants),
                require_uncalibrated_provenance=True,
            )
            if not v21_audit["passed"]:
                raise RuntimeError(
                    f"V2.1 validation failed after extraction: {v21_audit['errors']}"
                )
            print(
                f"     V2.1 Audit   : PASSED (unexpected_missing={v21_audit['unexpected_missing_total']}, "
                f"expected_missing={v21_audit['expected_missing_total']}, "
                f"baseline_non_nan={sum(v21_audit['baseline_dependent_non_nan_counts'].values())})"
            )
        return 0
    except KeyboardInterrupt:
        print(
            f"\n[INTERRUPTED] Stopped by user (Ctrl+C). Final CSV '{args.output}' was NOT written as complete.\n"
            f"Completed video checkpoints remain safely saved in '{ckpt_dir}'.\n"
            "Re-run the same command (or add --resume) to continue from the last completed video."
        )
        return 130
    except (FileNotFoundError, ManifestValidationError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
