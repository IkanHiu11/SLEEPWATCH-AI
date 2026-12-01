"""Audit data/, models/, and outputs/ directories for available Phase 4 datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.config import (
    DATA_MANIFESTS_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ML_MODELS_DIR,
    ML_OUTPUTS_DIR,
)


def _list_real_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.name != ".gitkeep"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit SLEEPWATCH AI dataset and ML artifact folders.")
    parser.parse_args()

    print("=== SLEEPWATCH AI Phase 4 Dataset & Artifact Audit ===")
    checks = [
        ("Raw datasets (data/raw)", DATA_RAW_DIR),
        ("Processed features (data/processed)", DATA_PROCESSED_DIR),
        ("Manifests (data/manifests)", DATA_MANIFESTS_DIR),
        ("ML model artifacts (models/ml)", ML_MODELS_DIR),
        ("ML evaluation outputs (outputs/ml)", ML_OUTPUTS_DIR),
    ]

    raw_found = False
    for label, folder in checks:
        files = _list_real_files(folder)
        print(f"- {label}: {len(files)} file(s)")
        for item in files[:10]:
            print(f"    * {item.relative_to(PROJECT_ROOT)} ({item.stat().st_size:,} bytes)")
        if len(files) > 10:
            print(f"    * ... and {len(files) - 10} more file(s)")
        if folder == DATA_RAW_DIR and files:
            raw_found = True

    if not raw_found:
        print("\n[INFO] No raw dataset found under data/raw/.")
        print("Next step: Obtain UTA-RLDD manually (do not fabricate labels) and place it under:")
        print(f"  {DATA_RAW_DIR / 'uta_rldd'}")
        print("See docs/PHASE4_DATASET_AUDIT.md for directory format and licensing notes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
