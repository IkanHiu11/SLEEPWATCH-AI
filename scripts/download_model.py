"""Download the official MediaPipe Face Landmarker model bundle."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
MIN_EXPECTED_BYTES = 1_000_000


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(output_path: Path, force: bool = False) -> Path:
    """Download the MediaPipe Face Landmarker task file atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        size = output_path.stat().st_size
        if size >= MIN_EXPECTED_BYTES:
            print(f"[OK] Model already exists: {output_path} ({size:,} bytes)")
            print(f"     SHA-256: {sha256_file(output_path)}")
            return output_path
        print(f"[WARN] Existing file looks incomplete ({size} bytes). Re-downloading...")

    temp_path = output_path.with_suffix(".task.tmp")
    print(f"Downloading MediaPipe Face Landmarker from:\n  {MODEL_URL}")
    print(f"Saving to:\n  {output_path}")

    urllib.request.urlretrieve(MODEL_URL, temp_path)
    size = temp_path.stat().st_size
    if size < MIN_EXPECTED_BYTES:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file is unexpectedly small ({size} bytes). Download may have failed."
        )

    temp_path.replace(output_path)
    print(f"[OK] Downloaded successfully ({size:,} bytes)")
    print(f"     SHA-256: {sha256_file(output_path)}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the official MediaPipe Face Landmarker model bundle."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model file already exists.",
    )
    args = parser.parse_args()

    download_model(args.output, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
