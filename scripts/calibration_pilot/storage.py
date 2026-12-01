"""Atomic, collision-safe, PII-free filesystem storage for calibration pilot recordings."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any
import uuid

from sleepwatch.config import OUTPUTS_DIR

from scripts.calibration_pilot.models import (
    InvalidIdentifierError,
    MEASUREMENT_CSV_COLUMNS,
    PilotRecordingMetadata,
    RawObservationRecord,
    validate_participant_id,
    validate_recording_id,
    validate_session_id,
)

DEFAULT_PILOT_OUTPUT_DIR: Path = OUTPUTS_DIR / "calibration_pilot"


class DuplicateIdentifierError(ValueError):
    """Raised when attempting to overwrite an existing (participant, session, recording) entry."""


class CorruptedPilotRecordError(RuntimeError):
    """Raised when stored pilot metadata or measurement files are missing or malformed."""


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path`` via temporary staging and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically serialize JSON with readable indentation and strict local encoding."""
    return atomic_write_text(path, json.dumps(payload, indent=2))


def atomic_write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> Path:
    """Atomically write CSV rows with fixed ordered columns."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in columns})
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


class PilotStorage:
    """Manages anonymous participant/session/recording directories and atomic pilot outputs."""

    def __init__(self, root_dir: str | Path = DEFAULT_PILOT_OUTPUT_DIR) -> None:
        self.root_dir = Path(root_dir)

    @property
    def participants_dir(self) -> Path:
        return self.root_dir / "participants"

    def ensure_root(self) -> Path:
        self.participants_dir.mkdir(parents=True, exist_ok=True)
        return self.root_dir

    def recording_dir(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> Path:
        pid = validate_participant_id(participant_id)
        sid = validate_session_id(session_id)
        rid = validate_recording_id(recording_id)
        return self.participants_dir / pid / "sessions" / sid / "recordings" / rid

    def recording_exists(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> bool:
        rec_dir = self.recording_dir(participant_id, session_id, recording_id)
        return rec_dir.exists() and any(rec_dir.iterdir())

    def assert_unique_recording(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> Path:
        """Verify no recording already occupies this anonymous (P, S, R) slot."""
        rec_dir = self.recording_dir(participant_id, session_id, recording_id)
        if rec_dir.exists() and any(rec_dir.iterdir()):
            raise DuplicateIdentifierError(
                f"Recording already exists for {participant_id}/{session_id}/{recording_id} at {rec_dir}. "
                "Use a new recording_id or session_id to preserve repeat-session traceability."
            )
        return rec_dir

    def list_participant_ids(self) -> list[str]:
        if not self.participants_dir.is_dir():
            return []
        ids: list[str] = []
        for entry in sorted(self.participants_dir.iterdir()):
            if entry.is_dir():
                try:
                    ids.append(validate_participant_id(entry.name))
                except InvalidIdentifierError:
                    continue
        return ids

    def list_session_ids(self, participant_id: str) -> list[str]:
        pid = validate_participant_id(participant_id)
        sessions_dir = self.participants_dir / pid / "sessions"
        if not sessions_dir.is_dir():
            return []
        ids: list[str] = []
        for entry in sorted(sessions_dir.iterdir()):
            if entry.is_dir():
                try:
                    ids.append(validate_session_id(entry.name))
                except InvalidIdentifierError:
                    continue
        return ids

    def list_recording_ids(self, participant_id: str, session_id: str) -> list[str]:
        pid = validate_participant_id(participant_id)
        sid = validate_session_id(session_id)
        recs_dir = self.participants_dir / pid / "sessions" / sid / "recordings"
        if not recs_dir.is_dir():
            return []
        ids: list[str] = []
        for entry in sorted(recs_dir.iterdir()):
            if entry.is_dir():
                try:
                    ids.append(validate_recording_id(entry.name))
                except InvalidIdentifierError:
                    continue
        return ids

    @staticmethod
    def _next_numbered_id(existing: list[str], prefix: str) -> str:
        max_num = 0
        for item in existing:
            if item.startswith(prefix) and item[len(prefix) :].isdigit():
                max_num = max(max_num, int(item[len(prefix) :]))
        return f"{prefix}{max_num + 1:03d}"

    def next_participant_id(self) -> str:
        return self._next_numbered_id(self.list_participant_ids(), "P")

    def next_session_id(self, participant_id: str) -> str:
        pid = validate_participant_id(participant_id)
        return self._next_numbered_id(self.list_session_ids(pid), "S")

    def next_recording_id(self, participant_id: str, session_id: str) -> str:
        pid = validate_participant_id(participant_id)
        sid = validate_session_id(session_id)
        return self._next_numbered_id(self.list_recording_ids(pid, sid), "R")

    def count_existing_recordings_for_participant(self, participant_id: str) -> int:
        pid = validate_participant_id(participant_id)
        total = 0
        for sid in self.list_session_ids(pid):
            total += len(self.list_recording_ids(pid, sid))
        return total

    def save_recording_bundle(
        self,
        metadata: PilotRecordingMetadata,
        observations: list[RawObservationRecord],
        quality_report: dict[str, Any],
        quality_report_markdown: str,
        staged_raw_video_path: Path | None = None,
    ) -> Path:
        """Atomically save one recording's artifacts without allowing accidental overwrites."""
        self.ensure_root()
        target_dir = self.assert_unique_recording(
            metadata.participant_id,
            metadata.session_id,
            metadata.recording_id,
        )
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = target_dir.parent / f".staging_{metadata.recording_id}_{uuid.uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            if staged_raw_video_path is not None and staged_raw_video_path.is_file():
                dest_name = str((metadata.privacy or {}).get("raw_video_filename") or staged_raw_video_path.name)
                raw_dest = staging_dir / Path(dest_name).name
                shutil.move(str(staged_raw_video_path), str(raw_dest))

            atomic_write_json(staging_dir / "metadata.json", metadata.to_dict())
            atomic_write_csv(
                staging_dir / "measurements.csv",
                MEASUREMENT_CSV_COLUMNS,
                [obs.to_csv_row() for obs in observations],
            )
            atomic_write_json(staging_dir / "quality_report.json", quality_report)
            atomic_write_text(staging_dir / "quality_report.md", quality_report_markdown)
            os.replace(staging_dir, target_dir)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        return target_dir

    def iter_recording_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        for pid in self.list_participant_ids():
            for sid in self.list_session_ids(pid):
                for rid in self.list_recording_ids(pid, sid):
                    rec_dir = self.recording_dir(pid, sid, rid)
                    if (rec_dir / "metadata.json").is_file():
                        dirs.append(rec_dir)
        return dirs

    def load_recording_metadata(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> dict[str, Any]:
        rec_dir = self.recording_dir(participant_id, session_id, recording_id)
        meta_path = rec_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Recording metadata not found: {meta_path}")
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptedPilotRecordError(f"Corrupted metadata JSON in {meta_path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise CorruptedPilotRecordError(f"Metadata JSON root must be an object: {meta_path}")
        return payload

    def load_recording_quality_report(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> dict[str, Any] | None:
        rec_dir = self.recording_dir(participant_id, session_id, recording_id)
        report_path = rec_dir / "quality_report.json"
        if not report_path.is_file():
            return None
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptedPilotRecordError(f"Corrupted quality report JSON in {report_path}: {exc}") from exc
        return payload if isinstance(payload, dict) else None

    def list_recordings_report(self) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """List all valid recording summaries alongside any corrupted directories."""
        valid: list[dict[str, Any]] = []
        corrupted: list[dict[str, str]] = []

        if not self.participants_dir.is_dir():
            return valid, corrupted

        for meta_path in sorted(self.participants_dir.glob("*/sessions/*/recordings/*/metadata.json")):
            rec_dir = meta_path.parent
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("metadata root is not a JSON object")
                q_path = rec_dir / "quality_report.json"
                q_report = json.loads(q_path.read_text(encoding="utf-8")) if q_path.is_file() else {}
                raw_fname = (meta.get("privacy") or {}).get("raw_video_filename")
                has_raw_video = bool(raw_fname and (rec_dir / str(raw_fname)).is_file())
                valid.append(
                    {
                        "unique_recording_key": meta.get("unique_recording_key"),
                        "participant_id": meta.get("participant_id"),
                        "session_id": meta.get("session_id"),
                        "recording_id": meta.get("recording_id"),
                        "pilot_stage": meta.get("pilot_stage"),
                        "capture_condition": meta.get("capture_condition"),
                        "camera_setup_id": meta.get("camera_setup_id"),
                        "camera_position_tag": meta.get("camera_position_tag"),
                        "lighting_condition": meta.get("lighting_condition"),
                        "glasses_worn": meta.get("glasses_worn"),
                        "capture_status": meta.get("capture_status"),
                        "observed_duration_sec": meta.get("observed_duration_sec"),
                        "total_observations": meta.get("total_observations"),
                        "valid_measurement_count": meta.get("valid_measurement_count"),
                        "has_raw_video": has_raw_video,
                        "quality_summary": q_report,
                        "metadata": meta,
                        "relative_dir": str(rec_dir.relative_to(self.root_dir)).replace("\\", "/"),
                    }
                )
            except Exception as exc:
                corrupted.append(
                    {
                        "recording_dir": str(rec_dir),
                        "error": str(exc),
                    }
                )
        return valid, corrupted

    def delete_raw_video(
        self,
        participant_id: str,
        session_id: str,
        recording_id: str,
    ) -> dict[str, Any]:
        """Privacy control: delete any locally stored opt-in raw video file and log timestamp."""
        rec_dir = self.recording_dir(participant_id, session_id, recording_id)
        meta = self.load_recording_metadata(participant_id, session_id, recording_id)
        privacy = dict(meta.get("privacy") or {})
        raw_fname = privacy.get("raw_video_filename")
        deleted_file = False

        if raw_fname:
            candidate = (rec_dir / Path(str(raw_fname)).name).resolve()
            if candidate.parent == rec_dir.resolve() and candidate.is_file():
                candidate.unlink()
                deleted_file = True

        # Also clean up any fallback video files inside recording dir if present
        for ext in (".avi", ".mp4", ".mkv", ".mov"):
            for vid_path in rec_dir.glob(f"*{ext}"):
                vid_path.unlink(missing_ok=True)
                deleted_file = True

        now_utc = datetime.now(timezone.utc).isoformat()
        privacy["raw_video_recording_enabled"] = False
        privacy["raw_video_filename"] = None
        privacy["raw_video_deleted_utc"] = now_utc if deleted_file or privacy.get("raw_video_deleted_utc") else now_utc
        meta["privacy"] = privacy
        atomic_write_json(rec_dir / "metadata.json", meta)

        return {
            "participant_id": meta["participant_id"],
            "session_id": meta["session_id"],
            "recording_id": meta["recording_id"],
            "deleted_file": deleted_file,
            "raw_video_deleted_utc": privacy["raw_video_deleted_utc"],
        }
