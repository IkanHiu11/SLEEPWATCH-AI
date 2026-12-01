"""Persistent session recording, history loading, and CSV/JSON export."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any
import uuid

from sleepwatch.classification import AlertnessState
from sleepwatch.config import SESSIONS_DIR
from sleepwatch.ml.predictor import MLPredictionResult
from sleepwatch.temporal import TemporalPipelineResult

SESSION_SCHEMA_VERSION = "1.0"

TIMELINE_COLUMNS: tuple[str, ...] = (
    "timestamp_ms",
    "elapsed_sec",
    "face_detected",
    "average_ear",
    "left_ear",
    "right_ear",
    "mar",
    "pitch",
    "yaw",
    "roll",
    "perclos",
    "blink_count_window",
    "cumulative_blinks",
    "cumulative_yawns",
    "cumulative_nods",
    "cumulative_prolonged_closures",
    "alertness_state",
    "rule_confidence",
    "explanation",
    "ml_predicted_label",
    "ml_max_probability",
)

_SAFE_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+$")

NON_MEDICAL_NOTICE = (
    "SLEEPWATCH AI estimates visible facial alertness indicators for academic study only. "
    "It is NOT a medical diagnostic tool and does NOT confirm clinical sleep."
)


def generate_session_id() -> str:
    """Create a unique chronological session ID that never collides with prior sessions."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"session_{stamp}_{suffix}"


def _clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return round(numeric, 4) if math.isfinite(numeric) else None


@dataclass(frozen=True)
class SessionSummary:
    """Immutable post-session summary report serialized to JSON."""

    schema_version: str
    session_id: str
    start_time_utc: str
    end_time_utc: str
    total_duration_ms: int
    valid_observation_ms: int
    missing_face_ms: int
    observation_quality_pct: float | None
    camera_index: int
    inference_mode: str
    ml_model_name: str | None
    calibrated: bool
    frames_processed: int
    state_durations_ms: dict[str, int]
    state_percentages: dict[str, float]
    total_blinks: int
    blink_rate_per_min: float | None
    possible_yawns: int
    head_nods: int
    prolonged_closures: int
    alert_events: list[dict[str, Any]]
    stop_reason: str
    non_medical_disclaimer: str = NON_MEDICAL_NOTICE

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "total_duration_ms": self.total_duration_ms,
            "valid_observation_ms": self.valid_observation_ms,
            "missing_face_ms": self.missing_face_ms,
            "observation_quality_pct": self.observation_quality_pct,
            "camera_index": self.camera_index,
            "inference_mode": self.inference_mode,
            "ml_model_name": self.ml_model_name,
            "calibrated": self.calibrated,
            "frames_processed": self.frames_processed,
            "state_durations_ms": self.state_durations_ms,
            "state_percentages": self.state_percentages,
            "total_blinks": self.total_blinks,
            "blink_rate_per_min": self.blink_rate_per_min,
            "possible_yawns": self.possible_yawns,
            "head_nods": self.head_nods,
            "prolonged_closures": self.prolonged_closures,
            "alert_events": self.alert_events,
            "stop_reason": self.stop_reason,
            "non_medical_disclaimer": self.non_medical_disclaimer,
        }


class SessionRecorder:
    """Accumulates bounded timeline rows, alerts, and summary counters for one live session."""

    def __init__(
        self,
        session_id: str,
        camera_index: int,
        inference_mode: str,
        ml_model_name: str | None,
        calibrated: bool,
        sample_log_interval_ms: int = 1_000,
        max_timeline_points: int = 3_600,
        max_alert_events: int = 200,
    ) -> None:
        self.session_id = session_id
        self.camera_index = int(camera_index)
        self.inference_mode = inference_mode
        self.ml_model_name = ml_model_name
        self.calibrated = bool(calibrated)
        self.sample_log_interval_ms = int(sample_log_interval_ms)

        self.start_time_utc = datetime.now(timezone.utc).isoformat()
        self.frames_processed = 0

        self._first_ts_ms: int | None = None
        self._last_ts_ms: int | None = None
        self._last_logged_ts_ms: int | None = None
        self._last_state: AlertnessState | None = None

        self._valid_face_ms = 0
        self._missing_face_ms = 0
        self._prev_face_detected: bool | None = None

        self._state_durations_ms: dict[str, int] = {state.value: 0 for state in AlertnessState}
        self._total_blinks = 0
        self._total_prolonged_closures = 0
        self._total_possible_yawns = 0
        self._total_head_nods = 0
        self._seen_yawn_starts: set[int] = set()

        self._alert_events: deque[dict[str, Any]] = deque(maxlen=max_alert_events)
        self._timeline_rows: deque[dict[str, Any]] = deque(maxlen=max_timeline_points)

    @property
    def alert_events(self) -> list[dict[str, Any]]:
        return list(self._alert_events)

    @property
    def total_blinks(self) -> int:
        return self._total_blinks

    @property
    def total_possible_yawns(self) -> int:
        return self._total_possible_yawns

    @property
    def total_head_nods(self) -> int:
        return self._total_head_nods

    @property
    def total_prolonged_closures(self) -> int:
        return self._total_prolonged_closures

    def elapsed_ms(self) -> int:
        if self._first_ts_ms is None or self._last_ts_ms is None:
            return 0
        return max(0, self._last_ts_ms - self._first_ts_ms)

    def record(
        self,
        result: TemporalPipelineResult,
        ml_prediction: MLPredictionResult | None = None,
    ) -> None:
        """Record one processed frame from Phase 3 (and optional Phase 4 ML output)."""
        feats = result.features
        ts = int(feats.timestamp_ms)
        self.frames_processed += 1

        if self._first_ts_ms is None:
            self._first_ts_ms = ts

        if self._last_ts_ms is not None and ts > self._last_ts_ms:
            dt = ts - self._last_ts_ms
            if self._prev_face_detected and feats.face_detected:
                self._valid_face_ms += dt
            else:
                self._missing_face_ms += dt

            prev_state = self._last_state or AlertnessState.UNKNOWN
            self._state_durations_ms[prev_state.value] = (
                self._state_durations_ms.get(prev_state.value, 0) + dt
            )

        self._last_ts_ms = ts
        self._prev_face_detected = feats.face_detected

        # Deduplicated cumulative event counting
        if result.blink_state.new_blink is not None:
            self._total_blinks += 1
        if result.blink_state.new_prolonged_closure is not None:
            self._total_prolonged_closures += 1
        if result.yawn_state.new_possible_yawn is not None:
            start_ts = result.yawn_state.new_possible_yawn.start_timestamp_ms
            if start_ts not in self._seen_yawn_starts:
                self._seen_yawn_starts.add(start_ts)
                self._total_possible_yawns += 1
        if result.head_nod_state.new_head_nod is not None:
            self._total_head_nods += 1

        current_state = result.classification.state
        state_changed = self._last_state is not None and current_state != self._last_state
        initial_state = self._last_state is None
        if initial_state or state_changed:
            self._alert_events.append(
                {
                    "timestamp_ms": ts,
                    "elapsed_sec": round(self.elapsed_ms() / 1000.0, 2),
                    "utc_time": datetime.now(timezone.utc).isoformat(),
                    "from_state": None if self._last_state is None else self._last_state.value,
                    "to_state": current_state.value,
                    "confidence": round(float(result.classification.confidence), 3),
                    "reason": result.classification.explanation,
                    "mode": "RULE_BASED",
                }
            )
        self._last_state = current_state

        should_log = (
            self._last_logged_ts_ms is None
            or state_changed
            or (ts - self._last_logged_ts_ms) >= self.sample_log_interval_ms
        )
        if should_log:
            self._last_logged_ts_ms = ts
            summary = result.window_summary
            ml_lbl = ml_prediction.predicted_label if ml_prediction is not None else None
            ml_prob = (
                _clean_float(ml_prediction.max_probability)
                if ml_prediction is not None and ml_prediction.sufficient_data
                else None
            )
            self._timeline_rows.append(
                {
                    "timestamp_ms": ts,
                    "elapsed_sec": round(self.elapsed_ms() / 1000.0, 2),
                    "face_detected": feats.face_detected,
                    "average_ear": _clean_float(feats.average_ear),
                    "left_ear": _clean_float(feats.left_ear),
                    "right_ear": _clean_float(feats.right_ear),
                    "mar": _clean_float(feats.mar),
                    "pitch": _clean_float(feats.pitch),
                    "yaw": _clean_float(feats.yaw),
                    "roll": _clean_float(feats.roll),
                    "perclos": _clean_float(summary.perclos),
                    "blink_count_window": int(summary.blink_count),
                    "cumulative_blinks": self._total_blinks,
                    "cumulative_yawns": self._total_possible_yawns,
                    "cumulative_nods": self._total_head_nods,
                    "cumulative_prolonged_closures": self._total_prolonged_closures,
                    "alertness_state": current_state.value,
                    "rule_confidence": round(float(result.classification.confidence), 3),
                    "explanation": result.classification.explanation,
                    "ml_predicted_label": ml_lbl,
                    "ml_max_probability": ml_prob,
                }
            )

    def finalize(self, stop_reason: str = "stopped_by_user") -> tuple[SessionSummary, list[dict[str, Any]]]:
        """Produce the immutable final SessionSummary and timeline rows."""
        end_utc = datetime.now(timezone.utc).isoformat()
        total_ms = self.elapsed_ms()
        total_tracked_ms = self._valid_face_ms + self._missing_face_ms

        obs_quality = (
            round(self._valid_face_ms / float(total_tracked_ms) * 100.0, 2)
            if total_tracked_ms > 0
            else None
        )

        total_state_ms = sum(self._state_durations_ms.values())
        state_pcts: dict[str, float] = {}
        for state_name, dur_ms in self._state_durations_ms.items():
            state_pcts[state_name] = (
                round(dur_ms / float(total_state_ms) * 100.0, 2)
                if total_state_ms > 0
                else 0.0
            )

        blink_rate: float | None = None
        if self._valid_face_ms >= 10_000:
            blink_rate = round(self._total_blinks / (self._valid_face_ms / 60_000.0), 2)

        summary = SessionSummary(
            schema_version=SESSION_SCHEMA_VERSION,
            session_id=self.session_id,
            start_time_utc=self.start_time_utc,
            end_time_utc=end_utc,
            total_duration_ms=total_ms,
            valid_observation_ms=self._valid_face_ms,
            missing_face_ms=self._missing_face_ms,
            observation_quality_pct=obs_quality,
            camera_index=self.camera_index,
            inference_mode=self.inference_mode,
            ml_model_name=self.ml_model_name,
            calibrated=self.calibrated,
            frames_processed=self.frames_processed,
            state_durations_ms=dict(self._state_durations_ms),
            state_percentages=state_pcts,
            total_blinks=self._total_blinks,
            blink_rate_per_min=blink_rate,
            possible_yawns=self._total_possible_yawns,
            head_nods=self._total_head_nods,
            prolonged_closures=self._total_prolonged_closures,
            alert_events=list(self._alert_events),
            stop_reason=stop_reason,
        )
        return summary, list(self._timeline_rows)


class CorruptedSessionError(ValueError):
    """Raised when saved session metadata or timeline CSV fails structural validation."""


_REQUIRED_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "session_id",
        "start_time_utc",
        "end_time_utc",
        "total_duration_ms",
        "valid_observation_ms",
        "missing_face_ms",
        "camera_index",
        "inference_mode",
        "frames_processed",
        "state_durations_ms",
        "state_percentages",
        "total_blinks",
        "possible_yawns",
        "head_nods",
        "prolonged_closures",
        "alert_events",
        "stop_reason",
    }
)


def _validate_summary_dict(payload: Any, expected_session_id: str | None = None) -> dict[str, Any]:
    """Validate persisted ``summary.json`` structure so corrupted files are rejected explicitly."""
    if not isinstance(payload, dict):
        raise CorruptedSessionError("Session summary JSON root must be an object.")

    missing = _REQUIRED_SUMMARY_KEYS - set(payload.keys())
    if missing:
        raise CorruptedSessionError(
            f"Session summary is missing required fields: {sorted(missing)}."
        )

    sid = str(payload.get("session_id", "")).strip()
    if not sid or not _SAFE_SESSION_ID_PATTERN.match(sid):
        raise CorruptedSessionError(f"Invalid session_id inside summary.json: {sid!r}.")
    if expected_session_id is not None and sid != expected_session_id:
        raise CorruptedSessionError(
            f"Session summary ID mismatch (expected {expected_session_id!r}, got {sid!r})."
        )

    if not isinstance(payload.get("state_durations_ms"), dict) or not isinstance(
        payload.get("state_percentages"), dict
    ):
        raise CorruptedSessionError("Session state breakdown fields must be objects.")

    if not isinstance(payload.get("alert_events"), list):
        raise CorruptedSessionError("Session 'alert_events' must be a list.")

    for int_key in (
        "total_duration_ms",
        "valid_observation_ms",
        "missing_face_ms",
        "camera_index",
        "frames_processed",
        "total_blinks",
        "possible_yawns",
        "head_nods",
        "prolonged_closures",
    ):
        val = payload.get(int_key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise CorruptedSessionError(
                f"Session summary field {int_key!r} must be a non-negative integer, got {val!r}."
            )

    return payload


class SessionStore:
    """Persistent file-based storage for monitoring sessions under ``outputs/sessions/``."""

    def __init__(self, sessions_dir: Path = SESSIONS_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        clean = str(session_id).strip()
        if not clean or not _SAFE_SESSION_ID_PATTERN.match(clean):
            raise ValueError(f"Invalid session_id: {session_id!r}.")
        return clean

    def _session_paths(self, session_id: str) -> tuple[Path, Path, Path]:
        safe_id = self._validate_session_id(session_id)
        folder = self.sessions_dir / safe_id
        return folder, folder / "summary.json", folder / "timeline.csv"

    def save_session(
        self,
        summary: SessionSummary,
        timeline_rows: list[dict[str, Any]],
    ) -> Path:
        """Persist summary.json and timeline.csv atomically without overwriting existing sessions."""
        folder, _summary_path, _timeline_path = self._session_paths(summary.session_id)
        if folder.exists():
            raise FileExistsError(
                f"Session directory already exists ({folder}); refusing to overwrite previous session."
            )

        staging = self.sessions_dir / f".{summary.session_id}.{uuid.uuid4().hex[:6]}.tmp"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            (staging / "summary.json").write_text(
                json.dumps(summary.to_dict(), indent=2),
                encoding="utf-8",
            )
            with (staging / "timeline.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(TIMELINE_COLUMNS))
                writer.writeheader()
                for row in timeline_rows:
                    serialized = {
                        col: ("" if row.get(col) is None else row.get(col))
                        for col in TIMELINE_COLUMNS
                    }
                    writer.writerow(serialized)

            if folder.exists():
                raise FileExistsError(
                    f"Session directory already exists ({folder}); refusing to overwrite previous session."
                )
            staging.replace(folder)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        return folder

    def list_sessions_report(self) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Return ``(valid_summaries_newest_first, corrupted_entries)`` without silent acceptance."""
        if not self.sessions_dir.exists():
            return [], []

        summaries: list[dict[str, Any]] = []
        corrupted: list[dict[str, str]] = []
        for entry in self.sessions_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            summary_path = entry / "summary.json"
            if not summary_path.is_file():
                corrupted.append({"session_id": entry.name, "error": "Missing summary.json."})
                continue
            try:
                raw = json.loads(summary_path.read_text(encoding="utf-8"))
                data = _validate_summary_dict(raw, expected_session_id=entry.name)
                summaries.append(data)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError, CorruptedSessionError) as exc:
                corrupted.append({"session_id": entry.name, "error": str(exc)})

        summaries.sort(key=lambda item: str(item.get("start_time_utc", "")), reverse=True)
        return summaries, corrupted

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return valid saved session summaries ordered newest-first."""
        valid, _corrupted = self.list_sessions_report()
        return valid

    def load_session(self, session_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Load and validate one session's summary dictionary and parsed timeline rows."""
        folder, summary_path, timeline_path = self._session_paths(session_id)
        if not folder.exists() or not summary_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")

        try:
            raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise CorruptedSessionError(
                f"Corrupted summary.json for session {session_id!r}: {exc}"
            ) from exc

        summary_data = _validate_summary_dict(raw_summary, expected_session_id=self._validate_session_id(session_id))

        if not timeline_path.is_file():
            raise CorruptedSessionError(
                f"Corrupted session {session_id!r}: missing timeline.csv."
            )

        timeline_rows: list[dict[str, Any]] = []
        try:
            with timeline_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != list(TIMELINE_COLUMNS):
                    raise CorruptedSessionError(
                        f"Corrupted timeline.csv header for session {session_id!r}: {reader.fieldnames!r}."
                    )
                for row in reader:
                    if None in row or any(row.get(col) is None for col in TIMELINE_COLUMNS):
                        raise CorruptedSessionError(
                            f"Corrupted timeline.csv column count in session {session_id!r}."
                        )
                    timeline_rows.append(_coerce_timeline_row(row))
        except CorruptedSessionError:
            raise
        except (csv.Error, UnicodeDecodeError, ValueError, TypeError, OSError) as exc:
            raise CorruptedSessionError(
                f"Corrupted timeline.csv in session {session_id!r}: {exc}"
            ) from exc

        return summary_data, timeline_rows

    def read_session_json_bytes(self, session_id: str) -> bytes:
        """Return validated JSON report (summary + timeline) bytes for download export."""
        summary_data, timeline_rows = self.load_session(session_id)
        payload = {"summary": summary_data, "timeline": timeline_rows}
        return json.dumps(payload, indent=2).encode("utf-8")

    def read_session_csv_bytes(self, session_id: str) -> bytes:
        """Validate session integrity and return raw timeline CSV bytes for download export."""
        _folder, _summary_path, timeline_path = self._session_paths(session_id)
        self.load_session(session_id)
        return timeline_path.read_bytes()


def _coerce_timeline_row(row: dict[str, str]) -> dict[str, Any]:
    """Parse numeric and boolean timeline CSV fields cleanly, keeping empty cells as None."""
    float_cols = {
        "elapsed_sec",
        "average_ear",
        "left_ear",
        "right_ear",
        "mar",
        "pitch",
        "yaw",
        "roll",
        "perclos",
        "rule_confidence",
        "ml_max_probability",
    }
    int_cols = {
        "timestamp_ms",
        "blink_count_window",
        "cumulative_blinks",
        "cumulative_yawns",
        "cumulative_nods",
        "cumulative_prolonged_closures",
    }

    parsed: dict[str, Any] = {}
    for col in TIMELINE_COLUMNS:
        raw = row.get(col, "")
        if raw == "" or raw is None:
            parsed[col] = None
        elif col == "face_detected":
            parsed[col] = raw.strip().lower() == "true"
        elif col in int_cols:
            parsed[col] = int(float(raw))
        elif col in float_cols:
            parsed[col] = float(raw)
        else:
            parsed[col] = raw
    return parsed
