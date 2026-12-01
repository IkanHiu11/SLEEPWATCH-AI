"""Isolated calibration pilot acquisition engine with monotonic timestamp auditing and failure recovery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable
import uuid

import cv2
import numpy as np

from sleepwatch import __version__ as APP_VERSION
from sleepwatch.calibration import CalibrationState, NeutralCalibrator
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_MIN_SAMPLES,
    FaceLandmarkerConfig,
)
from sleepwatch.face_landmarker import FaceLandmarkerOutput, FaceLandmarkerWrapper, draw_face_landmarks
from sleepwatch.features import FeatureExtractor, FrameFeatures
from sleepwatch.video_io import VideoFrame, VideoInput

from scripts.calibration_pilot.analyzer import (
    TimestampAuditTracker,
    TimestampEvaluation,
    analyze_measurements,
    analyze_pilot_corpus,
    render_recording_quality_markdown,
)
from scripts.calibration_pilot.models import (
    CaptureCondition,
    CaptureStatus,
    DEFAULT_PILOT_CONTINUOUS_DROPOUT_FLAG_MS,
    NON_CLINICAL_PILOT_NOTICE,
    PARTICIPANT_INSTRUCTIONS,
    PILOT_FEATURE_SCHEMA_VERSION,
    PILOT_SCHEMA_VERSION,
    PilotCaptureConfig,
    PilotRecordingMetadata,
    RawObservationRecord,
    TimestampStatus,
)
from scripts.calibration_pilot.storage import DEFAULT_PILOT_OUTPUT_DIR, PilotStorage


class PilotAcquisitionError(RuntimeError):
    """Raised when pilot camera acquisition encounters a startup or device error."""


class PilotAcquisitionStateError(PilotAcquisitionError):
    """Raised on invalid start/stop lifecycle transitions."""


@dataclass(frozen=True)
class SyntheticFrameSample:
    """Test/replay input bundling a raw timestamp with precomputed landmarks or features."""

    raw_timestamp_ms: Any
    features: FrameFeatures | None = None
    detection: FaceLandmarkerOutput | None = None
    frame_width: int = 640
    frame_height: int = 480
    num_faces: int = 1


def _encode_jpeg_frame(bgr_frame: np.ndarray, quality: int = 80) -> bytes | None:
    ok, encoded = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return encoded.tobytes()


def _is_finite_pos(value: float | None, *, allow_zero: bool = False) -> bool:
    if value is None:
        return False
    num = float(value)
    if not math.isfinite(num):
        return False
    return num >= 0.0 if allow_zero else num > 0.0


def _classify_tracking_quality(
    *,
    ts_eval: TimestampEvaluation,
    face_detected: bool,
    num_faces: int,
    measurement_valid: bool,
) -> str:
    if ts_eval.status != TimestampStatus.VALID:
        return f"timestamp_{ts_eval.status.value}"
    if not face_detected:
        return "no_face"
    if num_faces > 1:
        return "multi_face_warning" if measurement_valid else "multi_face_partial"
    if not measurement_valid:
        return "partial_landmarks"
    return "good"


def _evaluate_observation(
    *,
    obs_index: int,
    raw_timestamp_ms: Any,
    features: FrameFeatures,
    num_faces: int,
    ts_tracker: TimestampAuditTracker,
    shadow_calibrator: NeutralCalibrator,
    started_shadow: list[bool],
) -> RawObservationRecord:
    """Audit timestamp, extract derived validity flags, and run read-only shadow gating."""
    ts_eval = ts_tracker.evaluate(raw_timestamp_ms)

    eye_valid = _is_finite_pos(features.left_ear) and _is_finite_pos(features.right_ear) and _is_finite_pos(features.average_ear)
    mouth_valid = _is_finite_pos(features.mar, allow_zero=True)
    pose_valid = (
        features.pitch is not None
        and features.yaw is not None
        and features.roll is not None
        and math.isfinite(float(features.pitch))
        and math.isfinite(float(features.yaw))
        and math.isfinite(float(features.roll))
    )
    measurement_valid = (
        ts_eval.status == TimestampStatus.VALID
        and bool(features.face_detected)
        and eye_valid
        and mouth_valid
        and pose_valid
    )
    tracking_quality = _classify_tracking_quality(
        ts_eval=ts_eval,
        face_detected=bool(features.face_detected),
        num_faces=num_faces,
        measurement_valid=measurement_valid,
    )

    if ts_eval.status != TimestampStatus.VALID or ts_eval.analysis_timestamp_ms is None:
        cand_accepted = False
        cand_rejected = True
        cand_reason = f"Timestamp excluded ({ts_eval.status.value})"
    else:
        if not started_shadow[0]:
            shadow_calibrator.start(start_timestamp_ms=ts_eval.analysis_timestamp_ms)
            started_shadow[0] = True
        # Ensure FrameFeatures timestamp reflects validated monotonic analysis timestamp
        aligned_features = FrameFeatures(
            timestamp_ms=ts_eval.analysis_timestamp_ms,
            face_detected=features.face_detected,
            left_ear=features.left_ear,
            right_ear=features.right_ear,
            average_ear=features.average_ear,
            mar=features.mar,
            pitch=features.pitch,
            yaw=features.yaw,
            roll=features.roll,
        )
        cand_accepted = bool(shadow_calibrator.add_sample(aligned_features))
        cand_rejected = not cand_accepted
        cand_reason = "" if cand_accepted else (shadow_calibrator.last_rejection_reason or "Rejected")

    return RawObservationRecord(
        observation_index=obs_index,
        raw_timestamp_ms=ts_eval.raw_timestamp_ms,
        analysis_timestamp_ms=ts_eval.analysis_timestamp_ms,
        elapsed_ms=ts_eval.elapsed_ms,
        timestamp_status=ts_eval.status.value,
        timestamp_disposition=ts_eval.disposition,
        frame_gap_ms=ts_eval.frame_gap_ms,
        face_detected=bool(features.face_detected),
        num_faces=int(num_faces),
        ear=float(features.average_ear) if _is_finite_pos(features.average_ear) else None,
        left_ear=float(features.left_ear) if _is_finite_pos(features.left_ear) else None,
        right_ear=float(features.right_ear) if _is_finite_pos(features.right_ear) else None,
        mar=float(features.mar) if _is_finite_pos(features.mar, allow_zero=True) else None,
        pitch=float(features.pitch) if features.pitch is not None and math.isfinite(float(features.pitch)) else None,
        yaw=float(features.yaw) if features.yaw is not None and math.isfinite(float(features.yaw)) else None,
        roll=float(features.roll) if features.roll is not None and math.isfinite(float(features.roll)) else None,
        eye_valid=eye_valid,
        mouth_valid=mouth_valid,
        pose_valid=pose_valid,
        measurement_valid=measurement_valid,
        tracking_quality=tracking_quality,
        candidate_accepted=cand_accepted,
        candidate_rejected=cand_rejected,
        candidate_rejection_reason=cand_reason,
    )


def _finalize_and_persist_capture(
    *,
    storage: PilotStorage,
    config: PilotCaptureConfig,
    observations: list[RawObservationRecord],
    ts_tracker: TimestampAuditTracker,
    shadow_calibrator: NeutralCalibrator,
    started_utc: str,
    ended_utc: str,
    timestamp_source: str,
    reported_camera_fps: float | None,
    capture_status: CaptureStatus,
    failure_reason: str | None,
    staged_raw_video_path: Path | None,
    raw_video_filename: str | None,
) -> tuple[Path, PilotRecordingMetadata, dict[str, Any]]:
    cand_eval = shadow_calibrator.evaluate()
    cand_ref = {
        "note": "Read-only diagnostic using unchanged production Phase 4.1.8 NeutralCalibrator; does NOT gate pilot saving.",
        "state": cand_eval.state.value,
        "reason": cand_eval.reason,
        "accepted_count": cand_eval.accepted_count,
        "rejected_count": cand_eval.rejected_count,
        "outlier_rejected_count": cand_eval.outlier_rejected_count,
        "acceptance_ratio": cand_eval.acceptance_ratio,
        "rejection_counts": cand_eval.rejection_counts,
        "quality_metrics": {
            k: v
            for k, v in cand_eval.quality_metrics.items()
            if k in {"face_detection_ratio", "elapsed_seconds", "max_pose_iqr_deg", "failed_checks", "top_rejection_cause"}
        },
        "candidate_baseline_median_ear": (
            round(cand_eval.baseline.ear, 6) if cand_eval.baseline is not None else None
        ),
    }

    valid_ts_obs = [o for o in observations if o.timestamp_status == TimestampStatus.VALID.value and o.analysis_timestamp_ms is not None]
    if len(valid_ts_obs) >= 2:
        t0 = int(valid_ts_obs[0].analysis_timestamp_ms)  # type: ignore[arg-type]
        t1 = int(valid_ts_obs[-1].analysis_timestamp_ms)  # type: ignore[arg-type]
        observed_dur_sec = max(0.0, (t1 - t0) / 1000.0)
        eff_fps = round((len(valid_ts_obs) - 1) / observed_dur_sec, 3) if observed_dur_sec > 0.0 else None
    else:
        observed_dur_sec = 0.0
        eff_fps = None

    privacy_dict = config.privacy.to_dict()
    privacy_dict["raw_video_filename"] = raw_video_filename if staged_raw_video_path is not None else None

    prelim_meta = PilotRecordingMetadata(
        pilot_schema_version=PILOT_SCHEMA_VERSION,
        recording_uuid=uuid.uuid4().hex,
        unique_recording_key=config.unique_recording_key,
        participant_id=config.participant_id,
        session_id=config.session_id,
        recording_id=config.recording_id,
        pilot_stage=config.pilot_stage.value,
        capture_condition=config.capture_condition.value,
        camera_setup_id=config.camera_setup_id,
        camera_position_tag=config.camera_position_tag,
        lighting_condition=config.lighting_condition,
        glasses_worn=config.glasses_worn,
        camera_index=config.camera_index,
        frame_width=config.frame_width,
        frame_height=config.frame_height,
        reported_camera_fps=reported_camera_fps,
        target_duration_sec=config.target_duration_sec,
        observed_duration_sec=round(observed_dur_sec, 3),
        sampling_cadence_target_fps=config.target_fps_cadence,
        effective_fps=eff_fps,
        application_version=APP_VERSION,
        feature_schema_version=PILOT_FEATURE_SCHEMA_VERSION,
        calibration_schema_version=CALIBRATION_SCHEMA_VERSION,
        timestamp_source=timestamp_source,
        capture_started_utc=started_utc,
        capture_ended_utc=ended_utc,
        capture_status=capture_status.value,
        capture_failure_reason=failure_reason,
        total_observations=len(observations),
        valid_timestamp_count=len(valid_ts_obs),
        timestamp_anomaly_counts=dict(ts_tracker.anomaly_counts),
        valid_measurement_count=sum(1 for o in valid_ts_obs if o.measurement_valid),
        face_detected_count=sum(1 for o in valid_ts_obs if o.face_detected),
        candidate_calibration_reference=cand_ref,
        privacy=privacy_dict,
        stage_b_review_acknowledged=config.stage_b_review_acknowledged,
        setup_notes=config.setup_notes,
    )

    meta_dict = prelim_meta.to_dict()
    quality_report = analyze_measurements(
        observations,
        meta_dict,
        max_frame_gap_flag_ms=config.max_frame_gap_flag_ms,
    )

    # Upgrade COMPLETED to COMPLETED_WITH_WARNINGS if exploratory quality flags exist
    final_status = capture_status
    if capture_status == CaptureStatus.COMPLETED and quality_report["exploratory_flags"]:
        final_status = CaptureStatus.COMPLETED_WITH_WARNINGS
        prelim_meta = PilotRecordingMetadata(
            **{
                **prelim_meta.__dict__,
                "capture_status": final_status.value,
            }
        )
        quality_report["recording"]["capture_status"] = final_status.value

    report_md = render_recording_quality_markdown(quality_report)
    saved_dir = storage.save_recording_bundle(
        metadata=prelim_meta,
        observations=observations,
        quality_report=quality_report,
        quality_report_markdown=report_md,
        staged_raw_video_path=staged_raw_video_path,
    )
    analyze_pilot_corpus(storage.root_dir, reanalyze_recordings=False)
    return saved_dir, prelim_meta, quality_report


def run_stream_pilot_capture(
    samples: Iterable[SyntheticFrameSample | FrameFeatures],
    *,
    config: PilotCaptureConfig,
    pilot_dir: str | Path = DEFAULT_PILOT_OUTPUT_DIR,
    timestamp_source: str = "synthetic_stream_ms",
    reported_fps: float | None = None,
    stop_at_target_duration: bool = True,
    early_stop_after_n: int | None = None,
    simulate_failure_after_n: int | None = None,
    simulated_failure_reason: str = "Simulated stream disconnect during capture.",
) -> dict[str, Any]:
    """Deterministic synchronous capture pathway for tests and offline feature-stream replay."""
    storage = PilotStorage(pilot_dir)
    storage.ensure_root()
    storage.assert_unique_recording(config.participant_id, config.session_id, config.recording_id)

    extractor = FeatureExtractor()
    ts_tracker = TimestampAuditTracker()
    shadow_calibrator = NeutralCalibrator(
        target_duration_sec=config.target_duration_sec,
        min_samples=DEFAULT_CALIBRATION_MIN_SAMPLES,
        calibration_source="pilot_shadow_diagnostic",
    )
    started_shadow = [False]
    observations: list[RawObservationRecord] = []
    started_utc = datetime.now(timezone.utc).isoformat()

    capture_status = CaptureStatus.COMPLETED
    failure_reason: str | None = None
    target_ms = int(round(config.target_duration_sec * 1000.0))

    for idx, item in enumerate(samples):
        if early_stop_after_n is not None and idx >= early_stop_after_n:
            capture_status = CaptureStatus.STOPPED_EARLY
            break
        if simulate_failure_after_n is not None and idx >= simulate_failure_after_n:
            capture_status = CaptureStatus.FAILED
            failure_reason = simulated_failure_reason
            break

        if isinstance(item, FrameFeatures):
            raw_ts: Any = item.timestamp_ms
            feats = item
            num_faces = 1 if item.face_detected else 0
        else:
            raw_ts = item.raw_timestamp_ms
            if item.features is not None:
                feats = item.features
                num_faces = item.num_faces if feats.face_detected else 0
            elif item.detection is not None:
                feats = extractor.extract(
                    item.detection,
                    frame_width=item.frame_width,
                    frame_height=item.frame_height,
                )
                num_faces = item.detection.num_faces
            else:
                raise ValueError("SyntheticFrameSample must supply either features or detection.")

        record = _evaluate_observation(
            obs_index=len(observations),
            raw_timestamp_ms=raw_ts,
            features=feats,
            num_faces=num_faces,
            ts_tracker=ts_tracker,
            shadow_calibrator=shadow_calibrator,
            started_shadow=started_shadow,
        )
        observations.append(record)

        if (
            stop_at_target_duration
            and record.elapsed_ms is not None
            and record.elapsed_ms >= target_ms
        ):
            break

    ended_utc = datetime.now(timezone.utc).isoformat()
    saved_dir, meta, quality_report = _finalize_and_persist_capture(
        storage=storage,
        config=config,
        observations=observations,
        ts_tracker=ts_tracker,
        shadow_calibrator=shadow_calibrator,
        started_utc=started_utc,
        ended_utc=ended_utc,
        timestamp_source=timestamp_source,
        reported_camera_fps=reported_fps,
        capture_status=capture_status,
        failure_reason=failure_reason,
        staged_raw_video_path=None,
        raw_video_filename=None,
    )
    return {
        "recording_dir": str(saved_dir),
        "metadata": meta.to_dict(),
        "quality_report": quality_report,
    }


class PilotAcquisitionService:
    """Background webcam/video acquisition service completely isolated from production MonitoringService."""

    def __init__(
        self,
        pilot_dir: str | Path = DEFAULT_PILOT_OUTPUT_DIR,
        *,
        landmarker_config: FaceLandmarkerConfig | None = None,
        video_factory: Callable[[int | Path, int, int], Any] | None = None,
        landmarker_factory: Callable[[FaceLandmarkerConfig], Any] | None = None,
    ) -> None:
        self.storage = PilotStorage(pilot_dir)
        self.storage.ensure_root()
        self.landmarker_config = landmarker_config or FaceLandmarkerConfig()
        self._video_factory = video_factory
        self._landmarker_factory = landmarker_factory

        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._stop_reason_requested: str | None = None
        self._worker_thread: threading.Thread | None = None

        self._status: str = "IDLE"
        self._last_error: str | None = None
        self._camera_connected: bool = False
        self._active_key: str | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_seq: int = 0
        self._live_snapshot: dict[str, Any] = self._idle_snapshot()
        self._last_completed_bundle: dict[str, Any] | None = None

    def _idle_snapshot(self) -> dict[str, Any]:
        return {
            "status": "IDLE",
            "camera_connected": False,
            "active_recording_key": None,
            "elapsed_sec": 0.0,
            "target_duration_sec": 30.0,
            "time_progress_ratio": 0.0,
            "sample_progress_ratio": 0.0,
            "overall_progress_ratio": 0.0,
            "fps": 0.0,
            "total_observations": 0,
            "valid_measurement_count": 0,
            "face_detected": None,
            "num_faces": 0,
            "tracking_quality": "idle",
            "ear": None,
            "left_ear": None,
            "right_ear": None,
            "mar": None,
            "pitch": None,
            "yaw": None,
            "roll": None,
            "timestamp_anomalies": {"duplicate": 0, "non_monotonic": 0, "invalid": 0},
            "candidate_progress": None,
            "instructions": list(PARTICIPANT_INSTRUCTIONS),
            "non_medical_notice": NON_CLINICAL_PILOT_NOTICE,
            "last_error": None,
            "last_completed_recording": None,
        }

    def is_streaming_active(self) -> bool:
        with self._state_lock:
            return self._status in {"STARTING", "CAPTURING"}

    def get_latest_jpeg(self) -> tuple[int, bytes | None]:
        with self._state_lock:
            return self._latest_jpeg_seq, self._latest_jpeg

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            snap = dict(self._live_snapshot)
            snap["status"] = self._status
            snap["camera_connected"] = self._camera_connected
            snap["active_recording_key"] = self._active_key
            snap["last_error"] = self._last_error
            snap["last_completed_recording"] = self._last_completed_bundle
            return snap

    def start_capture(
        self,
        config: PilotCaptureConfig,
        *,
        video_source: int | Path | None = None,
    ) -> str:
        """Validate identifiers, enforce uniqueness, open capture safely, and begin background logging."""
        with self._lifecycle_lock:
            if self._status in {"STARTING", "CAPTURING", "STOPPING"}:
                raise PilotAcquisitionStateError("A pilot recording is already in progress.")

            self.storage.assert_unique_recording(
                config.participant_id,
                config.session_id,
                config.recording_id,
            )

            source = video_source if video_source is not None else (
                0 if config.camera_index is None else config.camera_index
            )
            is_webcam = isinstance(source, int)
            timestamp_source = "monotonic_clock_ms" if is_webcam else "video_stream_ms"

            with self._state_lock:
                self._status = "STARTING"
                self._last_error = None
                self._camera_connected = False
                self._active_key = config.unique_recording_key
                self._stop_reason_requested = None
                self._latest_jpeg = None
                self._live_snapshot = {
                    **self._idle_snapshot(),
                    "status": "STARTING",
                    "target_duration_sec": config.target_duration_sec,
                    "capture_condition": config.capture_condition.value,
                    "pilot_stage": config.pilot_stage.value,
                }

            video = (
                self._video_factory(source, config.frame_width, config.frame_height)
                if self._video_factory is not None
                else VideoInput(source=source, width=config.frame_width, height=config.frame_height)
            )
            landmarker = None
            try:
                video.open()
                landmarker = (
                    self._landmarker_factory(self.landmarker_config)
                    if self._landmarker_factory is not None
                    else FaceLandmarkerWrapper(self.landmarker_config)
                )
            except Exception as exc:
                if landmarker is not None:
                    landmarker.close()
                video.close()
                # Persist auditable failed capture record cleanly so retries get next R00x ID safely
                now_utc = datetime.now(timezone.utc).isoformat()
                ts_tracker = TimestampAuditTracker()
                shadow = NeutralCalibrator(target_duration_sec=config.target_duration_sec)
                try:
                    saved_dir, meta, q_rep = _finalize_and_persist_capture(
                        storage=self.storage,
                        config=config,
                        observations=[],
                        ts_tracker=ts_tracker,
                        shadow_calibrator=shadow,
                        started_utc=now_utc,
                        ended_utc=now_utc,
                        timestamp_source=timestamp_source,
                        reported_camera_fps=None,
                        capture_status=CaptureStatus.FAILED,
                        failure_reason=str(exc),
                        staged_raw_video_path=None,
                        raw_video_filename=None,
                    )
                    failed_bundle = {"recording_dir": str(saved_dir), "metadata": meta.to_dict(), "quality_report": q_rep}
                except Exception:
                    failed_bundle = None

                with self._state_lock:
                    self._status = "ERROR"
                    self._camera_connected = False
                    self._active_key = None
                    self._last_error = str(exc)
                    if failed_bundle is not None:
                        self._last_completed_bundle = failed_bundle
                raise PilotAcquisitionError(str(exc)) from exc

            self._stop_event.clear()
            with self._state_lock:
                self._status = "CAPTURING"
                self._camera_connected = True

            worker = threading.Thread(
                target=self._capture_loop,
                args=(config, video, landmarker, is_webcam, timestamp_source),
                name=f"PilotCapture-{config.unique_recording_key}",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
            return config.unique_recording_key

    def stop_capture(self, *, abort: bool = False, timeout_sec: float = 5.0) -> dict[str, Any] | None:
        """Stop active pilot capture safely at any time and return saved summary bundle."""
        with self._lifecycle_lock:
            worker = self._worker_thread
            if worker is None or not worker.is_alive():
                self._worker_thread = None
                return self._last_completed_bundle

            with self._state_lock:
                self._status = "STOPPING"
                self._stop_reason_requested = CaptureStatus.ABORTED.value if abort else CaptureStatus.STOPPED_EARLY.value
            self._stop_event.set()
            worker.join(timeout=timeout_sec)
            self._worker_thread = None
            return self._last_completed_bundle

    def _capture_loop(
        self,
        config: PilotCaptureConfig,
        video: Any,
        landmarker: Any,
        is_webcam: bool,
        timestamp_source: str,
    ) -> None:
        extractor = FeatureExtractor()
        ts_tracker = TimestampAuditTracker()
        shadow_calibrator = NeutralCalibrator(
            target_duration_sec=config.target_duration_sec,
            min_samples=DEFAULT_CALIBRATION_MIN_SAMPLES,
            calibration_source="pilot_shadow_diagnostic",
        )
        started_shadow = [False]
        observations: list[RawObservationRecord] = []
        started_utc = datetime.now(timezone.utc).isoformat()
        reported_fps = float(getattr(video, "fps", 0.0) or 0.0) or None

        staged_video_path: Path | None = None
        raw_writer: Any = None
        raw_video_fname = "raw_capture.avi"
        if config.privacy.record_raw_video and config.privacy.consent_confirmed:
            staging_root = self.storage.ensure_root() / ".raw_staging"
            staging_root.mkdir(parents=True, exist_ok=True)
            staged_video_path = staging_root / f"{config.unique_recording_key}_{uuid.uuid4().hex[:6]}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            fps_out = reported_fps if reported_fps and reported_fps > 0 else 15.0
            raw_writer = cv2.VideoWriter(
                str(staged_video_path),
                fourcc,
                fps_out,
                (config.frame_width, config.frame_height),
            )

        target_ms = int(round(config.target_duration_sec * 1000.0))
        min_frame_interval_s = (
            (1.0 / config.target_fps_cadence) if config.target_fps_cadence else 0.0
        )
        last_processed_wall = 0.0
        prev_tick = time.perf_counter()
        smoothed_fps = 0.0
        last_jpeg_wall = 0.0
        capture_status = CaptureStatus.COMPLETED
        failure_reason: str | None = None

        try:
            while not self._stop_event.is_set():
                try:
                    frame: VideoFrame | None = video.read()
                except Exception as exc:
                    capture_status = CaptureStatus.FAILED
                    failure_reason = f"Camera read error: {exc}"
                    break

                if frame is None:
                    if self._stop_event.is_set():
                        capture_status = (
                            CaptureStatus.ABORTED
                            if self._stop_reason_requested == CaptureStatus.ABORTED.value
                            else CaptureStatus.STOPPED_EARLY
                        )
                    elif is_webcam:
                        capture_status = CaptureStatus.FAILED
                        failure_reason = "Webcam disconnected or returned empty frame during capture."
                    else:
                        # Recorded video ended naturally
                        if observations and observations[-1].elapsed_ms is not None and observations[-1].elapsed_ms >= target_ms:
                            capture_status = CaptureStatus.COMPLETED
                        else:
                            capture_status = CaptureStatus.COMPLETED
                    break

                now_tick = time.perf_counter()
                if min_frame_interval_s > 0.0 and last_processed_wall > 0.0:
                    if (now_tick - last_processed_wall) < min_frame_interval_s:
                        continue
                last_processed_wall = now_tick

                dt = now_tick - prev_tick
                prev_tick = now_tick
                instant_fps = (1.0 / dt) if dt > 0 else 0.0
                smoothed_fps = instant_fps if smoothed_fps == 0.0 else (0.85 * smoothed_fps + 0.15 * instant_fps)

                if raw_writer is not None and frame.bgr_frame is not None:
                    resized = (
                        frame.bgr_frame
                        if frame.bgr_frame.shape[:2] == (config.frame_height, config.frame_width)
                        else cv2.resize(frame.bgr_frame, (config.frame_width, config.frame_height))
                    )
                    raw_writer.write(resized)

                try:
                    detection = landmarker.detect_video(frame.rgb_frame, frame.timestamp_ms)
                    features = extractor.extract(
                        detection,
                        frame_width=frame.width,
                        frame_height=frame.height,
                    )
                except Exception as exc:
                    capture_status = CaptureStatus.FAILED
                    failure_reason = f"Landmark/feature processing error: {exc}"
                    break

                record = _evaluate_observation(
                    obs_index=len(observations),
                    raw_timestamp_ms=frame.timestamp_ms,
                    features=features,
                    num_faces=detection.num_faces,
                    ts_tracker=ts_tracker,
                    shadow_calibrator=shadow_calibrator,
                    started_shadow=started_shadow,
                )
                observations.append(record)

                if (now_tick - last_jpeg_wall) >= (1.0 / 15.0) and frame.bgr_frame is not None:
                    try:
                        annotated = draw_face_landmarks(
                            frame.bgr_frame,
                            detection,
                            draw_tesselation=False,
                            draw_contours=True,
                            draw_irises=True,
                        )
                        jpeg = _encode_jpeg_frame(annotated)
                    except Exception:
                        jpeg = _encode_jpeg_frame(frame.bgr_frame)
                    if jpeg is not None:
                        with self._state_lock:
                            self._latest_jpeg = jpeg
                            self._latest_jpeg_seq += 1
                    last_jpeg_wall = now_tick

                elapsed_sec = (record.elapsed_ms / 1000.0) if record.elapsed_ms is not None else 0.0
                cand_prog = shadow_calibrator.progress_status(record.analysis_timestamp_ms).to_dict()
                with self._state_lock:
                    self._live_snapshot = {
                        **self._live_snapshot,
                        "status": self._status,
                        "camera_connected": True,
                        "elapsed_sec": round(elapsed_sec, 2),
                        "target_duration_sec": config.target_duration_sec,
                        "time_progress_ratio": round(min(1.0, elapsed_sec / config.target_duration_sec), 4),
                        "sample_progress_ratio": cand_prog["sample_progress_ratio"],
                        "overall_progress_ratio": cand_prog["overall_progress_ratio"],
                        "fps": round(smoothed_fps, 1),
                        "total_observations": len(observations),
                        "valid_measurement_count": sum(1 for o in observations if o.measurement_valid),
                        "face_detected": record.face_detected,
                        "num_faces": record.num_faces,
                        "tracking_quality": record.tracking_quality,
                        "ear": None if record.ear is None else round(record.ear, 4),
                        "left_ear": None if record.left_ear is None else round(record.left_ear, 4),
                        "right_ear": None if record.right_ear is None else round(record.right_ear, 4),
                        "mar": None if record.mar is None else round(record.mar, 4),
                        "pitch": None if record.pitch is None else round(record.pitch, 1),
                        "yaw": None if record.yaw is None else round(record.yaw, 1),
                        "roll": None if record.roll is None else round(record.roll, 1),
                        "timestamp_anomalies": dict(ts_tracker.anomaly_counts),
                        "candidate_progress": cand_prog,
                    }

                if record.elapsed_ms is not None and record.elapsed_ms >= target_ms:
                    capture_status = CaptureStatus.COMPLETED
                    break

            if self._stop_event.is_set() and capture_status == CaptureStatus.COMPLETED:
                capture_status = (
                    CaptureStatus.ABORTED
                    if self._stop_reason_requested == CaptureStatus.ABORTED.value
                    else CaptureStatus.STOPPED_EARLY
                )
        finally:
            if raw_writer is not None:
                raw_writer.release()
            try:
                video.close()
            finally:
                try:
                    landmarker.close()
                except Exception:
                    pass

        ended_utc = datetime.now(timezone.utc).isoformat()
        final_raw_path = staged_video_path
        final_raw_name = raw_video_fname if staged_video_path is not None and staged_video_path.is_file() else None
        if final_raw_name is None:
            final_raw_path = None

        saved_dir, meta, quality_report = _finalize_and_persist_capture(
            storage=self.storage,
            config=config,
            observations=observations,
            ts_tracker=ts_tracker,
            shadow_calibrator=shadow_calibrator,
            started_utc=started_utc,
            ended_utc=ended_utc,
            timestamp_source=timestamp_source,
            reported_camera_fps=reported_fps,
            capture_status=capture_status,
            failure_reason=failure_reason,
            staged_raw_video_path=final_raw_path,
            raw_video_filename=final_raw_name,
        )
        staging_root = self.storage.root_dir / ".raw_staging"
        if staging_root.is_dir() and not any(staging_root.iterdir()):
            staging_root.rmdir()

        bundle = {
            "recording_dir": str(saved_dir),
            "metadata": meta.to_dict(),
            "quality_report": quality_report,
        }
        with self._state_lock:
            self._camera_connected = False
            self._active_key = None
            self._latest_jpeg = None
            self._last_completed_bundle = bundle
            self._last_error = failure_reason
            self._status = "ERROR" if capture_status == CaptureStatus.FAILED else "IDLE"
