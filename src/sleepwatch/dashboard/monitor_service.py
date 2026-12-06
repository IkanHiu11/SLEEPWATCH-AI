"""Non-blocking background monitoring service reusing Phase 1–4 pipelines."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from sleepwatch.audio import (
    AlertStateManager,
    AudioBackend,
    AudioEngine,
    DEFAULT_SPEECH_UNAVAILABLE_REASON,
    SpeechAnnouncer,
)
from sleepwatch.calibration import CalibrationBaseline, CalibrationError, CalibrationState, load_calibration
from sleepwatch.classification import AlertnessState
from sleepwatch.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CAMERA_INDEX,
    ML_MODELS_DIR,
    SleepWatchConfig,
    VideoConfig,
    validate_audio_volume,
    validate_non_negative_ms,
)
from sleepwatch.dashboard.session_store import (
    NON_MEDICAL_NOTICE,
    SessionRecorder,
    SessionStore,
    SessionSummary,
    generate_session_id,
)
from sleepwatch.face_landmarker import FaceLandmarkerWrapper, draw_face_landmarks
from sleepwatch.features import FeatureExtractor, FrameFeatures
from sleepwatch.ml.predictor import MLPredictionResult, MLPredictor
from sleepwatch.temporal import TemporalAnalysisPipeline, TemporalPipelineResult
from sleepwatch.video_io import VideoInput, VideoInputError


class MonitoringError(RuntimeError):
    """Base error for dashboard monitoring lifecycle failures."""


class MonitoringStateError(MonitoringError):
    """Raised on invalid state transitions such as starting a second active session."""


def discover_available_ml_models(
    models_dir: Path = ML_MODELS_DIR,
    ml_config: Any | None = None,
) -> list[str]:
    """Return sorted names of valid, schema-compatible ML models under ``models/ml/``."""
    root = Path(models_dir)
    if not root.exists():
        return []

    valid_models: list[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        predictor = MLPredictor.try_from_saved_model(
            model_name=entry.name,
            models_dir=root,
            ml_config=ml_config,
        )
        if predictor is not None:
            valid_models.append(entry.name)
    return valid_models


@dataclass(frozen=True)
class CalibrationStatus:
    """Read-only summary of the user's neutral calibration profile."""

    loaded: bool
    path: str
    message: str
    baseline: dict[str, Any] | None = None
    state: str = CalibrationState.NOT_STARTED.value


def inspect_calibration_status(calibration_path: Path = DEFAULT_CALIBRATION_PATH) -> CalibrationStatus:
    """Inspect existing calibration JSON without altering calibration formulas."""
    try:
        baseline: CalibrationBaseline = load_calibration(calibration_path)
        return CalibrationStatus(
            loaded=True,
            path=str(calibration_path),
            message=f"Loaded neutral baseline ({baseline.sample_count} samples)",
            state=baseline.quality_status,
            baseline={
                "ear": round(baseline.ear, 4),
                "mar": round(baseline.mar, 4),
                "pitch": round(baseline.pitch, 2),
                "yaw": round(baseline.yaw, 2),
                "roll": round(baseline.roll, 2),
                "calibrated_at_utc": baseline.calibrated_at_utc,
                "calibration_source": baseline.calibration_source,
                "quality_status": baseline.quality_status,
                "confidence": baseline.confidence,
            },
        )
    except FileNotFoundError:
        return CalibrationStatus(
            loaded=False,
            path=str(calibration_path),
            message="No calibration file found; Phase 3 fallback thresholds active.",
            baseline=None,
            state=CalibrationState.NOT_STARTED.value,
        )
    except CalibrationError as exc:
        return CalibrationStatus(
            loaded=False,
            path=str(calibration_path),
            message=f"Calibration file invalid ({exc}); fallback thresholds active.",
            baseline=None,
            state=CalibrationState.REJECTED.value,
        )


def _encode_jpeg_frame(bgr_frame: np.ndarray, quality: int = 80) -> bytes | None:
    ok, encoded = cv2.imencode(
        ".jpg",
        bgr_frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    return encoded.tobytes() if ok else None


class MonitoringService:
    """Thread-safe controller running a single camera + Phase 1–4 pipeline in the background."""

    def __init__(
        self,
        config: SleepWatchConfig | None = None,
        session_store: SessionStore | None = None,
        calibration_path: Path = DEFAULT_CALIBRATION_PATH,
        ml_models_dir: Path = ML_MODELS_DIR,
        video_factory: Callable[[int], Any] | None = None,
        landmarker_factory: Callable[[Any], Any] | None = None,
        capture_probe_factory: Callable[[int], Any] | None = None,
        ml_inference_interval_ms: int | None = None,
        alert_manager: AlertStateManager | None = None,
        audio_backend: AudioBackend | None = None,
        speech_announcer: SpeechAnnouncer | None = None,
    ) -> None:
        self.config = config or SleepWatchConfig()
        interval_ms = (
            self.config.dashboard.ml_inference_interval_ms
            if ml_inference_interval_ms is None
            else int(ml_inference_interval_ms)
        )
        if isinstance(ml_inference_interval_ms, bool) or interval_ms < 0:
            raise ValueError(
                f"ml_inference_interval_ms must be >= 0, got {ml_inference_interval_ms!r}."
            )
        self.session_store = session_store or SessionStore(self.config.dashboard.sessions_dir)
        self.calibration_path = Path(calibration_path)
        self.ml_models_dir = Path(ml_models_dir)

        self._video_factory = video_factory
        self._landmarker_factory = landmarker_factory
        self._capture_probe_factory = capture_probe_factory or cv2.VideoCapture

        self._lifecycle_lock = threading.Lock()
        self._audio_control_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._calib_lock = threading.Lock()
        self._calib_cache_key: tuple[bool, int | None, int | None] | None = None
        self._calib_cache_status: CalibrationStatus | None = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        # Active settings (locked while monitoring is running)
        self._camera_index: int = int(
            self.config.video.source
            if isinstance(self.config.video.source, int)
            else DEFAULT_CAMERA_INDEX
        )
        self._ml_enabled: bool = False
        self._ml_inference_interval_ms: int = interval_ms
        self._selected_ml_model: str | None = None
        self._available_ml_models: list[str] = discover_available_ml_models(
            self.ml_models_dir,
            ml_config=self.config.ml,
        )
        if self._available_ml_models:
            self._selected_ml_model = self._available_ml_models[0]

        # Live runtime state
        self._last_ml_inference_ts: int | None = None
        self._last_ml_prediction: MLPredictionResult | None = None
        self._status: str = "IDLE"  # IDLE | STARTING | MONITORING | STOPPING | ERROR
        self._camera_connected: bool = False
        self._last_error: str | None = None
        self._active_session_id: str | None = None
        self._last_completed_summary: dict[str, Any] | None = None

        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_seq: int = 0
        self._live_fps: float = 0.0
        self._live_metrics: dict[str, Any] = self._empty_metrics_snapshot()
        self._live_chart_points: deque[dict[str, Any]] = deque(
            maxlen=self.config.dashboard.max_live_chart_points
        )
        self._live_alerts: deque[dict[str, Any]] = deque(
            maxlen=self.config.dashboard.max_alert_events
        )

        # Standalone rule-driven audio manager (initialized once cleanly across restarts)
        self._owns_alert_manager = alert_manager is None
        self._alert_manager: AlertStateManager = alert_manager or AlertStateManager(
            config=self.config.audio,
            engine=AudioEngine(config=self.config.audio, backend=audio_backend),
            speech_announcer=speech_announcer,
            owns_engine=True,
        )
        self._audio_error: str | None = None

    @staticmethod
    def _empty_metrics_snapshot() -> dict[str, Any]:
        return {
            "timestamp_ms": None,
            "elapsed_sec": 0.0,
            "face_detected": False,
            "num_faces": 0,
            "multi_face_detected": False,
            "average_ear": None,
            "left_ear": None,
            "right_ear": None,
            "mar": None,
            "perclos": None,
            "blink_count": 0,
            "cumulative_blinks": 0,
            "blink_rate_per_min": None,
            "average_blink_duration_ms": None,
            "prolonged_closure_count": 0,
            "active_closure_duration_ms": 0,
            "possible_yawn_count": 0,
            "cumulative_yawns": 0,
            "pitch": None,
            "yaw": None,
            "roll": None,
            "head_nod_count": 0,
            "cumulative_nods": 0,
            "valid_observation_ms": 0,
            "missing_face_percentage": None,
            "alertness_state": AlertnessState.UNKNOWN.value,
            "rule_confidence": 0.0,
            "explanation": "Monitoring not started.",
            "evidence": [],
            "ml_prediction": None,
        }

    def _reset_ml_throttle_state_locked(self) -> None:
        """Reset cached ML throttle timestamps and predictions (caller holds _state_lock)."""
        self._last_ml_inference_ts = None
        self._last_ml_prediction = None

    def refresh_ml_availability(self) -> list[str]:
        """Re-scan ``models/ml/`` for valid ML artifacts."""
        models = discover_available_ml_models(self.ml_models_dir, ml_config=self.config.ml)
        with self._state_lock:
            prev_model = self._selected_ml_model
            self._available_ml_models = models
            if not models:
                self._ml_enabled = False
                self._selected_ml_model = None
                self._reset_ml_throttle_state_locked()
            elif self._selected_ml_model not in models:
                self._selected_ml_model = models[0]
            if self._selected_ml_model != prev_model:
                self._reset_ml_throttle_state_locked()
        return models

    def update_settings(
        self,
        camera_index: int | None = None,
        ml_enabled: bool | None = None,
        ml_model_name: str | None = None,
        ml_inference_interval_ms: int | None = None,
    ) -> dict[str, Any]:
        """Update dashboard settings when idle without altering Phase 2/3 thresholds."""
        with self._lifecycle_lock:
            if self._status in {"STARTING", "MONITORING", "STOPPING"}:
                raise MonitoringStateError(
                    "Stop active monitoring before changing camera or ML settings."
                )

            available = self.refresh_ml_availability()

            if camera_index is not None:
                if isinstance(camera_index, bool) or int(camera_index) < 0:
                    raise ValueError(f"camera_index must be >= 0, got {camera_index!r}.")
                self._camera_index = int(camera_index)

            if ml_inference_interval_ms is not None:
                if isinstance(ml_inference_interval_ms, bool) or int(ml_inference_interval_ms) < 0:
                    raise ValueError(
                        f"ml_inference_interval_ms must be >= 0, got {ml_inference_interval_ms!r}."
                    )

            with self._state_lock:
                reset_throttle = False
                if ml_model_name is not None:
                    if ml_model_name not in available:
                        raise ValueError(
                            f"Requested ML model {ml_model_name!r} is not available under {self.ml_models_dir}."
                        )
                    if ml_model_name != self._selected_ml_model:
                        reset_throttle = True
                    self._selected_ml_model = ml_model_name

                if ml_enabled is not None:
                    if ml_enabled and not available:
                        raise ValueError(
                            "ML mode is unavailable: no compatible trained model found in models/ml/."
                        )
                    if bool(ml_enabled) != self._ml_enabled:
                        reset_throttle = True
                    self._ml_enabled = bool(ml_enabled)

                if ml_inference_interval_ms is not None:
                    new_interval = int(ml_inference_interval_ms)
                    if new_interval != self._ml_inference_interval_ms:
                        reset_throttle = True
                    self._ml_inference_interval_ms = new_interval

                if reset_throttle:
                    self._reset_ml_throttle_state_locked()

            return self.get_settings_snapshot()

    def probe_cameras(self, max_index: int = 3) -> list[int]:
        """Sequentially probe camera indices when idle (never opens multiple cameras at once)."""
        with self._lifecycle_lock:
            if self._status in {"STARTING", "MONITORING", "STOPPING"}:
                raise MonitoringStateError("Cannot scan cameras while monitoring is active.")

            available_indices: list[int] = []
            for idx in range(max_index + 1):
                cap = self._capture_probe_factory(idx)
                try:
                    if cap is not None and cap.isOpened():
                        available_indices.append(idx)
                finally:
                    if cap is not None:
                        cap.release()
            return available_indices

    def _get_cached_calibration_status(self) -> CalibrationStatus:
        """Return cached calibration metadata, re-reading disk only if the file changes."""
        try:
            st = self.calibration_path.stat()
            stat_key: tuple[bool, int | None, int | None] = (True, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            stat_key = (False, None, None)

        with self._calib_lock:
            if self._calib_cache_key == stat_key and self._calib_cache_status is not None:
                return self._calib_cache_status
            status = inspect_calibration_status(self.calibration_path)
            self._calib_cache_key = stat_key
            self._calib_cache_status = status
            return status

    def is_streaming_active(self) -> bool:
        """Return True while live preview streaming or worker startup is active."""
        with self._state_lock:
            return self._status in {"STARTING", "MONITORING"}

    def get_settings_snapshot(self) -> dict[str, Any]:
        calib = self._get_cached_calibration_status()
        with self._state_lock:
            available = list(self._available_ml_models)
            ml_enabled = self._ml_enabled and bool(available)
            selected_model = self._selected_ml_model if available else None
            ml_interval_ms = self._ml_inference_interval_ms

        return {
            "camera_index": self._camera_index,
            "frame_width": self.config.video.frame_width,
            "frame_height": self.config.video.frame_height,
            "sessions_dir": str(self.session_store.sessions_dir),
            "ml_available": bool(available),
            "available_ml_models": available,
            "ml_enabled": ml_enabled,
            "selected_ml_model": selected_model,
            "ml_inference_interval_ms": ml_interval_ms,
            "ml_status_message": (
                f"Ready ({selected_model})"
                if available
                else "Unavailable — no trained model found in models/ml/ (Rule-Based active)"
            ),
            "calibration": {
                "loaded": calib.loaded,
                "path": calib.path,
                "message": calib.message,
                "baseline": calib.baseline,
            },
            "thresholds_locked_notice": (
                "EAR, MAR, PERCLOS, calibration, and rule thresholds are fixed by "
                "Phase 2/3 modules and cannot be altered silently by UI settings."
            ),
            "audio": self.get_audio_status(),
        }

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe JSON-serializable snapshot for the dashboard UI."""
        calib = self._get_cached_calibration_status()
        with self._state_lock:
            inference_mode = (
                "EXPERIMENTAL_ML_AND_RULE"
                if (self._ml_enabled and self._selected_ml_model)
                else "RULE_BASED"
            )
            snapshot = {
                "app_name": "SLEEPWATCH AI",
                "status": self._status,
                "camera_connected": self._camera_connected,
                "camera_index": self._camera_index,
                "last_error": self._last_error,
                "active_session_id": self._active_session_id,
                "inference_mode": inference_mode,
                "ml_available": bool(self._available_ml_models),
                "ml_enabled": self._ml_enabled,
                "ml_model_name": self._selected_ml_model if self._ml_enabled else None,
                "calibrated": calib.loaded,
                "live_fps": round(self._live_fps, 1),
                "metrics": dict(self._live_metrics),
                "recent_chart_points": list(self._live_chart_points),
                "alert_events": list(self._live_alerts),
                "last_completed_summary": self._last_completed_summary,
                "non_medical_disclaimer": NON_MEDICAL_NOTICE,
                "privacy_notice": "Local processing only — raw video is never uploaded or saved.",
            }
        snapshot["audio"] = self.get_audio_status()
        return snapshot

    @property
    def alert_manager(self) -> AlertStateManager:
        """Return the rule-driven audio alert manager instance."""
        return self._alert_manager

    @staticmethod
    def _sanitize_audio_error(raw: str | None) -> str | None:
        if not raw:
            return None
        # Strip Windows/POSIX path tokens so internal paths are never exposed over HTTP
        cleaned_parts: list[str] = []
        for token in str(raw).split():
            if token.startswith(("/", "~/", ".\\")) or (":\\" in token) or ("\\\\" in token):
                cleaned_parts.append("[path]")
            else:
                cleaned_parts.append(token)
        return " ".join(cleaned_parts)

    def get_audio_status(self) -> dict[str, Any]:
        """Return thread-safe, path-free JSON snapshot of audio alert status and settings."""
        with self._audio_control_lock:
            mgr_status = self._alert_manager.get_status()
            eng_status = self._alert_manager.engine.get_status()
            safe_error = self._sanitize_audio_error(self._audio_error or eng_status.last_error)

        if not eng_status.device_available:
            device_msg = "Audio output device unavailable — visual alerts continue normally."
        elif eng_status.degraded:
            device_msg = f"Audio output degraded ({safe_error or 'playback error'})."
        else:
            device_msg = "Audio output device ready."

        if not mgr_status.speech_available:
            speech_msg = DEFAULT_SPEECH_UNAVAILABLE_REASON
        elif eng_status.speech_degraded:
            safe_speech_err = self._sanitize_audio_error(eng_status.speech_error) or "synthesis error"
            speech_msg = f"Offline speech degraded ({safe_speech_err}); tones remain active."
        elif mgr_status.speech_enabled:
            active_voice = mgr_status.speech_voice or (
                mgr_status.available_voices[0] if mgr_status.available_voices else "Default"
            )
            speech_msg = f"Offline speech announcements active ({active_voice})."
        else:
            speech_msg = f"Offline speech ready ({len(mgr_status.available_voices)} voice(s) installed; disabled by default)."

        return {
            "audio_enabled": mgr_status.audio_enabled,
            "muted": mgr_status.muted,
            "alert_state": mgr_status.alert_state.value,
            "target_level": mgr_status.target_level.value,
            "detection_state": mgr_status.detection_state.value,
            "camera_connected": mgr_status.camera_connected,
            "device_available": eng_status.device_available,
            "device_status_message": device_msg,
            "degraded": eng_status.degraded,
            "worker_alive": eng_status.worker_alive,
            "active_phase": eng_status.active_phase,
            "warning_volume": round(mgr_status.warning_volume, 4),
            "critical_volume": round(mgr_status.critical_volume, 4),
            "warning_volume_pct": int(round(mgr_status.warning_volume * 100)),
            "critical_volume_pct": int(round(mgr_status.critical_volume * 100)),
            "speech_enabled": mgr_status.speech_enabled,
            "speech_available": mgr_status.speech_available,
            "speech_degraded": eng_status.speech_degraded,
            "speech_cooldown_ms": mgr_status.speech_cooldown_ms,
            "speech_voice": mgr_status.speech_voice,
            "available_voices": list(mgr_status.available_voices),
            "speech_play_count": eng_status.speech_play_count,
            "speech_status_message": speech_msg,
            "audio_error": safe_error,
        }

    def update_audio_settings(
        self,
        *,
        audio_enabled: bool | None = None,
        muted: bool | None = None,
        warning_volume: float | None = None,
        critical_volume: float | None = None,
        speech_enabled: bool | None = None,
        speech_cooldown_ms: int | None = None,
        speech_voice: str | None = None,
        update_speech_voice: bool = False,
    ) -> dict[str, Any]:
        """Atomically validate and apply live audio/speech settings without restarting monitoring."""
        # Atomic validation BEFORE mutating any state
        validated_enabled: bool | None = None
        validated_muted: bool | None = None
        validated_warn: float | None = None
        validated_crit: float | None = None
        validated_speech_enabled: bool | None = None
        validated_speech_cooldown: int | None = None

        if audio_enabled is not None:
            if not isinstance(audio_enabled, bool):
                raise ValueError(f"audio_enabled must be a boolean, got {audio_enabled!r}.")
            validated_enabled = audio_enabled

        if muted is not None:
            if not isinstance(muted, bool):
                raise ValueError(f"muted must be a boolean, got {muted!r}.")
            validated_muted = muted

        if warning_volume is not None:
            validated_warn = validate_audio_volume(warning_volume, "warning_volume")

        if critical_volume is not None:
            validated_crit = validate_audio_volume(critical_volume, "critical_volume")

        if speech_enabled is not None:
            if not isinstance(speech_enabled, bool):
                raise ValueError(f"speech_enabled must be a boolean, got {speech_enabled!r}.")
            validated_speech_enabled = speech_enabled

        if speech_cooldown_ms is not None:
            validated_speech_cooldown = validate_non_negative_ms(
                speech_cooldown_ms, "speech_cooldown_ms"
            )

        with self._audio_control_lock:
            if (
                validated_speech_enabled is not None
                or validated_speech_cooldown is not None
                or update_speech_voice
            ):
                self._alert_manager.set_speech_settings(
                    speech_enabled=validated_speech_enabled,
                    speech_cooldown_ms=validated_speech_cooldown,
                    speech_voice=speech_voice,
                    update_voice=update_speech_voice,
                )
            if validated_warn is not None or validated_crit is not None:
                self._alert_manager.set_volumes(
                    warning_volume=validated_warn,
                    critical_volume=validated_crit,
                )
            if validated_enabled is not None:
                self._alert_manager.set_audio_enabled(validated_enabled)
            if validated_muted is True:
                self._alert_manager.mute()
            elif validated_muted is False:
                self._alert_manager.unmute()
            self._audio_error = None

        return self.get_audio_status()

    def set_audio_muted(self, muted: bool) -> dict[str, Any]:
        """Explicitly mute or unmute audio output safely without restarting monitoring."""
        return self.update_audio_settings(muted=muted)

    def _reset_audio_session_safely(self) -> None:
        try:
            self._alert_manager.reset()
        except Exception as exc:
            self._audio_error = str(exc)

    def _process_audio_alert_safely(
        self,
        *,
        detection_state: AlertnessState,
        timestamp_ms: int,
        camera_connected: bool,
    ) -> None:
        try:
            self._alert_manager.update(
                detection_state,
                timestamp_ms=timestamp_ms,
                camera_connected=camera_connected,
            )
            self._audio_error = None
        except Exception as exc:
            self._audio_error = str(exc)

    def get_latest_jpeg(self) -> tuple[int, bytes | None]:
        with self._state_lock:
            return self._latest_jpeg_seq, self._latest_jpeg

    def start(self, camera_index: int | None = None) -> str:
        """Start background monitoring with a single camera and return the new session_id."""
        with self._lifecycle_lock:
            if self._status in {"STARTING", "MONITORING", "STOPPING"}:
                raise MonitoringStateError("Monitoring session is already running.")

            if camera_index is not None:
                if isinstance(camera_index, bool) or int(camera_index) < 0:
                    raise ValueError(f"camera_index must be >= 0, got {camera_index!r}.")
                self._camera_index = int(camera_index)

            self.refresh_ml_availability()
            calib_status = inspect_calibration_status(self.calibration_path)
            baseline: CalibrationBaseline | None = None
            if calib_status.loaded:
                baseline = load_calibration(self.calibration_path)

            ml_predictor: MLPredictor | None = None
            if self._ml_enabled and self._selected_ml_model:
                ml_predictor = MLPredictor.try_from_saved_model(
                    model_name=self._selected_ml_model,
                    models_dir=self.ml_models_dir,
                    ml_config=self.config.ml,
                )

            with self._state_lock:
                self._status = "STARTING"
                self._last_error = None
                self._camera_connected = False
                self._live_fps = 0.0
                self._live_metrics = self._empty_metrics_snapshot()
                self._live_chart_points.clear()
                self._live_alerts.clear()
                self._reset_ml_throttle_state_locked()

            video = (
                self._video_factory(self._camera_index)
                if self._video_factory is not None
                else VideoInput(
                    source=self._camera_index,
                    width=self.config.video.frame_width,
                    height=self.config.video.frame_height,
                )
            )
            landmarker = None

            try:
                video.open()
                landmarker = (
                    self._landmarker_factory(self.config.landmarker)
                    if self._landmarker_factory is not None
                    else FaceLandmarkerWrapper(self.config.landmarker)
                )
            except Exception as exc:
                if landmarker is not None:
                    landmarker.close()
                video.close()
                with self._state_lock:
                    self._status = "ERROR"
                    self._camera_connected = False
                    self._last_error = str(exc)
                raise MonitoringError(str(exc)) from exc

            session_id = generate_session_id()
            inference_mode = (
                "EXPERIMENTAL_ML_AND_RULE"
                if ml_predictor is not None
                else "RULE_BASED"
            )
            recorder = SessionRecorder(
                session_id=session_id,
                camera_index=self._camera_index,
                inference_mode=inference_mode,
                ml_model_name=(ml_predictor.bundle.model_name if ml_predictor is not None else None),
                calibrated=(baseline is not None),
                sample_log_interval_ms=self.config.dashboard.sample_log_interval_ms,
                max_timeline_points=self.config.dashboard.max_timeline_points,
                max_alert_events=self.config.dashboard.max_alert_events,
            )

            self._reset_audio_session_safely()
            self._stop_event.clear()
            with self._state_lock:
                self._status = "MONITORING"
                self._camera_connected = True
                self._active_session_id = session_id

            worker = threading.Thread(
                target=self._run_loop,
                args=(video, landmarker, baseline, ml_predictor, recorder),
                name=f"SleepWatchMonitor-{session_id}",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
            return session_id

    def stop(self, timeout_sec: float = 5.0) -> dict[str, Any] | None:
        """Stop active monitoring cleanly, release camera/MediaPipe, and return saved summary."""
        with self._lifecycle_lock:
            worker = self._worker_thread
            if worker is None or not worker.is_alive():
                self._worker_thread = None
                if self._status in {"STARTING", "MONITORING", "STOPPING"}:
                    with self._state_lock:
                        self._camera_connected = False
                        self._active_session_id = None
                        self._latest_jpeg = None
                        self._live_fps = 0.0
                        self._reset_ml_throttle_state_locked()
                        self._status = "ERROR" if self._last_error else "IDLE"
                return self._last_completed_summary

            with self._state_lock:
                self._status = "STOPPING"
            self._stop_event.set()

        worker.join(timeout=timeout_sec)

        with self._lifecycle_lock:
            if not worker.is_alive():
                self._worker_thread = None
                with self._state_lock:
                    self._reset_ml_throttle_state_locked()
                    if self._status == "STOPPING":
                        self._status = "ERROR" if self._last_error else "IDLE"
            return self._last_completed_summary

    def shutdown(self) -> None:
        """Ensure background monitoring, camera, and audio resources are released on app exit."""
        try:
            self.stop(timeout_sec=5.0)
        finally:
            try:
                if self._owns_alert_manager:
                    self._alert_manager.shutdown()
                else:
                    self._alert_manager.reset()
            except Exception as exc:
                self._audio_error = str(exc)

    def _run_loop(
        self,
        video: Any,
        landmarker: Any,
        baseline: CalibrationBaseline | None,
        ml_predictor: MLPredictor | None,
        recorder: SessionRecorder,
    ) -> None:
        extractor = FeatureExtractor()
        pipeline = TemporalAnalysisPipeline(baseline=baseline, config=self.config.temporal)
        frame_history: deque[FrameFeatures] | None = (
            deque() if ml_predictor is not None else None
        )

        min_stream_interval_s = 1.0 / self.config.dashboard.stream_max_fps
        last_jpeg_time = 0.0
        last_chart_ts = -1
        last_audio_ts = 0
        last_ml_infer_ts: int | None = None
        last_ml_pred: MLPredictionResult | None = None
        smoothed_fps = 0.0
        prev_tick = time.perf_counter()

        stop_reason = "stopped_by_user"
        error_msg: str | None = None

        try:
            while not self._stop_event.is_set():
                try:
                    frame = video.read()
                except Exception as exc:
                    stop_reason = "camera_read_error"
                    error_msg = f"Camera read error: {exc}"
                    break

                if frame is None:
                    stop_reason = (
                        "camera_disconnected_or_stream_ended"
                        if not self._stop_event.is_set()
                        else "stopped_by_user"
                    )
                    if not self._stop_event.is_set():
                        error_msg = "Camera stream ended or disconnected."
                    break

                now_tick = time.perf_counter()
                dt = now_tick - prev_tick
                prev_tick = now_tick
                instant_fps = (1.0 / dt) if dt > 0 else 0.0
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.85 * smoothed_fps + 0.15 * instant_fps)
                )

                try:
                    detection = landmarker.detect_video(frame.rgb_frame, frame.timestamp_ms)
                    features = extractor.extract(
                        detection,
                        frame_width=frame.width,
                        frame_height=frame.height,
                    )
                    result = pipeline.process(features)
                except Exception as exc:
                    stop_reason = "pipeline_processing_error"
                    error_msg = f"Processing error: {exc}"
                    break

                # Authoritative RuleClassifier-only audio integration (never uses ML predictions)
                last_audio_ts = max(last_audio_ts, int(result.classification.timestamp_ms))
                self._process_audio_alert_safely(
                    detection_state=result.classification.state,
                    timestamp_ms=int(result.classification.timestamp_ms),
                    camera_connected=True,
                )

                ml_pred: MLPredictionResult | None = None
                if ml_predictor is not None and frame_history is not None:
                    frame_history.append(features)
                    prune_cutoff = features.timestamp_ms - self.config.temporal.window_duration_ms
                    while len(frame_history) > 1 and frame_history[0].timestamp_ms < prune_cutoff:
                        frame_history.popleft()

                    ts_ms = int(features.timestamp_ms)
                    interval_ms = self._ml_inference_interval_ms
                    should_run_ml = (
                        last_ml_infer_ts is None
                        or interval_ms <= 0
                        or ts_ms < last_ml_infer_ts
                        or (ts_ms - last_ml_infer_ts) >= interval_ms
                    )
                    if should_run_ml:
                        try:
                            ml_pred = ml_predictor.predict_from_window(
                                summary=result.window_summary,
                                frame_history=list(frame_history),
                                pipeline=pipeline,
                                baseline=baseline,
                            )
                        except Exception as ml_exc:
                            ml_pred = MLPredictionResult(
                                model_name=ml_predictor.bundle.model_name,
                                predicted_label=AlertnessState.UNKNOWN.value,
                                probabilities=None,
                                max_probability=None,
                                sufficient_data=False,
                                reason=f"ML inference unavailable: {ml_exc}",
                                feature_schema_version=ml_predictor.bundle.feature_schema_version,
                            )
                        last_ml_infer_ts = ts_ms
                        last_ml_pred = ml_pred
                        with self._state_lock:
                            self._last_ml_inference_ts = last_ml_infer_ts
                            self._last_ml_prediction = last_ml_pred
                    else:
                        ml_pred = last_ml_pred

                recorder.record(result, ml_prediction=ml_pred)

                # Throttle preview JPEG encoding to keep UI smooth and memory bounded
                jpeg_bytes: bytes | None = None
                if (now_tick - last_jpeg_time) >= min_stream_interval_s:
                    try:
                        annotated = draw_face_landmarks(
                            frame.bgr_frame,
                            detection,
                            draw_tesselation=False,
                            draw_contours=True,
                            draw_irises=True,
                        )
                        jpeg_bytes = _encode_jpeg_frame(annotated)
                    except Exception:
                        jpeg_bytes = _encode_jpeg_frame(frame.bgr_frame)
                    last_jpeg_time = now_tick

                self._publish_live_state(
                    fps=smoothed_fps,
                    result=result,
                    recorder=recorder,
                    ml_pred=ml_pred,
                    jpeg_bytes=jpeg_bytes,
                    last_chart_ts=last_chart_ts,
                    num_faces=detection.num_faces,
                )
                if last_chart_ts < 0 or (features.timestamp_ms - last_chart_ts) >= 1_000:
                    last_chart_ts = features.timestamp_ms
        except Exception as exc:
            stop_reason = "unexpected_runtime_error"
            error_msg = f"Unexpected monitoring error: {exc}"
        finally:
            # Silence active alarms immediately when stream stops or camera disconnects
            self._process_audio_alert_safely(
                detection_state=AlertnessState.UNKNOWN,
                timestamp_ms=last_audio_ts,
                camera_connected=False,
            )
            try:
                video.close()
            finally:
                try:
                    landmarker.close()
                except Exception:
                    pass

            saved_summary_dict: dict[str, Any] | None = None
            if recorder.frames_processed > 0:
                try:
                    summary, timeline_rows = recorder.finalize(stop_reason=stop_reason)
                    self.session_store.save_session(summary, timeline_rows)
                    saved_summary_dict = summary.to_dict()
                except Exception as save_exc:
                    save_err = f"Session save failed: {save_exc}"
                    error_msg = f"{error_msg} | {save_err}" if error_msg else save_err

            with self._state_lock:
                self._camera_connected = False
                self._active_session_id = None
                self._latest_jpeg = None
                self._live_fps = 0.0
                self._reset_ml_throttle_state_locked()
                if saved_summary_dict is not None:
                    self._last_completed_summary = saved_summary_dict
                self._last_error = error_msg
                self._status = (
                    "ERROR"
                    if error_msg is not None and (stop_reason != "stopped_by_user" or "Session save failed" in error_msg)
                    else "IDLE"
                )

    def _publish_live_state(
        self,
        fps: float,
        result: TemporalPipelineResult,
        recorder: SessionRecorder,
        ml_pred: MLPredictionResult | None,
        jpeg_bytes: bytes | None,
        last_chart_ts: int,
        num_faces: int = 0,
    ) -> None:
        feats = result.features
        summary = result.window_summary
        cls = result.classification

        ml_payload = None
        if ml_pred is not None:
            ml_payload = {
                "model_name": ml_pred.model_name,
                "predicted_label": ml_pred.predicted_label,
                "probabilities": ml_pred.probabilities,
                "max_probability": ml_pred.max_probability,
                "sufficient_data": ml_pred.sufficient_data,
                "reason": ml_pred.reason,
                "experimental_notice": ml_pred.experimental_notice,
            }

        metrics = {
            "timestamp_ms": feats.timestamp_ms,
            "elapsed_sec": round(recorder.elapsed_ms() / 1000.0, 1),
            "face_detected": feats.face_detected,
            "num_faces": int(num_faces) if feats.face_detected else 0,
            "multi_face_detected": bool(feats.face_detected and num_faces > 1),
            "average_ear": None if feats.average_ear is None else round(feats.average_ear, 4),
            "left_ear": None if feats.left_ear is None else round(feats.left_ear, 4),
            "right_ear": None if feats.right_ear is None else round(feats.right_ear, 4),
            "mar": None if feats.mar is None else round(feats.mar, 4),
            "perclos": None if summary.perclos is None else round(summary.perclos, 2),
            "blink_count": summary.blink_count,
            "cumulative_blinks": recorder.total_blinks,
            "blink_rate_per_min": (
                None if summary.blink_rate_per_min is None else round(summary.blink_rate_per_min, 2)
            ),
            "average_blink_duration_ms": (
                None
                if summary.average_blink_duration_ms is None
                else round(summary.average_blink_duration_ms, 1)
            ),
            "prolonged_closure_count": summary.prolonged_closure_count,
            "active_closure_duration_ms": summary.active_closure_duration_ms,
            "possible_yawn_count": summary.possible_yawn_count,
            "cumulative_yawns": recorder.total_possible_yawns,
            "pitch": None if feats.pitch is None else round(feats.pitch, 2),
            "yaw": None if feats.yaw is None else round(feats.yaw, 2),
            "roll": None if feats.roll is None else round(feats.roll, 2),
            "head_nod_count": summary.head_nod_count,
            "cumulative_nods": recorder.total_head_nods,
            "valid_observation_ms": summary.valid_observation_ms,
            "missing_face_percentage": round(summary.missing_face_percentage, 1),
            "alertness_state": cls.state.value,
            "rule_confidence": round(float(cls.confidence), 3),
            "explanation": cls.explanation,
            "evidence": list(cls.evidence),
            "ml_prediction": ml_payload,
        }

        with self._state_lock:
            self._live_fps = fps
            self._live_metrics = metrics
            self._live_alerts.clear()
            self._live_alerts.extend(reversed(recorder.alert_events))

            if jpeg_bytes is not None:
                self._latest_jpeg = jpeg_bytes
                self._latest_jpeg_seq += 1

            if last_chart_ts < 0 or (feats.timestamp_ms - last_chart_ts) >= 1_000:
                self._live_chart_points.append(
                    {
                        "elapsed_sec": round(recorder.elapsed_ms() / 1000.0, 1),
                        "perclos": metrics["perclos"],
                        "average_ear": metrics["average_ear"],
                        "cumulative_blinks": recorder.total_blinks,
                        "alertness_state": cls.state.value,
                    }
                )
