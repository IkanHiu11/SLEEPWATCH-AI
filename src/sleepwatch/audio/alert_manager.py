"""Standalone alert state machine managing severity, cooldowns, priority, and muting."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time

from sleepwatch.audio.engine import AlertSoundType, AudioEngine
from sleepwatch.audio.speech import (
    SpeechAnnouncementRequest,
    SpeechAnnouncer,
    create_default_speech_announcer,
    default_announcement_text,
)
from sleepwatch.classification.rule_classifier import AlertnessState
from sleepwatch.config import (
    AudioConfig,
    validate_audio_volume,
    validate_non_negative_ms,
)


class AlertState(str, Enum):
    """Alert output states managed independently of raw classifier labels."""

    SILENT = "SILENT"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    MUTED = "MUTED"


@dataclass(frozen=True)
class AlertDecision:
    """Outcome of processing one alertness observation through ``AlertStateManager``."""

    timestamp_ms: int
    detection_state: AlertnessState
    camera_connected: bool
    alert_state: AlertState
    target_level: AlertState
    sound_action: str  # "none" | "play_warning" | "play_critical" | "stop"
    played: bool
    suppression_reason: str | None
    warning_volume: float
    critical_volume: float
    audio_enabled: bool
    muted: bool


@dataclass(frozen=True)
class AlertManagerStatus:
    """Thread-safe observability snapshot of ``AlertStateManager``."""

    alert_state: AlertState
    detection_state: AlertnessState
    target_level: AlertState
    camera_connected: bool
    muted: bool
    audio_enabled: bool
    warning_volume: float
    critical_volume: float
    last_warning_trigger_ms: int | None
    last_critical_trigger_ms: int | None
    last_update_ms: int | None
    speech_available: bool = False
    speech_enabled: bool = False
    speech_cooldown_ms: int = 12_000
    speech_voice: str | None = None
    available_voices: tuple[str, ...] = ()
    last_warning_speech_ms: int | None = None
    last_critical_speech_ms: int | None = None


def _coerce_alertness_state(state: AlertnessState | str) -> AlertnessState:
    if isinstance(state, AlertnessState):
        return state
    if isinstance(state, str):
        return AlertnessState(state)
    raise ValueError(
        f"detection_state must be an AlertnessState enum or valid name, got {type(state).__name__}."
    )


def map_detection_to_target_alert(
    detection_state: AlertnessState,
    *,
    camera_connected: bool = True,
) -> AlertState:
    """Map rule-based ``AlertnessState`` and camera health to non-muted target severity.

    Safety guarantees:
    - Disconnected camera or ``AlertnessState.UNKNOWN`` ALWAYS maps to ``AlertState.SILENT``.
    - ``AlertnessState.UNKNOWN`` is NEVER treated as ``AlertnessState.ALERT``.
    - Only ``HIGHLY_DROWSY`` (``WARNING``) and ``POSSIBLE_SLEEP`` (``CRITICAL``) trigger alerts.
    """
    if not camera_connected or detection_state == AlertnessState.UNKNOWN:
        return AlertState.SILENT
    if detection_state == AlertnessState.POSSIBLE_SLEEP:
        return AlertState.CRITICAL
    if detection_state == AlertnessState.HIGHLY_DROWSY:
        return AlertState.WARNING
    return AlertState.SILENT


class AlertStateManager:
    """State manager translating rule-based ``AlertnessState`` into safe audio alerts.

    Intended to be decoupled from live loops in Phase 7.1 and wired cleanly into
    ``MonitoringService`` (strictly driven by ``RuleClassifier``, never ML) in Phase 7.2.
    """

    def __init__(
        self,
        config: AudioConfig | None = None,
        engine: AudioEngine | None = None,
        speech_announcer: SpeechAnnouncer | None = None,
        owns_engine: bool | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        self.engine = engine or AudioEngine(config=self.config)
        self.speech_announcer: SpeechAnnouncer = (
            speech_announcer
            if speech_announcer is not None
            else create_default_speech_announcer(voice_name=self.config.speech_voice)
        )
        self._owns_engine = (engine is None) if owns_engine is None else bool(owns_engine)
        self._owns_speech = speech_announcer is None

        self._lock = threading.Lock()
        self._audio_enabled: bool = self.config.audio_enabled
        self._speech_enabled: bool = self.config.speech_enabled
        self._speech_cooldown_ms: int = self.config.speech_cooldown_ms
        self._speech_voice: str | None = self.config.speech_voice
        self._muted: bool = self.config.muted
        self._warning_volume: float = self.config.warning_volume
        self._critical_volume: float = self.config.critical_volume

        self._detection_state: AlertnessState = AlertnessState.UNKNOWN
        self._camera_connected: bool = False
        self._target_level: AlertState = AlertState.SILENT
        self._alert_state: AlertState = AlertState.MUTED if self._muted else AlertState.SILENT

        self._last_update_ms: int | None = None
        self._last_update_wall_ms: int | None = None
        self._last_warning_trigger_ms: int | None = None
        self._last_critical_trigger_ms: int | None = None
        self._last_warning_speech_ms: int | None = None
        self._last_critical_speech_ms: int | None = None

    def _stop_outputs_locked(self) -> None:
        self.engine.stop()
        try:
            self.speech_announcer.stop()
        except Exception:
            pass

    def _speech_available_locked(self) -> bool:
        try:
            return bool(self.speech_announcer.is_available())
        except Exception:
            return False

    def _available_voices_locked(self) -> tuple[str, ...]:
        fn = getattr(self.speech_announcer, "available_voices", None)
        if not callable(fn):
            return ()
        try:
            return tuple(str(v) for v in fn() if str(v).strip())
        except Exception:
            return ()

    def _build_speech_request_locked(
        self,
        level: AlertState,
        volume: float,
        ts_ms: int,
    ) -> SpeechAnnouncementRequest | None:
        if not (self._audio_enabled and self._speech_enabled and not self._muted):
            return None
        if not self._speech_available_locked():
            return None
        last_speech_ts = (
            self._last_critical_speech_ms
            if level == AlertState.CRITICAL
            else self._last_warning_speech_ms
        )
        if last_speech_ts is not None and (ts_ms - last_speech_ts) < self._speech_cooldown_ms:
            return None
        msg = default_announcement_text(level.value)
        if msg is None:
            return None
        return SpeechAnnouncementRequest(
            alert_level=level.value,
            message=msg,
            volume=volume,
            timestamp_ms=ts_ms,
            voice_name=self._speech_voice,
        )

    def _mark_speech_scheduled_locked(self, level: AlertState, ts_ms: int) -> None:
        if level == AlertState.CRITICAL:
            self._last_critical_speech_ms = ts_ms
        else:
            self._last_warning_speech_ms = ts_ms

    @staticmethod
    def _resolve_timestamp_ms(timestamp_ms: int | None) -> int:
        if timestamp_ms is None:
            return int(time.monotonic() * 1000)
        return validate_non_negative_ms(timestamp_ms, "timestamp_ms")

    def _decision(
        self,
        *,
        ts_ms: int,
        sound_action: str,
        played: bool,
        suppression_reason: str | None,
    ) -> AlertDecision:
        return AlertDecision(
            timestamp_ms=ts_ms,
            detection_state=self._detection_state,
            camera_connected=self._camera_connected,
            alert_state=self._alert_state,
            target_level=self._target_level,
            sound_action=sound_action,
            played=played,
            suppression_reason=suppression_reason,
            warning_volume=self._warning_volume,
            critical_volume=self._critical_volume,
            audio_enabled=self._audio_enabled,
            muted=self._muted,
        )

    def set_audio_enabled(self, enabled: bool) -> AlertDecision:
        """Enable or disable audible alert output safely, stopping active alarms on disable."""
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a bool, got {enabled!r}.")
        with self._lock:
            self._audio_enabled = enabled
            self.engine.set_enabled(enabled)
            ts_ms = self._current_stream_timestamp_ms_locked()
            if not enabled:
                self._stop_outputs_locked()
                action = (
                    "stop"
                    if (not self._muted and self._target_level in {AlertState.WARNING, AlertState.CRITICAL})
                    else "none"
                )
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action=action,
                    played=False,
                    suppression_reason="audio_disabled",
                )
            if self._muted:
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="none",
                    played=False,
                    suppression_reason="muted",
                )
            return self._apply_target_transition_locked(
                prev_target=AlertState.SILENT,
                prev_state=self._alert_state,
                new_target=self._target_level,
                ts_ms=ts_ms,
                inactive_reason=(
                    "unknown_or_disconnected"
                    if (not self._camera_connected or self._detection_state == AlertnessState.UNKNOWN)
                    else None
                ),
            )

    def set_speech_settings(
        self,
        *,
        speech_enabled: bool | None = None,
        speech_cooldown_ms: int | None = None,
        speech_voice: str | None = None,
        update_voice: bool = False,
    ) -> None:
        """Validate and update offline speech announcement preferences cleanly."""
        new_enabled: bool | None = None
        new_cooldown: int | None = None
        new_voice: str | None = None

        if speech_enabled is not None:
            if not isinstance(speech_enabled, bool):
                raise ValueError(f"speech_enabled must be a bool, got {speech_enabled!r}.")
            new_enabled = speech_enabled

        if speech_cooldown_ms is not None:
            new_cooldown = validate_non_negative_ms(speech_cooldown_ms, "speech_cooldown_ms")

        if update_voice:
            if speech_voice is not None:
                if not isinstance(speech_voice, str):
                    raise ValueError(f"speech_voice must be a string or None, got {speech_voice!r}.")
                stripped = speech_voice.strip()
                new_voice = stripped or None
            if new_voice is not None:
                voices = self._available_voices_locked()
                if voices and new_voice not in voices:
                    raise ValueError(
                        f"Requested voice {new_voice!r} is not installed (available: {list(voices)})."
                    )

        with self._lock:
            if new_cooldown is not None:
                self._speech_cooldown_ms = new_cooldown
            if update_voice:
                self._speech_voice = new_voice
            if new_enabled is not None:
                self._speech_enabled = new_enabled
                if not new_enabled:
                    self.engine.cancel_pending_speech()
                    try:
                        self.speech_announcer.stop()
                    except Exception:
                        pass

    def _current_stream_timestamp_ms_locked(self) -> int:
        if self._last_update_ms is not None and self._last_update_wall_ms is not None:
            elapsed_wall = max(0, int(time.monotonic() * 1000) - self._last_update_wall_ms)
            return self._last_update_ms + elapsed_wall
        return int(time.monotonic() * 1000)

    def set_volumes(
        self,
        *,
        warning_volume: float | None = None,
        critical_volume: float | None = None,
    ) -> tuple[float, float]:
        """Update warning and/or critical playback volumes (validated in ``[0.0, 1.0]``)."""
        new_warn = (
            validate_audio_volume(warning_volume, "warning_volume")
            if warning_volume is not None
            else None
        )
        new_crit = (
            validate_audio_volume(critical_volume, "critical_volume")
            if critical_volume is not None
            else None
        )
        with self._lock:
            if new_warn is not None:
                self._warning_volume = new_warn
            if new_crit is not None:
                self._critical_volume = new_crit
            return self._warning_volume, self._critical_volume

    def mute(self, *, timestamp_ms: int | None = None) -> AlertDecision:
        """Mute playback immediately without altering underlying ``detection_state``."""
        with self._lock:
            ts_ms = (
                validate_non_negative_ms(timestamp_ms, "timestamp_ms")
                if timestamp_ms is not None
                else self._current_stream_timestamp_ms_locked()
            )
            was_sounding = self._target_level in {AlertState.WARNING, AlertState.CRITICAL} and not self._muted
            self._muted = True
            self._alert_state = AlertState.MUTED
            self._stop_outputs_locked()
            action = "stop" if was_sounding else "none"
            return self._decision(
                ts_ms=ts_ms,
                sound_action=action,
                played=False,
                suppression_reason="muted",
            )

    def unmute(self, *, timestamp_ms: int | None = None) -> AlertDecision:
        """Unmute playback and re-evaluate active underlying alertness severity."""
        with self._lock:
            ts_ms = (
                validate_non_negative_ms(timestamp_ms, "timestamp_ms")
                if timestamp_ms is not None
                else self._current_stream_timestamp_ms_locked()
            )
            self._muted = False
            return self._apply_target_transition_locked(
                prev_target=AlertState.SILENT,
                prev_state=AlertState.MUTED,
                new_target=self._target_level,
                ts_ms=ts_ms,
                inactive_reason=(
                    "unknown_or_disconnected"
                    if (not self._camera_connected or self._detection_state == AlertnessState.UNKNOWN)
                    else None
                ),
            )

    def _trigger_warning_locked(self, ts_ms: int, prev_target: AlertState) -> AlertDecision:
        if prev_target == AlertState.CRITICAL:
            # Always silence critical immediately on downgrade even if warning is suppressed
            if not self._audio_enabled:
                self._stop_outputs_locked()
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="stop",
                    played=False,
                    suppression_reason="audio_disabled",
                )
        elif not self._audio_enabled:
            return self._decision(
                ts_ms=ts_ms,
                sound_action="none",
                played=False,
                suppression_reason="audio_disabled",
            )

        cooldown_ok = (
            self._last_warning_trigger_ms is None
            or (ts_ms - self._last_warning_trigger_ms) >= self.config.warning_cooldown_ms
        )
        if not cooldown_ok:
            if prev_target == AlertState.CRITICAL:
                self._stop_outputs_locked()
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="stop",
                    played=False,
                    suppression_reason="warning_cooldown",
                )
            return self._decision(
                ts_ms=ts_ms,
                sound_action="none",
                played=False,
                suppression_reason="warning_cooldown",
            )

        speech_req = self._build_speech_request_locked(
            AlertState.WARNING, self._warning_volume, ts_ms
        )
        played = self.engine.play(
            AlertSoundType.WARNING,
            volume=self._warning_volume,
            replace_active=True,
            speech_request=speech_req,
            speech_announcer=self.speech_announcer if speech_req is not None else None,
            allow_interrupt_speech=(prev_target == AlertState.CRITICAL),
        )
        if played:
            self._last_warning_trigger_ms = ts_ms
            if speech_req is not None:
                self._mark_speech_scheduled_locked(AlertState.WARNING, ts_ms)
            return self._decision(
                ts_ms=ts_ms,
                sound_action="play_warning",
                played=True,
                suppression_reason=None,
            )

        if prev_target == AlertState.CRITICAL:
            self._stop_outputs_locked()
            return self._decision(
                ts_ms=ts_ms,
                sound_action="stop",
                played=False,
                suppression_reason="playback_unavailable",
            )
        return self._decision(
            ts_ms=ts_ms,
            sound_action="none",
            played=False,
            suppression_reason="playback_unavailable",
        )

    def _trigger_critical_locked(
        self,
        ts_ms: int,
        prev_target: AlertState,
        *,
        is_repeat: bool,
    ) -> AlertDecision:
        if not self._audio_enabled:
            if prev_target == AlertState.WARNING:
                self._stop_outputs_locked()
                action = "stop"
            else:
                action = "none"
            return self._decision(
                ts_ms=ts_ms,
                sound_action=action,
                played=False,
                suppression_reason="audio_disabled",
            )

        if is_repeat:
            repeat_ms = self.config.critical_repeat_interval_ms
            if repeat_ms == 0:
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="none",
                    played=False,
                    suppression_reason="duplicate_same_state",
                )
            required_ms = max(repeat_ms, self.config.critical_cooldown_ms)
            ready = (
                self._last_critical_trigger_ms is None
                or (ts_ms - self._last_critical_trigger_ms) >= required_ms
            )
            if not ready:
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="none",
                    played=False,
                    suppression_reason="duplicate_same_state",
                )
        else:
            cooldown_ok = (
                self._last_critical_trigger_ms is None
                or (ts_ms - self._last_critical_trigger_ms) >= self.config.critical_cooldown_ms
            )
            if not cooldown_ok:
                if prev_target == AlertState.WARNING:
                    self._stop_outputs_locked()
                    return self._decision(
                        ts_ms=ts_ms,
                        sound_action="stop",
                        played=False,
                        suppression_reason="critical_cooldown",
                    )
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="none",
                    played=False,
                    suppression_reason="critical_cooldown",
                )

        speech_req = self._build_speech_request_locked(
            AlertState.CRITICAL, self._critical_volume, ts_ms
        )
        # Escalation into CRITICAL always preempts lower-priority warning speech immediately
        played = self.engine.play(
            AlertSoundType.CRITICAL,
            volume=self._critical_volume,
            replace_active=True,
            speech_request=speech_req,
            speech_announcer=self.speech_announcer if speech_req is not None else None,
            allow_interrupt_speech=(prev_target != AlertState.CRITICAL),
        )
        if played:
            self._last_critical_trigger_ms = ts_ms
            if speech_req is not None:
                self._mark_speech_scheduled_locked(AlertState.CRITICAL, ts_ms)
            return self._decision(
                ts_ms=ts_ms,
                sound_action="play_critical",
                played=True,
                suppression_reason=None,
            )

        return self._decision(
            ts_ms=ts_ms,
            sound_action="none",
            played=False,
            suppression_reason="playback_unavailable",
        )

    def _apply_target_transition_locked(
        self,
        *,
        prev_target: AlertState,
        prev_state: AlertState,
        new_target: AlertState,
        ts_ms: int,
        inactive_reason: str | None,
    ) -> AlertDecision:
        self._alert_state = new_target

        if new_target == AlertState.SILENT:
            if prev_target in {AlertState.WARNING, AlertState.CRITICAL} or prev_state in {
                AlertState.WARNING,
                AlertState.CRITICAL,
            }:
                self._stop_outputs_locked()
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="stop",
                    played=False,
                    suppression_reason=inactive_reason,
                )
            return self._decision(
                ts_ms=ts_ms,
                sound_action="none",
                played=False,
                suppression_reason=inactive_reason,
            )

        if new_target == AlertState.CRITICAL:
            return self._trigger_critical_locked(
                ts_ms,
                prev_target=prev_target,
                is_repeat=(prev_target == AlertState.CRITICAL and prev_state == AlertState.CRITICAL),
            )

        # new_target == AlertState.WARNING
        if prev_target == AlertState.WARNING and prev_state == AlertState.WARNING:
            return self._decision(
                ts_ms=ts_ms,
                sound_action="none",
                played=False,
                suppression_reason="audio_disabled" if not self._audio_enabled else "duplicate_same_state",
            )
        return self._trigger_warning_locked(ts_ms, prev_target=prev_target)

    def update(
        self,
        detection_state: AlertnessState | str,
        *,
        timestamp_ms: int | None = None,
        camera_connected: bool = True,
    ) -> AlertDecision:
        """Process one rule-based ``AlertnessState`` frame and update alert playback safely."""
        if not isinstance(camera_connected, bool):
            raise ValueError(f"camera_connected must be a bool, got {camera_connected!r}.")

        validated_state = _coerce_alertness_state(detection_state)
        ts_ms = self._resolve_timestamp_ms(timestamp_ms)
        new_target = map_detection_to_target_alert(
            validated_state,
            camera_connected=camera_connected,
        )
        inactive_reason = (
            "unknown_or_disconnected"
            if (not camera_connected or validated_state == AlertnessState.UNKNOWN)
            else None
        )

        with self._lock:
            if self._last_update_ms is not None and (self._last_update_ms - ts_ms) > 500:
                # Significant backwards clock jump resets prior session cooldown history safely
                self._last_warning_trigger_ms = None
                self._last_critical_trigger_ms = None
                self._last_warning_speech_ms = None
                self._last_critical_speech_ms = None

            prev_target = self._target_level
            prev_state = self._alert_state
            self._detection_state = validated_state
            self._camera_connected = camera_connected
            self._target_level = new_target
            self._last_update_ms = ts_ms
            self._last_update_wall_ms = int(time.monotonic() * 1000)

            if self._muted:
                self._alert_state = AlertState.MUTED
                if prev_state in {AlertState.WARNING, AlertState.CRITICAL}:
                    self._stop_outputs_locked()
                return self._decision(
                    ts_ms=ts_ms,
                    sound_action="none",
                    played=False,
                    suppression_reason="muted",
                )

            return self._apply_target_transition_locked(
                prev_target=prev_target,
                prev_state=prev_state,
                new_target=new_target,
                ts_ms=ts_ms,
                inactive_reason=inactive_reason,
            )

    def reset(self) -> None:
        """Reset transient alert state and cooldown timers while preserving volumes/mute config."""
        with self._lock:
            self._detection_state = AlertnessState.UNKNOWN
            self._camera_connected = False
            self._target_level = AlertState.SILENT
            self._alert_state = AlertState.MUTED if self._muted else AlertState.SILENT
            self._last_update_ms = None
            self._last_update_wall_ms = None
            self._last_warning_trigger_ms = None
            self._last_critical_trigger_ms = None
            self._last_warning_speech_ms = None
            self._last_critical_speech_ms = None
            self._stop_outputs_locked()

    def get_status(self) -> AlertManagerStatus:
        """Return a thread-safe snapshot of alert manager state."""
        speech_avail = self._speech_available_locked()
        voices = self._available_voices_locked()
        with self._lock:
            return AlertManagerStatus(
                alert_state=self._alert_state,
                detection_state=self._detection_state,
                target_level=self._target_level,
                camera_connected=self._camera_connected,
                muted=self._muted,
                audio_enabled=self._audio_enabled,
                warning_volume=self._warning_volume,
                critical_volume=self._critical_volume,
                last_warning_trigger_ms=self._last_warning_trigger_ms,
                last_critical_trigger_ms=self._last_critical_trigger_ms,
                last_update_ms=self._last_update_ms,
                speech_available=speech_avail,
                speech_enabled=self._speech_enabled,
                speech_cooldown_ms=self._speech_cooldown_ms,
                speech_voice=self._speech_voice,
                available_voices=voices,
                last_warning_speech_ms=self._last_warning_speech_ms,
                last_critical_speech_ms=self._last_critical_speech_ms,
            )

    def shutdown(self) -> None:
        """Stop alerts cleanly and shut down owned audio/speech resources."""
        self.reset()
        try:
            if self._owns_speech:
                self.speech_announcer.shutdown()
            else:
                self.speech_announcer.stop()
        except Exception:
            pass
        if self._owns_engine:
            self.engine.shutdown()
