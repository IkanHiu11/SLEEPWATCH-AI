"""Non-blocking local audio playback engine for SLEEPWATCH AI."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import platform
import tempfile
import threading
import time
from typing import Any, Protocol, runtime_checkable

from sleepwatch.audio.tones import (
    CRITICAL_TONE_PATTERN,
    WARNING_TONE_PATTERN,
    AudioAssetError,
    AudioError,
    get_wav_duration_ms,
    load_scaled_wav_file,
    synthesize_pattern_wav,
)
from sleepwatch.config import AudioConfig, validate_audio_volume

try:
    import winsound as _winsound
except ImportError:  # pragma: no cover - non-Windows hosts
    _winsound = None


class AlertSoundType(str, Enum):
    """Supported alert sound severities."""

    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class AudioDeviceError(AudioError):
    """Raised when no audio device is available or hardware playback fails."""


@runtime_checkable
class AudioBackend(Protocol):
    """Abstract local audio output interface for testable playback."""

    def is_device_available(self) -> bool:
        """Return True if a local audio playback endpoint appears available."""

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        """Start playing synthesized WAV bytes cleanly (non-overlapping)."""

    def stop(self) -> None:
        """Stop any currently playing sound immediately."""

    def close(self) -> None:
        """Release any temporary resources held by the backend."""


class WinsoundAudioBackend:
    """Zero-dependency Windows local WAV playback via ``winsound`` + temp rotation."""

    def __init__(self) -> None:
        self._io_lock = threading.Lock()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._slot_counter: int = 0

    def is_device_available(self) -> bool:
        if platform.system() != "Windows" or _winsound is None:
            return False
        try:
            winmm = getattr(getattr(ctypes, "windll", None), "winmm", None)
            if winmm is None:
                return False
            return int(winmm.waveOutGetNumDevs()) > 0
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _ensure_temp_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="sleepwatch_audio_")
        return Path(self._temp_dir.name)

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        del sound_type, volume  # Volume and pattern are already encoded in wav_bytes
        if _winsound is None:
            raise AudioDeviceError("winsound is unavailable on this operating system.")
        if not self.is_device_available():
            raise AudioDeviceError("No Windows audio output device detected (waveOutGetNumDevs == 0).")

        with self._io_lock:
            temp_dir = self._ensure_temp_dir()
            # Purge before rotating the slot file so Windows releases the previous file handle
            _winsound.PlaySound(None, _winsound.SND_PURGE)
            slot_path = temp_dir / f"alert_{self._slot_counter % 4}.wav"
            self._slot_counter += 1
            slot_path.write_bytes(wav_bytes)
            flags = _winsound.SND_FILENAME | _winsound.SND_ASYNC | _winsound.SND_NODEFAULT
            _winsound.PlaySound(str(slot_path), flags)

    def stop(self) -> None:
        if _winsound is None:
            return
        with self._io_lock:
            try:
                _winsound.PlaySound(None, _winsound.SND_PURGE)
            except RuntimeError:
                pass

    def close(self) -> None:
        self.stop()
        with self._io_lock:
            if self._temp_dir is not None:
                try:
                    self._temp_dir.cleanup()
                finally:
                    self._temp_dir = None


@dataclass(frozen=True)
class _PlaybackRequest:
    generation: int
    sound_type: AlertSoundType
    volume: float
    replace_active: bool
    speech_request: Any = None
    speech_announcer: Any = None
    allow_interrupt_speech: bool = False


@dataclass(frozen=True)
class AudioPlaybackStatus:
    """Thread-safe observability snapshot for ``AudioEngine``."""

    audio_enabled: bool
    device_available: bool
    degraded: bool
    active_sound: AlertSoundType | None
    worker_alive: bool
    play_count: int
    stop_count: int
    failure_count: int
    last_error: str | None
    active_phase: str | None = None
    speech_play_count: int = 0
    speech_degraded: bool = False
    speech_error: str | None = None


class AudioEngine:
    """Thread-safe, non-blocking local audio engine with single-worker coalescing.

    Guarantees:
    - Calls to ``play()`` and ``stop()`` never block the caller/monitoring thread.
    - At most one background audio dispatcher thread exists while running, and
      ``shutdown()`` joins it cleanly so no thread lingers after exit.
    - Respects ``AudioConfig.audio_enabled = False`` by refusing playback safely.
    - Never makes network calls or relies on external cloud services.
    """

    def __init__(
        self,
        config: AudioConfig | None = None,
        backend: AudioBackend | None = None,
        *,
        tone_speech_gap_cap_ms: int | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        self._backend: AudioBackend = backend or WinsoundAudioBackend()
        self._tone_speech_gap_cap_ms = tone_speech_gap_cap_ms

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._shutting_down: bool = False
        self._audio_enabled: bool = self.config.audio_enabled

        self._generation: int = 0
        self._cancel_speech_gen: int = 0
        self._pending: _PlaybackRequest | None = None
        self._active_sound: AlertSoundType | None = None
        self._active_phase: str | None = None  # "TONE" | "SPEECH" | None
        self._worker_busy: bool = False

        self._degraded: bool = False
        self._last_error: str | None = None
        self._play_count: int = 0
        self._stop_count: int = 0
        self._failure_count: int = 0
        self._speech_play_count: int = 0
        self._speech_degraded: bool = False
        self._speech_error: str | None = None
        self._wav_cache: dict[tuple[AlertSoundType, int], bytes] = {}

    def _default_volume_for(self, sound_type: AlertSoundType) -> float:
        return (
            self.config.critical_volume
            if sound_type == AlertSoundType.CRITICAL
            else self.config.warning_volume
        )

    def _build_wav_bytes(self, sound_type: AlertSoundType, volume: float) -> bytes:
        quantized_vol = int(round(volume * 1000))
        cache_key = (sound_type, quantized_vol)
        cached = self._wav_cache.get(cache_key)
        if cached is not None:
            return cached

        custom_path = (
            self.config.critical_sound_path
            if sound_type == AlertSoundType.CRITICAL
            else self.config.warning_sound_path
        )
        if custom_path is not None:
            wav_bytes = load_scaled_wav_file(custom_path, volume=volume)
        else:
            pattern = (
                CRITICAL_TONE_PATTERN
                if sound_type == AlertSoundType.CRITICAL
                else WARNING_TONE_PATTERN
            )
            wav_bytes = synthesize_pattern_wav(pattern, volume=volume)

        self._wav_cache[cache_key] = wav_bytes
        return wav_bytes

    def _ensure_worker_locked(self) -> None:
        if self._shutting_down:
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="SleepWatchAudioEngine",
                daemon=True,
            )
            self._worker.start()

    def _handle_failure(self, exc: Exception, strict: bool = False) -> None:
        msg = str(exc) or type(exc).__name__
        with self._lock:
            self._failure_count += 1
            self._degraded = True
            self._active_sound = None
            self._last_error = msg
        if strict and self.config.device_failure_mode == "raise":
            if isinstance(exc, AudioError):
                raise exc
            raise AudioDeviceError(msg) from exc

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable engine playback safely at runtime."""
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a bool, got {enabled!r}.")
        with self._lock:
            self._audio_enabled = enabled
        if not enabled:
            self.stop()

    def check_device(self) -> bool:
        """Probe audio output device availability without altering state outside locks."""
        try:
            available = bool(self._backend.is_device_available())
        except Exception as exc:
            self._handle_failure(exc, strict=True)
            return False

        if not available:
            err = AudioDeviceError("No audio playback device available.")
            self._handle_failure(err, strict=True)
            return False

        with self._lock:
            self._degraded = False
            self._last_error = None
        return True

    def play(
        self,
        sound_type: AlertSoundType | str,
        volume: float | None = None,
        *,
        replace_active: bool = True,
        speech_request: Any = None,
        speech_announcer: Any = None,
        allow_interrupt_speech: bool = False,
    ) -> bool:
        """Schedule non-blocking coordinated tone (and optional speech) playback.

        Returns True if accepted for playback, or False when disabled, shutting
        down, or suppressed to avoid duplicate/overlapping/interrupted alerts.
        """
        resolved_type = (
            sound_type
            if isinstance(sound_type, AlertSoundType)
            else AlertSoundType(str(sound_type))
        )
        resolved_volume = validate_audio_volume(
            self._default_volume_for(resolved_type) if volume is None else volume,
            "volume",
        )

        with self._lock:
            if self._shutting_down or not self._audio_enabled:
                return False

            current_or_pending = (
                self._pending.sound_type if self._pending is not None else self._active_sound
            )
            if not replace_active:
                if current_or_pending == resolved_type:
                    return False
                if (
                    current_or_pending == AlertSoundType.CRITICAL
                    and resolved_type == AlertSoundType.WARNING
                ):
                    return False

            # Protect active spoken announcements against same/lower-priority tone interruption
            if self._active_phase == "SPEECH" and not allow_interrupt_speech:
                if self._active_sound == AlertSoundType.CRITICAL:
                    return False
                if self._active_sound == resolved_type:
                    return False

            self._ensure_worker_locked()
            self._generation += 1
            self._pending = _PlaybackRequest(
                generation=self._generation,
                sound_type=resolved_type,
                volume=resolved_volume,
                replace_active=replace_active,
                speech_request=speech_request,
                speech_announcer=speech_announcer,
                allow_interrupt_speech=allow_interrupt_speech,
            )
            self._cond.notify_all()
            return True

    def cancel_pending_speech(self) -> None:
        """Cancel queued or currently playing speech without aborting non-speech tone state."""
        stop_active_speech = False
        with self._lock:
            self._cancel_speech_gen = self._generation
            if self._pending is not None and self._pending.speech_request is not None:
                self._pending = _PlaybackRequest(
                    generation=self._pending.generation,
                    sound_type=self._pending.sound_type,
                    volume=self._pending.volume,
                    replace_active=self._pending.replace_active,
                    speech_request=None,
                    speech_announcer=None,
                    allow_interrupt_speech=self._pending.allow_interrupt_speech,
                )
            if self._active_phase == "SPEECH":
                self._active_phase = None
                stop_active_speech = True
            self._cond.notify_all()
        if stop_active_speech:
            try:
                self._backend.stop()
            except Exception as exc:
                self._handle_failure(exc, strict=False)

    def stop(self) -> None:
        """Cancel pending audio/speech and immediately stop active playback."""
        with self._lock:
            had_activity = (
                self._pending is not None
                or self._active_sound is not None
                or self._active_phase is not None
            )
            self._generation += 1
            self._cancel_speech_gen = self._generation
            self._pending = None
            self._active_sound = None
            self._active_phase = None
            if had_activity:
                self._stop_count += 1
            self._cond.notify_all()

        try:
            self._backend.stop()
        except Exception as exc:
            self._handle_failure(exc, strict=False)

    def wait_idle(self, timeout_sec: float = 2.0) -> bool:
        """Wait until pending requests and active sequencing finish cleanly (for tests/shutdown)."""
        with self._cond:
            return self._cond.wait_for(
                lambda: self._pending is None and not self._worker_busy,
                timeout=timeout_sec,
            )

    def _interruptible_wait_locked(self, generation: int, duration_ms: int, *, stop_on_speech_cancel: bool) -> bool:
        """Wait interruptibly while holding ``_cond``. Returns True if still valid."""
        if duration_ms <= 0:
            return not self._shutting_down and self._generation == generation and (
                not stop_on_speech_cancel or self._cancel_speech_gen < generation
            )
        deadline = time.monotonic() + (duration_ms / 1000.0)
        while True:
            if self._shutting_down or self._generation != generation:
                return False
            if stop_on_speech_cancel and self._cancel_speech_gen >= generation:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return True
            self._cond.wait(timeout=remaining)

    def _run_coordinated_speech(self, req: _PlaybackRequest, tone_dur_ms: int) -> None:
        announcer = req.speech_announcer
        speech_req = req.speech_request
        if announcer is None or speech_req is None:
            return

        gap_ms = tone_dur_ms
        if self._tone_speech_gap_cap_ms is not None:
            gap_ms = min(gap_ms, max(0, int(self._tone_speech_gap_cap_ms)))

        with self._cond:
            should_speak = self._interruptible_wait_locked(
                req.generation, gap_ms, stop_on_speech_cancel=True
            )
        if not should_speak:
            return

        try:
            if not announcer.is_available():
                raise AudioError("Offline speech announcer is unavailable.")

            synth_fn = getattr(announcer, "synthesize_wav", None)
            if callable(synth_fn):
                speech_wav = synth_fn(speech_req)
                speech_ms = get_wav_duration_ms(speech_wav)
                if self._tone_speech_gap_cap_ms is not None:
                    speech_ms = min(speech_ms, max(0, int(self._tone_speech_gap_cap_ms)))

                with self._lock:
                    if (
                        self._shutting_down
                        or self._generation != req.generation
                        or self._cancel_speech_gen >= req.generation
                    ):
                        return
                    self._active_phase = "SPEECH"

                self._backend.play_wav(speech_wav, req.sound_type, speech_req.volume)
                with self._cond:
                    if self._generation == req.generation and not self._shutting_down:
                        self._speech_play_count += 1
                        self._speech_degraded = False
                        self._speech_error = None
                        self._interruptible_wait_locked(
                            req.generation, speech_ms, stop_on_speech_cancel=True
                        )
            else:
                with self._lock:
                    if (
                        self._shutting_down
                        or self._generation != req.generation
                        or self._cancel_speech_gen >= req.generation
                    ):
                        return
                    self._active_phase = "SPEECH"

                if announcer.announce(speech_req):
                    est_ms = int(getattr(announcer, "estimated_duration_ms", 0) or 0)
                    if self._tone_speech_gap_cap_ms is not None:
                        est_ms = min(est_ms, max(0, int(self._tone_speech_gap_cap_ms)))
                    with self._cond:
                        if self._generation == req.generation and not self._shutting_down:
                            self._speech_play_count += 1
                            self._speech_degraded = False
                            self._speech_error = None
                            if est_ms > 0:
                                self._interruptible_wait_locked(
                                    req.generation, est_ms, stop_on_speech_cancel=True
                                )
        except Exception as speech_exc:
            msg = str(speech_exc) or type(speech_exc).__name__
            with self._lock:
                self._speech_degraded = True
                self._speech_error = msg
        finally:
            with self._lock:
                if self._active_phase == "SPEECH":
                    self._active_phase = None

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._shutting_down and self._pending is None:
                    self._cond.wait()

                if self._shutting_down:
                    return

                req = self._pending
                self._pending = None
                if req is None:
                    continue
                self._worker_busy = True

            try:
                if not self._backend.is_device_available():
                    raise AudioDeviceError("Audio output device is unavailable.")

                wav_bytes = self._build_wav_bytes(req.sound_type, req.volume)
                tone_dur_ms = get_wav_duration_ms(wav_bytes)

                with self._lock:
                    cancelled = self._shutting_down or (req.generation != self._generation)
                    if not cancelled:
                        self._active_sound = req.sound_type
                        self._active_phase = "TONE"

                if not cancelled:
                    self._backend.play_wav(wav_bytes, req.sound_type, req.volume)
                    with self._lock:
                        if req.generation == self._generation and not self._shutting_down:
                            self._play_count += 1
                            self._degraded = False
                            self._last_error = None
                        else:
                            self._active_sound = None
                            self._active_phase = None

                    if (
                        req.speech_request is not None
                        and req.speech_announcer is not None
                        and req.generation == self._generation
                        and not self._shutting_down
                    ):
                        self._run_coordinated_speech(req, tone_dur_ms)
            except (AudioError, OSError, RuntimeError, ValueError) as exc:
                self._handle_failure(exc, strict=False)
            except Exception as exc:  # pragma: no cover - defensive guard
                self._handle_failure(exc, strict=False)
            finally:
                with self._cond:
                    if self._active_phase is not None and self._pending is None:
                        self._active_phase = None
                    self._worker_busy = False
                    self._cond.notify_all()

    def get_status(self) -> AudioPlaybackStatus:
        """Return a thread-safe snapshot of current audio engine state."""
        with self._lock:
            enabled = self._audio_enabled
            degraded = self._degraded
            active = self._active_sound
            active_phase = self._active_phase
            worker = self._worker
            worker_alive = worker is not None and worker.is_alive()
            play_count = self._play_count
            stop_count = self._stop_count
            failure_count = self._failure_count
            last_error = self._last_error
            speech_play_count = self._speech_play_count
            speech_degraded = self._speech_degraded
            speech_error = self._speech_error

        try:
            device_available = bool(self._backend.is_device_available())
        except Exception:
            device_available = False

        return AudioPlaybackStatus(
            audio_enabled=enabled,
            device_available=device_available,
            degraded=degraded,
            active_sound=active,
            worker_alive=worker_alive,
            play_count=play_count,
            stop_count=stop_count,
            failure_count=failure_count,
            last_error=last_error,
            active_phase=active_phase,
            speech_play_count=speech_play_count,
            speech_degraded=speech_degraded,
            speech_error=speech_error,
        )

    def shutdown(self, timeout_sec: float = 2.0) -> None:
        """Stop active playback, terminate the worker thread cleanly, and free resources."""
        with self._cond:
            self._shutting_down = True
            self._generation += 1
            self._pending = None
            self._active_sound = None
            worker = self._worker
            self._cond.notify_all()

        try:
            self._backend.stop()
        except Exception as exc:
            self._handle_failure(exc, strict=False)

        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout_sec)

        with self._lock:
            if worker is not None and not worker.is_alive():
                self._worker = None
            self._wav_cache.clear()

        try:
            self._backend.close()
        except Exception as exc:
            self._handle_failure(exc, strict=False)
