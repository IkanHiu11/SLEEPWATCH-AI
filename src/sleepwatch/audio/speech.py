"""Offline spoken-announcement support and Windows SAPI TTS integration."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
from typing import Callable, Protocol, runtime_checkable

from sleepwatch.audio.tones import AudioError, scale_pcm16_wav_bytes
from sleepwatch.config import validate_audio_volume, validate_non_negative_ms

try:
    import winsound as _winsound
except ImportError:  # pragma: no cover - non-Windows hosts
    _winsound = None

DEFAULT_SPEECH_UNAVAILABLE_REASON: str = (
    "No offline text-to-speech engine or installed Windows SAPI voices are available in the current environment."
)

WARNING_SPEECH_TEXT: str = "Warning! You are getting drowsy. Please pay attention."
CRITICAL_SPEECH_TEXT: str = "Critical alert! Please stay awake and take a break."


class SpeechSynthesisError(AudioError):
    """Raised when local offline speech synthesis fails."""


def default_announcement_text(alert_level: str) -> str | None:
    """Return canonical Phase 7.4 announcement text for ``WARNING`` or ``CRITICAL`` states."""
    normalized = str(alert_level).upper()
    if normalized == "WARNING":
        return WARNING_SPEECH_TEXT
    if normalized == "CRITICAL":
        return CRITICAL_SPEECH_TEXT
    return None


@dataclass(frozen=True)
class SpeechAnnouncementRequest:
    """Structured request sent to an offline speech announcer."""

    alert_level: str
    message: str
    volume: float
    timestamp_ms: int
    voice_name: str | None = None

    def __post_init__(self) -> None:
        if not str(self.alert_level).strip():
            raise ValueError("alert_level cannot be blank.")
        if not str(self.message).strip():
            raise ValueError("message cannot be blank.")
        object.__setattr__(self, "volume", validate_audio_volume(self.volume, "volume"))
        object.__setattr__(
            self, "timestamp_ms", validate_non_negative_ms(self.timestamp_ms, "timestamp_ms")
        )
        if self.voice_name is not None:
            cleaned = str(self.voice_name).strip()
            object.__setattr__(self, "voice_name", cleaned or None)


@runtime_checkable
class SpeechAnnouncer(Protocol):
    """Protocol for pluggable, non-blocking offline spoken alert synthesizers."""

    def is_available(self) -> bool:
        """Return True only when a real offline TTS backend is genuinely ready."""

    def announce(self, request: SpeechAnnouncementRequest) -> bool:
        """Speak ``request.message`` asynchronously and return True if started."""

    def stop(self) -> None:
        """Interrupt any currently speaking or queued announcement."""

    def shutdown(self) -> None:
        """Release speech backend resources cleanly."""


class UnavailableSpeechAnnouncer:
    """Honest fallback announcer when no offline TTS backend is installed or ready."""

    availability_reason: str = DEFAULT_SPEECH_UNAVAILABLE_REASON

    def is_available(self) -> bool:
        return False

    def available_voices(self) -> list[str]:
        return []

    def announce(self, request: SpeechAnnouncementRequest) -> bool:
        del request
        return False

    def stop(self) -> None:
        return None

    def shutdown(self) -> None:
        return None


def _run_powershell_encoded(script: str, timeout_sec: float = 8.0) -> subprocess.CompletedProcess[str]:
    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell")
    if ps_exe is None:
        raise SpeechSynthesisError("Windows PowerShell executable not found.")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return subprocess.run(
        [ps_exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def probe_windows_sapi_voices(timeout_sec: float = 8.0) -> list[str]:
    """Query enabled Windows ``System.Speech`` offline voice names safely.

    Returns an empty list on non-Windows hosts or when speech registry/engines
    are unavailable (never fabricates voices).
    """
    if platform.system() != "Windows":
        return []
    ps_script = (
        "$ErrorActionPreference = 'Stop'\n"
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "try {\n"
        "  $s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name }\n"
        "} finally {\n"
        "  $s.Dispose()\n"
        "}\n"
    )
    try:
        res = _run_powershell_encoded(ps_script, timeout_sec=timeout_sec)
    except (OSError, subprocess.SubprocessError, SpeechSynthesisError):
        return []
    if res.returncode != 0:
        return []
    voices = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return voices


def synthesize_windows_sapi_wav(
    message: str,
    *,
    voice_name: str | None = None,
    timeout_sec: float = 12.0,
) -> bytes:
    """Synthesize full-scale mono/stereo PCM WAV bytes offline via Windows SAPI."""
    if platform.system() != "Windows":
        raise SpeechSynthesisError("Windows SAPI speech synthesis is only supported on Windows.")
    if not str(message).strip():
        raise ValueError("message cannot be empty.")

    with tempfile.TemporaryDirectory(prefix="sleepwatch_sapi_") as tmp_dir:
        out_path = Path(tmp_dir) / "utterance.wav"
        msg_b64 = base64.b64encode(message.encode("utf-8")).decode("ascii")
        voice_b64 = base64.b64encode((voice_name or "").encode("utf-8")).decode("ascii")
        path_b64 = base64.b64encode(str(out_path).encode("utf-8")).decode("ascii")

        ps_script = (
            "$ErrorActionPreference = 'Stop'\n"
            "Add-Type -AssemblyName System.Speech\n"
            "$msg = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('"
            + msg_b64
            + "'))\n"
            "$voice = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('"
            + voice_b64
            + "'))\n"
            "$out = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('"
            + path_b64
            + "'))\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "try {\n"
            "  if ($voice) { $s.SelectVoice($voice) }\n"
            "  $s.Volume = 100\n"
            "  $s.SetOutputToWaveFile($out)\n"
            "  $s.Speak($msg)\n"
            "  $s.SetOutputToNull()\n"
            "} finally {\n"
            "  $s.Dispose()\n"
            "}\n"
        )
        try:
            res = _run_powershell_encoded(ps_script, timeout_sec=timeout_sec)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SpeechSynthesisError(f"Offline speech synthesis subprocess failed: {exc}") from exc

        if res.returncode != 0 or not out_path.is_file():
            err_detail = (res.stderr or res.stdout or "SAPI returned no output").strip()
            raise SpeechSynthesisError(f"Offline SAPI synthesis failed: {err_detail}")

        wav_bytes = out_path.read_bytes()
        if len(wav_bytes) < 64:
            raise SpeechSynthesisError("Offline SAPI produced an empty WAV buffer.")
        return wav_bytes


# Cache host OS voice probe safely across repeated MonitoringService setups when using defaults
_HOST_VOICE_CACHE_LOCK = threading.Lock()
_HOST_VOICES_CACHED: list[str] | None = None


def _get_cached_host_voices() -> list[str]:
    global _HOST_VOICES_CACHED
    with _HOST_VOICE_CACHE_LOCK:
        if _HOST_VOICES_CACHED is None:
            _HOST_VOICES_CACHED = probe_windows_sapi_voices()
        return list(_HOST_VOICES_CACHED)


class WindowsSapiSpeechAnnouncer:
    """Offline Windows ``System.Speech`` synthesizer emitting cached PCM WAV buffers.

    Design properties:
    - Zero external pip installs, zero network calls, zero API keys.
    - Probes OS voices lazily on demand rather than slowing ``__init__``.
    - Caches full-amplitude SAPI WAV output per ``(message, voice_name)`` so repeat
      triggers and volume changes scale in ``<1 ms`` without re-invoking PowerShell.
    - Supports coordinated WAV delivery via ``AudioEngine`` (calling ``synthesize_wav``)
      or direct standalone playback via ``announce()``.
    """

    def __init__(
        self,
        *,
        default_voice: str | None = None,
        probe_fn: Callable[[], list[str]] | None = None,
        synth_fn: Callable[[str, str | None], bytes] | None = None,
    ) -> None:
        self._default_voice = default_voice.strip() if default_voice else None
        self._probe_fn = probe_fn or _get_cached_host_voices
        self._synth_fn = synth_fn or (
            lambda msg, voice: synthesize_windows_sapi_wav(msg, voice_name=voice)
        )
        self._lock = threading.Lock()
        self._probed: bool = False
        self._voices: list[str] = []
        self._raw_wav_cache: dict[tuple[str, str], bytes] = {}
        self._last_error: str | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def _ensure_probed_locked(self) -> None:
        if not self._probed:
            try:
                self._voices = [v for v in self._probe_fn() if str(v).strip()]
            except Exception as exc:
                self._voices = []
                self._last_error = str(exc) or type(exc).__name__
            self._probed = True

    def refresh_availability(self) -> list[str]:
        """Re-run voice discovery explicitly and return detected voice names."""
        with self._lock:
            self._probed = False
            self._ensure_probed_locked()
            return list(self._voices)

    def available_voices(self) -> list[str]:
        with self._lock:
            self._ensure_probed_locked()
            return list(self._voices)

    def is_available(self) -> bool:
        return len(self.available_voices()) > 0

    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def synthesize_wav(self, request: SpeechAnnouncementRequest) -> bytes:
        """Synthesize (or reuse cached) PCM16 WAV bytes scaled to ``request.volume``."""
        with self._lock:
            self._ensure_probed_locked()
            voices = list(self._voices)
            selected_voice = request.voice_name or self._default_voice

        if not voices:
            raise SpeechSynthesisError(DEFAULT_SPEECH_UNAVAILABLE_REASON)

        if selected_voice is not None and selected_voice not in voices:
            raise SpeechSynthesisError(
                f"Requested offline voice {selected_voice!r} is not installed."
            )

        cache_voice = selected_voice or ""
        cache_key = (request.message, cache_voice)
        with self._lock:
            raw_wav = self._raw_wav_cache.get(cache_key)

        if raw_wav is None:
            try:
                raw_wav = self._synth_fn(request.message, selected_voice)
            except SpeechSynthesisError:
                raise
            except Exception as exc:
                msg = str(exc) or type(exc).__name__
                with self._lock:
                    self._last_error = msg
                raise SpeechSynthesisError(f"Offline speech synthesis error: {msg}") from exc
            with self._lock:
                self._raw_wav_cache[cache_key] = raw_wav
                self._last_error = None

        return scale_pcm16_wav_bytes(raw_wav, request.volume)

    def announce(self, request: SpeechAnnouncementRequest) -> bool:
        """Synthesize and play speech asynchronously cleanly via local Windows sound output."""
        if _winsound is None or not self.is_available():
            return False
        wav_bytes = self.synthesize_wav(request)
        with self._lock:
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix="sleepwatch_tts_play_")
            wav_path = Path(self._temp_dir.name) / "speech_alert.wav"
            _winsound.PlaySound(None, _winsound.SND_PURGE)
            wav_path.write_bytes(wav_bytes)
            flags = _winsound.SND_FILENAME | _winsound.SND_ASYNC | _winsound.SND_NODEFAULT
            _winsound.PlaySound(str(wav_path), flags)
        return True

    def stop(self) -> None:
        if _winsound is None:
            return
        with self._lock:
            try:
                _winsound.PlaySound(None, _winsound.SND_PURGE)
            except RuntimeError:
                pass

    def shutdown(self) -> None:
        self.stop()
        with self._lock:
            self._raw_wav_cache.clear()
            if self._temp_dir is not None:
                try:
                    self._temp_dir.cleanup()
                finally:
                    self._temp_dir = None


def create_default_speech_announcer(voice_name: str | None = None) -> SpeechAnnouncer:
    """Create the platform-appropriate offline speech announcer without external network deps."""
    if platform.system() == "Windows":
        return WindowsSapiSpeechAnnouncer(default_voice=voice_name)
    return UnavailableSpeechAnnouncer()
