"""Pure-stdlib PCM WAV tone synthesis and amplitude scaling for Smart Audio Alerts."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import struct
from typing import Sequence
import wave

from sleepwatch.config import validate_audio_volume

SAMPLE_RATE_HZ: int = 22_050
MAX_PCM16_AMPLITUDE: int = 24_000


class AudioError(RuntimeError):
    """Base exception for local audio subsystem errors."""


class AudioAssetError(AudioError):
    """Raised when a configured audio asset cannot be loaded or validated."""


@dataclass(frozen=True)
class ToneSegment:
    """Single synthesized sine burst followed by optional silence."""

    freq_hz: float
    duration_ms: int
    silence_after_ms: int = 0


WARNING_TONE_PATTERN: tuple[ToneSegment, ...] = (
    ToneSegment(freq_hz=587.33, duration_ms=140, silence_after_ms=60),
    ToneSegment(freq_hz=783.99, duration_ms=180, silence_after_ms=0),
)

CRITICAL_TONE_PATTERN: tuple[ToneSegment, ...] = (
    ToneSegment(freq_hz=987.77, duration_ms=150, silence_after_ms=60),
    ToneSegment(freq_hz=1174.66, duration_ms=150, silence_after_ms=60),
    ToneSegment(freq_hz=987.77, duration_ms=220, silence_after_ms=0),
)


def _render_segment_samples(
    segment: ToneSegment,
    volume: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> list[int]:
    tone_frames = max(1, int(sample_rate_hz * segment.duration_ms / 1000.0))
    fade_frames = max(1, min(tone_frames // 4, int(sample_rate_hz * 0.012)))
    peak_amp = MAX_PCM16_AMPLITUDE * volume

    samples: list[int] = []
    for idx in range(tone_frames):
        envelope = 1.0
        if idx < fade_frames:
            envelope = idx / fade_frames
        elif idx >= tone_frames - fade_frames:
            envelope = (tone_frames - 1 - idx) / fade_frames
        val = peak_amp * envelope * math.sin(2.0 * math.pi * segment.freq_hz * idx / sample_rate_hz)
        samples.append(max(-32767, min(32767, int(round(val)))))

    silence_frames = max(0, int(sample_rate_hz * segment.silence_after_ms / 1000.0))
    if silence_frames:
        samples.extend([0] * silence_frames)
    return samples


def encode_pcm16_wav(samples: Sequence[int], sample_rate_hz: int = SAMPLE_RATE_HZ) -> bytes:
    """Encode signed 16-bit mono PCM integer samples into a valid WAV byte buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        if samples:
            wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            wav.writeframes(b"")
    return buf.getvalue()


def synthesize_pattern_wav(
    pattern: Sequence[ToneSegment],
    volume: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> bytes:
    """Synthesize a mono PCM16 WAV byte stream for ``pattern`` scaled by ``volume``."""
    valid_volume = validate_audio_volume(volume, "volume")
    all_samples: list[int] = []
    for segment in pattern:
        all_samples.extend(_render_segment_samples(segment, valid_volume, sample_rate_hz))
    return encode_pcm16_wav(all_samples, sample_rate_hz=sample_rate_hz)


def scale_pcm16_wav_bytes(wav_bytes: bytes, volume: float) -> bytes:
    """Scale a mono/multi-channel 16-bit PCM WAV byte buffer by ``volume`` in memory."""
    valid_volume = validate_audio_volume(volume, "volume")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            n_channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            n_frames = wav.getnframes()
            raw_frames = wav.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioAssetError(f"Invalid WAV stream: {exc}") from exc

    if sampwidth != 2:
        raise AudioAssetError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 16-bit PCM."
        )

    total_samples = len(raw_frames) // 2
    unpacked = struct.unpack(f"<{total_samples}h", raw_frames)
    scaled = tuple(max(-32767, min(32767, int(round(s * valid_volume)))) for s in unpacked)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(n_channels)
        out.setsampwidth(sampwidth)
        out.setframerate(framerate)
        if scaled:
            out.writeframes(struct.pack(f"<{len(scaled)}h", *scaled))
    return buf.getvalue()


def get_wav_duration_ms(wav_bytes: bytes) -> int:
    """Return exact duration in milliseconds of a WAV byte buffer (0 if invalid/empty)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            framerate = wav.getframerate()
            n_frames = wav.getnframes()
            if framerate <= 0:
                return 0
            return int(round((n_frames / float(framerate)) * 1000.0))
    except (wave.Error, EOFError, OSError):
        return 0


def load_scaled_wav_file(path: Path, volume: float) -> bytes:
    """Load a PCM WAV file from disk and scale its amplitude by ``volume``."""
    valid_volume = validate_audio_volume(volume, "volume")
    resolved = Path(path)
    if not resolved.is_file():
        raise AudioAssetError(f"Configured audio file not found: {resolved}")

    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        raise AudioAssetError(f"Could not read WAV asset '{resolved}': {exc}") from exc
    return scale_pcm16_wav_bytes(raw_bytes, valid_volume)
