"""Native sample-byte custody, distinct from the provider's PCM16 wire format."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct

from aimusic.audio.restyle_wave import (
    MAX_WAV_SIZE, WaveEvidence, _inspect_container, _integer, read_pcm16_wav,
)


FLOAT_TO_PCM16 = "float32_to_pcm16_round_even_saturate_v1"
PCM16_TO_FLOAT = "pcm16_to_float32_exact_v1"


@dataclass(frozen=True)
class SourceConversion:
    chunk_index: int
    policy: str
    source_pcm_sha256: str
    request_pcm_sha256: str
    request_wav_sha256: str
    clipped_samples: int


@dataclass(frozen=True)
class PreparedSourceChunk:
    """Provider-ready bytes and explicit conversion evidence, if conversion occurred."""

    payload: bytes
    conversion: SourceConversion | None


def read_native_wav(payload: bytes, *, sample_rate: int, channels: int,
                    expected_frames: int, max_size: int,
                    require_activity: bool = False) -> tuple[WaveEvidence, bytes]:
    """Validate PCM16 or native FLOAT32 while retaining exact interleaved bytes."""
    _integer("sample_rate", sample_rate, 8_000, 192_000)
    _integer("channels", channels, 1, 2)
    _integer("expected_frames", expected_frames, 1, MAX_WAV_SIZE // 2)
    _integer("max_size", max_size, 44, MAX_WAV_SIZE)
    if type(require_activity) is not bool:
        raise ValueError("require_activity must be boolean")
    if not isinstance(payload, bytes) or not 44 <= len(payload) <= max_size:
        raise ValueError("native WAV size outside bounded range")
    rate, observed_channels, frames, width, start = _inspect_container(payload, native=True)
    if rate != sample_rate or observed_channels != channels:
        raise ValueError("native WAV sample rate or channels contradict source")
    if frames != expected_frames:
        raise ValueError("native WAV duration contradicts source")
    if width == 2:
        return read_pcm16_wav(payload, sample_rate=sample_rate, channels=channels,
                             expected_frames=expected_frames, tolerance_frames=0,
                             max_size=max_size, require_activity=require_activity)
    samples = payload[start:start + frames * channels * width]
    peak = 0.0
    for (value,) in struct.iter_unpack("<f", samples):
        if not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("native FLOAT samples must be finite and normalized to [-1, 1]")
        peak = max(peak, abs(value))
    if require_activity and peak == 0:
        raise ValueError("native WAV is unexpectedly silent")
    return WaveEvidence(rate, channels, frames, width, len(payload),
                        hashlib.sha256(payload).hexdigest(), peak,
                        hashlib.sha256(samples).hexdigest()), samples


def float32_to_pcm16(samples: bytes) -> tuple[bytes, int]:
    """Explicit bounded quantization; never used for bypassed native sample bytes."""
    result = bytearray()
    clipped = 0
    for (value,) in struct.iter_unpack("<f", samples):
        if not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("native FLOAT samples must be finite and normalized to [-1, 1]")
        rounded = round(value * 32768)
        limited = min(32767, max(-32768, rounded))
        clipped += limited != rounded
        result.extend(struct.pack("<h", limited))
    return bytes(result), clipped


def pcm16_to_float32(samples: bytes) -> bytes:
    """Every PCM16 value divided by 32768 is exactly representable as FLOAT32."""
    result = bytearray()
    for (value,) in struct.iter_unpack("<h", samples):
        result.extend(struct.pack("<f", value / 32768))
    return bytes(result)


def encode_float32_wav(samples: bytes, *, sample_rate: int, channels: int) -> bytes:
    """Wrap untouched native sample bytes; do not decode/requantize bypasses."""
    _integer("sample_rate", sample_rate, 8_000, 192_000)
    _integer("channels", channels, 1, 2)
    if (not isinstance(samples, bytes) or not 0 < len(samples) <= MAX_WAV_SIZE - 56
            or len(samples) % (channels * 4)):
        raise ValueError("FLOAT bytes must contain complete bounded frames")
    fmt = struct.pack("<HHIIHH", 3, channels, sample_rate, sample_rate * channels * 4,
                      channels * 4, 32)
    body = (b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
            + b"fact" + struct.pack("<II", 4, len(samples) // (channels * 4))
            + b"data" + struct.pack("<I", len(samples)) + samples)
    return b"RIFF" + struct.pack("<I", len(body)) + body


__all__ = ["FLOAT_TO_PCM16", "PCM16_TO_FLOAT", "PreparedSourceChunk", "SourceConversion",
           "encode_float32_wav", "float32_to_pcm16", "pcm16_to_float32", "read_native_wav"]
