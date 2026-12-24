"""Bounded, exact PCM16 WAV custody for provider responses and reconstruction."""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import struct
import sys
import wave
from typing import Any

from aimusic.audio.restyle_model import ProviderRequest, ProviderResponse


MAX_WAV_SIZE = 512 * 1024**2


def _integer(name: str, value: int, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} outside bounded integer range")


@dataclass(frozen=True)
class WaveEvidence:
    sample_rate: int
    channels: int
    frames: int
    sample_width: int
    size: int
    sha256: str
    peak: int | float
    pcm_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundWaveEvidence:
    request_sha256: str
    attempt_sha256: str
    expected_frames: int
    tolerance_frames: int
    wave: WaveEvidence

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _inspect_container(payload: bytes, *, native: bool = False) -> tuple[int, int, int, int, int]:
    """Reject RIFF ambiguities the standard reader intentionally tolerates."""
    if (payload[:4] != b"RIFF" or payload[8:12] != b"WAVE"
            or struct.unpack_from("<I", payload, 4)[0] + 8 != len(payload)):
        raise ValueError("provider response is not a complete RIFF WAV")
    offset = 12
    fmt: bytes | None = None
    data_size: int | None = None
    data_start = 0
    count = 0
    while offset < len(payload):
        count += 1
        if count > 128 or offset + 8 > len(payload):
            raise ValueError("unbounded or incomplete WAV chunk headers")
        kind = payload[offset:offset + 4]
        size = struct.unpack_from("<I", payload, offset + 4)[0]
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(payload):
            raise ValueError("WAV chunk payload is truncated")
        if kind == b"fmt ":
            if fmt is not None or data_size is not None or size not in (16, 18):
                raise ValueError("duplicate, unordered, or unsupported WAV format")
            fmt = payload[start:start + size]
        elif kind == b"data":
            if data_size is not None or fmt is None:
                raise ValueError("duplicate or unordered WAV data")
            data_size = size
            data_start = start
    if fmt is None or data_size is None:
        raise ValueError("missing WAV format or data")
    encoding, channels, rate, byte_rate, alignment, bits = struct.unpack_from("<HHIIHH", fmt)
    allowed = ((1, 16), (3, 32)) if native else ((1, 16),)
    if ((encoding, bits) not in allowed or (len(fmt) == 18 and fmt[16:] != b"\0\0")):
        message = "native WAV must be PCM16 or FLOAT32" if native else "provider WAV must be uncompressed PCM16"
        raise ValueError(message)
    width = bits // 8
    if (channels not in (1, 2) or alignment != channels * width
            or byte_rate != rate * alignment or data_size % alignment):
        raise ValueError("contradictory WAV alignment, channels, or incomplete frame")
    return rate, channels, data_size // alignment, width, data_start


def read_pcm16_wav(payload: bytes, *, sample_rate: int, channels: int,
                   expected_frames: int, tolerance_frames: int,
                   max_size: int, require_activity: bool = True) -> tuple[WaveEvidence, bytes]:
    """Read complete interleaved PCM16 bytes, without downmixing or conversion.

    Tolerance permits trailing frames only. Short responses cannot reconstruct the
    requested horizon without inventing samples, so they always fail.
    """
    _integer("sample_rate", sample_rate, 8_000, 192_000)
    _integer("channels", channels, 1, 2)
    _integer("expected_frames", expected_frames, 1, MAX_WAV_SIZE // 2)
    _integer("max_size", max_size, 44, MAX_WAV_SIZE)
    _integer("WAV duration tolerance", tolerance_frames, 0, sample_rate)
    if type(require_activity) is not bool:
        raise ValueError("require_activity must be boolean")
    if not isinstance(payload, bytes) or not 44 <= len(payload) <= max_size:
        raise ValueError("provider WAV size outside bounded range")
    observed_rate, observed_channels, frame_count, _, _ = _inspect_container(payload)
    if observed_rate != sample_rate or observed_channels != channels:
        raise ValueError("provider WAV sample rate or channels contradict request")
    if not expected_frames <= frame_count <= expected_frames + tolerance_frames:
        raise ValueError("provider WAV duration contradicts request")
    try:
        with wave.open(BytesIO(payload), "rb") as source:
            if (source.getnframes() != frame_count or source.getsampwidth() != 2
                    or source.getcomptype() != "NONE"):
                raise ValueError("WAV reader contradicts PCM16 frame metadata")
            frames = source.readframes(frame_count)
            if source.readframes(1):
                raise ValueError("WAV contains undeclared trailing frames")
    except (EOFError, wave.Error) as exc:
        raise ValueError("provider response is not a complete WAV") from exc
    if len(frames) != frame_count * channels * 2:
        raise ValueError("provider WAV frame payload is truncated")
    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max((abs(value) for value in samples), default=0)
    if require_activity and peak == 0:
        raise ValueError("provider WAV is unexpectedly silent")
    evidence = WaveEvidence(observed_rate, observed_channels, frame_count, 2,
                            len(payload), hashlib.sha256(payload).hexdigest(), peak,
                            hashlib.sha256(frames).hexdigest())
    return evidence, frames


def validate_returned_wav(payload: bytes, *, sample_rate: int, channels: int,
                          expected_frames: int, tolerance_frames: int,
                          max_size: int, require_activity: bool = True) -> WaveEvidence:
    """Compatibility entry point for the provider adapter's bounded WAV reader."""
    evidence, _ = read_pcm16_wav(
        payload, sample_rate=sample_rate, channels=channels,
        expected_frames=expected_frames, tolerance_frames=tolerance_frames,
        max_size=max_size, require_activity=require_activity)
    return evidence


def validate_response_wav(payload: bytes, request: ProviderRequest,
                          response: ProviderResponse, *,
                          tolerance_frames: int) -> BoundWaveEvidence:
    """Bind exact returned bytes and frame policy to immutable request/response IDs."""
    request.__post_init__()
    response.__post_init__()
    if response.request_sha256 != request.sha256:
        raise ValueError("WAV response contradicts request identity")
    evidence = validate_returned_wav(
        payload, sample_rate=request.sample_rate, channels=request.channels,
        expected_frames=request.expected_frames, tolerance_frames=tolerance_frames,
        max_size=request.max_response_size)
    if response.size != evidence.size or response.sha256 != evidence.sha256:
        raise ValueError("WAV response size or digest contradicts exact bytes")
    return BoundWaveEvidence(request.sha256, response.attempt_sha256,
                             request.expected_frames, tolerance_frames, evidence)


def encode_pcm16_wav(pcm: bytes, *, sample_rate: int, channels: int) -> bytes:
    """Wrap exact little-endian interleaved sample bytes in a canonical WAV header."""
    _integer("sample_rate", sample_rate, 8_000, 192_000)
    _integer("channels", channels, 1, 2)
    if (not isinstance(pcm, bytes) or not 0 < len(pcm) <= MAX_WAV_SIZE - 44
            or len(pcm) % (channels * 2)):
        raise ValueError("PCM bytes must contain complete bounded frames")
    output = BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm)
    return output.getvalue()


__all__ = ["BoundWaveEvidence", "MAX_WAV_SIZE", "WaveEvidence", "encode_pcm16_wav",
           "read_pcm16_wav", "validate_response_wav", "validate_returned_wav"]
