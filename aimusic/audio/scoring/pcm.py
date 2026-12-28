"""Bounded finite WAV decoding shared by offline waveform scorers.

Callers must supply an immutable admitted snapshot, not reopen live source paths
mid-analysis. This module validates media, not artifact/provenance identities.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import struct

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PCMLimits:
    max_bytes: int = 64 * 1024**2
    max_frames: int = 16_000_000
    max_duration_sec: float = 1800.0

    def __post_init__(self) -> None:
        for name in ('max_bytes', 'max_frames'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if (isinstance(self.max_duration_sec, bool)
                or not isinstance(self.max_duration_sec, (int, float))
                or not math.isfinite(self.max_duration_sec) or self.max_duration_sec <= 0):
            raise ValueError('max_duration_sec must be finite and positive')


def _metadata(rate: int, channels: int, frames: int, limits: PCMLimits) -> None:
    if type(rate) is not int or not 8000 <= rate <= 96000:
        raise ValueError('PCM sample rate must be between 8000 and 96000 Hz')
    if type(channels) is not int or channels not in (1, 2):
        raise ValueError('PCM requires one or two channels')
    if not 0 < frames <= limits.max_frames:
        raise ValueError('PCM frame count outside bounded range')
    if frames / rate > limits.max_duration_sec:
        raise ValueError('PCM duration outside bounded range')


@dataclass(frozen=True)
class PCM:
    """Read-only float64 mono copy; channels describes the original media."""

    samples: NDArray[np.float64]
    sample_rate: int
    channels: int

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples)
        if samples.ndim != 1 or samples.dtype.kind not in 'fiu':
            raise ValueError('PCM analysis samples must be one-dimensional real numbers')
        _metadata(self.sample_rate, self.channels, len(samples), PCMLimits())
        if not np.all(np.isfinite(samples)) or (np.any(samples < -1.0) or np.any(samples > 1.0)):
            raise ValueError('PCM samples must be finite normalized values in [-1, 1]')
        copied = np.array(samples, dtype=np.float64, copy=True)
        copied.setflags(write=False)
        object.__setattr__(self, 'samples', copied)

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class PCMMetadata:
    sample_rate: int
    channels: int
    frames: int
    subtype: str

    @property
    def duration_sec(self) -> float:
        return self.frames / self.sample_rate


def _wave_container(data: bytes) -> int:
    # libsndfile may tolerate truncated RIFF lengths; a scorer must not silently
    # accept a short decode. Require complete chunks before touching the decoder.
    if (len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE'
            or struct.unpack_from('<I', data, 4)[0] + 8 != len(data)):
        raise ValueError('candidate is not a complete bounded RIFF WAV')
    offset = 12
    data_chunks = 0
    data_size = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError('incomplete WAV chunk header')
        size = struct.unpack_from('<I', data, offset + 4)[0]
        if data[offset:offset + 4] == b'data':
            data_chunks += 1
            data_size = size
        offset += 8 + size + size % 2
        if offset > len(data):
            raise ValueError('incomplete WAV chunk payload')
    if data_chunks != 1:
        raise ValueError('WAV requires exactly one PCM data chunk')
    return data_size


def _read_bounded(source: bytes | Path | str, limits: PCMLimits) -> bytes:
    if isinstance(source, bytes):
        data = source
    else:
        with Path(source).open('rb') as stream:
            data = stream.read(limits.max_bytes + 1)
    if len(data) > limits.max_bytes:
        raise ValueError('PCM encoded byte budget exceeded')
    return data


def inspect_pcm(source: bytes | Path | str, *, limits: PCMLimits = PCMLimits()) -> PCMMetadata:
    """Validate bounded WAV structure and return metadata without decoding PCM."""
    import soundfile as sf

    limits.__post_init__()
    data = _read_bounded(source, limits)
    data_size = _wave_container(data)
    try:
        with sf.SoundFile(io.BytesIO(data)) as stream:
            _metadata(stream.samplerate, stream.channels, stream.frames, limits)
            widths = {'PCM_U8': 1, 'PCM_16': 2, 'PCM_24': 3, 'PCM_32': 4,
                      'FLOAT': 4, 'DOUBLE': 8}
            if stream.format not in ('WAV', 'WAVEX') or stream.subtype not in widths:
                raise ValueError('candidate must be uncompressed PCM WAV')
            if data_size != stream.frames * stream.channels * widths[stream.subtype]:
                raise ValueError('PCM data chunk contains an incomplete frame')
            return PCMMetadata(stream.samplerate, stream.channels, stream.frames, stream.subtype)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f'candidate is not readable PCM WAV: {exc}') from exc


def load_pcm(source: bytes | Path | str, *, limits: PCMLimits = PCMLimits()) -> PCM:
    """Decode admitted PCM WAV bytes/path with bounds checked before allocation.

    Supports normalized integer PCM and IEEE float WAV, mono/stereo only. There
    is no resampling, peak normalization, channel selection, or silence trimming.
    """
    import soundfile as sf

    limits.__post_init__()
    data = _read_bounded(source, limits)
    metadata = inspect_pcm(data, limits=limits)
    try:
        with sf.SoundFile(io.BytesIO(data)) as stream:
            samples = stream.read(dtype='float64', always_2d=True)
            if len(samples) != metadata.frames:
                raise ValueError('incomplete PCM decode')
            if not np.all(np.isfinite(samples)) or (np.any(samples < -1.0) or np.any(samples > 1.0)):
                raise ValueError('PCM samples must be finite normalized values in [-1, 1]')
            # Fixed left-to-right arithmetic mean. Reject bad channels *before*
            # mixing; cancellation must not conceal nonfinite or clipped input.
            mono = samples[:, 0] if metadata.channels == 1 else (samples[:, 0] + samples[:, 1]) * 0.5
            return PCM(mono, metadata.sample_rate, metadata.channels)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f'candidate is not readable PCM WAV: {exc}') from exc
