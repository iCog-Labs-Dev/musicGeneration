"""Bounded RIFF PCM metadata inspection without a decoder or array library."""
from __future__ import annotations

from dataclasses import dataclass
import struct


@dataclass(frozen=True)
class WaveMetadata:
    frames: int
    sample_rate: int
    channels: int


def inspect_pcm(data: bytes) -> WaveMetadata:
    if (not isinstance(data, bytes) or not 12 <= len(data) <= 64 * 1024**2
            or data[:4] != b'RIFF' or data[8:12] != b'WAVE'
            or struct.unpack_from('<I', data, 4)[0] + 8 != len(data)):
        raise ValueError('candidate is not a complete bounded RIFF WAV')
    offset = 12
    fmt = None
    data_size = None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError('incomplete WAV chunk header')
        kind, size = data[offset:offset + 4], struct.unpack_from('<I', data, offset + 4)[0]
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(data):
            raise ValueError('incomplete WAV chunk payload')
        if kind == b'fmt ':
            if fmt is not None or size < 16:
                raise ValueError('duplicate or incomplete WAV format')
            fmt = data[start:start + size]
        elif kind == b'data':
            if data_size is not None:
                raise ValueError('duplicate WAV data')
            data_size = size
    if fmt is None or data_size is None:
        raise ValueError('missing WAV format or data')
    encoding, channels, rate, byte_rate, alignment, bits = struct.unpack_from('<HHIIHH', fmt)
    if encoding == 0xfffe:
        if (len(fmt) < 40 or struct.unpack_from('<H', fmt, 16)[0] < 22
                or fmt[28:40] != bytes.fromhex('00001000800000aa00389b71')):
            raise ValueError('unsupported extensible WAV subtype')
        valid_bits = struct.unpack_from('<H', fmt, 18)[0]
        if not 0 < valid_bits <= bits:
            raise ValueError('invalid extensible WAV bit depth')
        encoding = struct.unpack_from('<I', fmt, 24)[0]
    if ((encoding == 1 and bits not in (8, 16, 24, 32))
            or (encoding == 3 and bits not in (32, 64)) or encoding not in (1, 3)
            or channels not in (1, 2) or not 8000 <= rate <= 96000
            or alignment != channels * (bits // 8) or byte_rate != rate * alignment
            or data_size % alignment):
        raise ValueError('unsupported or contradictory PCM WAV metadata')
    frames = data_size // alignment
    if not 0 < frames <= 16_000_000 or frames / rate > 600:
        raise ValueError('PCM exceeds bounded scorer domain')
    return WaveMetadata(frames, rate, channels)
