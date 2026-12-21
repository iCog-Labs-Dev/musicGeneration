"""Pure non-real-time MTS bulk-tuning interchange (SysEx data, without F0/F7).

This is tuning data, not evidence that any synthesizer honors the tuning.
Only the established 128-key, program-based bulk dump is supported.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

MTS_BULK_LENGTH = 406


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _seven_bit(value: int, field: str) -> None:
    if type(value) is not int or not 0 <= value <= 127:
        raise ValueError(f'MTS {field} must be a 7-bit integer')


@dataclass(frozen=True)
class MTSFrequency:
    """One exact quantized semitone / 14-bit fraction (not the sentinel)."""

    semitone: int
    fraction: int

    def __post_init__(self) -> None:
        _seven_bit(self.semitone, 'semitone')
        if type(self.fraction) is not int or not 0 <= self.fraction <= 16383:
            raise ValueError('MTS fraction must be a 14-bit integer')
        if self.semitone == 127 and self.fraction == 16383:
            raise ValueError('MTS 7F 7F 7F is the no-change sentinel, not a frequency')

    @property
    def midi_pitch(self) -> float:
        return self.semitone + self.fraction / 16384.0

    @property
    def frequency_hz(self) -> float:
        return 440.0 * 2.0 ** ((self.midi_pitch - 69) / 12.0)

    @classmethod
    def from_midi_pitch(cls, pitch: float) -> MTSFrequency | None:
        """Quantize a finite pitch in [0,128), preserving legacy rounding.

        Rounding beyond the upper bound produces no-change. The adjacent
        reserved sentinel is avoided by one quantization step, as in export.
        Invalid inputs are rejected rather than clamped.
        """
        if not _finite_number(pitch) or not 0 <= pitch < 128:
            raise ValueError('MTS pitch must be finite and in [0,128)')
        semitone = int(pitch)
        fraction = round((pitch - semitone) * 16384)
        if fraction == 16384:
            semitone += 1
            fraction = 0
        if semitone > 127:
            return None
        if semitone == 127 and fraction == 16383:
            fraction = 16382
        return cls(semitone, fraction)


@dataclass(frozen=True)
class MTSBulkDump:
    """Immutable 128-key table; ``None`` means leave that key unchanged.

    Names are at most 16 printable ASCII characters, NUL-padded on the wire.
    Device and program values are 0..127 (127 is the all-devices ID).
    """

    device_id: int
    program: int
    name: str
    entries: tuple[MTSFrequency | None, ...]

    def __post_init__(self) -> None:
        _seven_bit(self.device_id, 'device ID')
        _seven_bit(self.program, 'program')
        if (not isinstance(self.name, str) or len(self.name) > 16
                or any(not 32 <= ord(c) <= 126 for c in self.name)):
            raise ValueError('MTS name must contain at most 16 printable ASCII characters')
        entries = tuple(self.entries)
        if len(entries) != 128 or any(e is not None and not isinstance(e, MTSFrequency) for e in entries):
            raise ValueError('MTS table needs exactly 128 frequency or no-change entries')
        object.__setattr__(self, 'entries', entries)


def edo_mts_bulk_dump(n: int, base_tuning: float) -> MTSBulkDump:
    """Build the established EDO key mapping without depending on renderer types."""
    if type(n) is not int or n <= 0:
        raise ValueError('MTS EDO division count must be a positive integer')
    if not _finite_number(base_tuning):
        raise ValueError('MTS base tuning must be finite')
    anchor = math.floor(base_tuning + 0.5)
    entries = []
    for key in range(128):
        target = base_tuning + (key - anchor) * (12.0 / n)
        entries.append(MTSFrequency.from_midi_pitch(target) if 0 <= target < 128 else None)
    return MTSBulkDump(127, 0, f'{n}-EDO MTS'[:16], tuple(entries))


def _checksum(data: Sequence[int]) -> int:
    checksum = 0
    for value in data:
        checksum ^= value
    return checksum & 127


def encode_mts_bulk_dump(dump: MTSBulkDump) -> bytes:
    """Encode validated values to 406 SysEx data bytes, including XOR checksum."""
    data = bytearray((0x7e, dump.device_id, 8, 1, dump.program))
    data.extend(dump.name.encode('ascii').ljust(16, b'\0'))
    for entry in dump.entries:
        if entry is None:
            data.extend((127, 127, 127))
        else:
            data.extend((entry.semitone, entry.fraction >> 7, entry.fraction & 127))
    data.append(_checksum(data))
    return bytes(data)


def decode_mts_bulk_dump(data: Sequence[int]) -> MTSBulkDump:
    """Validate length, envelope, all fields and checksum before returning a table.

    Input is SysEx *data*, not framed F0/F7 bytes. Invalid/unsupported payloads
    raise ValueError. Reserved no-change words never become trusted frequencies.
    """
    if len(data) != MTS_BULK_LENGTH:
        raise ValueError(f'MTS bulk dump must have {MTS_BULK_LENGTH} data bytes')
    values = tuple(data)
    for index, value in enumerate(values):
        _seven_bit(value, f'byte {index}')
    if values[0] != 0x7e or values[2:4] != (8, 1):
        raise ValueError('Unsupported MTS bulk dump envelope (expected 7E device 08 01 program)')
    if _checksum(values) != 0:
        raise ValueError('MTS checksum mismatch')
    name = bytes(values[5:21]).rstrip(b'\0').decode('ascii')
    entries: list[MTSFrequency | None] = []
    for offset in range(21, 405, 3):
        semitone, msb, lsb = values[offset:offset + 3]
        entries.append(None if (semitone, msb, lsb) == (127, 127, 127)
                       else MTSFrequency(semitone, (msb << 7) | lsb))
    return MTSBulkDump(values[1], values[4], name, tuple(entries))


def validate_mts_bulk_dump(data: Sequence[int]) -> None:
    """Raise ValueError unless the entire supported payload is valid."""
    decode_mts_bulk_dump(data)
