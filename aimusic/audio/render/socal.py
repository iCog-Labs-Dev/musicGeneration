"""Render the local SoCal kit's EXS24 velocity zones from consolidated CAFs."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np


_HEADER_SIZE = 84
_ZONE_CHUNK = 0x41000101
_SAMPLE_CHUNK = 0x43000101
_TOM_ALIASES = {45: 43, 50: 48}
_HI_HAT_GROUPS = {42: 8, 46: 14}


@dataclass(frozen=True)
class Zone:
    low: int
    high: int
    start: int
    end: int
    group: int
    sample: int
    gain: float


def _zones(instrument):
    data = Path(instrument).read_bytes()
    position = 0
    zones = defaultdict(list)
    samples = []
    while position + _HEADER_SIZE <= len(data):
        tag, size = struct.unpack_from("<II", data, position)
        start = position + _HEADER_SIZE
        end = start + size
        if end > len(data):
            raise ValueError("Incomplete SoCal EXS chunk.")
        chunk = data[start:end]
        if tag == _SAMPLE_CHUNK:
            samples.append(data[position + 20:start].split(b"\0", 1)[0].decode())
        elif tag == _ZONE_CHUNK:
            if size != 148:
                raise ValueError("Unexpected SoCal EXS zone layout.")
            low, high = chunk[9:11]
            first, last = struct.unpack_from("<II", chunk, 12)
            group, sample = struct.unpack_from("<II", chunk, 88)
            db = struct.unpack_from("<b", chunk, 4)[0]
            zones[chunk[1]].append(Zone(low, high, first, last, group, sample, 10 ** (db / 20)))
        position = end
    if position != len(data) or not zones or not samples:
        raise ValueError("Invalid SoCal EXS instrument.")
    return zones, samples


def _caf_pcm(path):
    with path.open("rb") as file:
        if file.read(8)[:4] != b"caff":
            raise ValueError(f"{path.name} is not CAF audio.")
        info = None
        while header := file.read(12):
            tag, size = struct.unpack(">4sQ", header)
            offset = file.tell()
            if tag == b"desc":
                info = struct.unpack(">d4sIIIII", file.read(32))
            elif tag == b"data":
                # The first four bytes of the data chunk are an edit count.
                if info != (44100.0, b"lpcm", 0, 4, 1, 2, 16) or (size - 4) % 4:
                    raise ValueError(f"{path.name} is not 44.1 kHz stereo big-endian PCM.")
                return np.memmap(path, dtype=">i2", mode="r", offset=offset + 4,
                                 shape=((size - 4) // 4, 2))
            file.seek(offset + size)
    raise ValueError(f"{path.name} has no CAF audio chunk.")


def sample_paths(instrument: Path, samples_dir: Path) -> tuple[Path, ...]:
    _, names = _zones(instrument)
    if any(Path(name).name != name for name in names):
        raise ValueError("SoCal sample names must be filenames.")
    return tuple(samples_dir / name for name in names)


def render_socal(messages, frames, instrument, samples_dir):
    """Apply the stock kit's note zones and velocity layers to MIDI attacks."""
    zones, sample_names = _zones(instrument)
    pcm = [_caf_pcm(Path(samples_dir) / name) for name in sample_names]
    mix = np.zeros((frames, 2), dtype=np.float32)
    repeats = Counter()
    for data, seconds in messages:
        if data[0] & 0xF0 != 0x90 or data[2] == 0:
            continue
        _, note, velocity = data
        key = _TOM_ALIASES.get(note, note)
        group = _HI_HAT_GROUPS.get(key)
        choices = [
            zone for zone in zones.get(key, ())
            if zone.low <= velocity <= zone.high and (group is None or zone.group == group)
        ]
        if not choices:
            raise ValueError(f"SoCal has no mapping for note {note}, velocity {velocity}.")
        index = (key, velocity)
        zone = choices[repeats[index] % len(choices)]
        repeats[index] += 1
        source = pcm[zone.sample]
        if not 0 <= zone.start < zone.end <= len(source):
            raise ValueError(f"SoCal sample bounds are invalid for note {note}.")
        start = round(seconds * 44_100)
        size = min(zone.end - zone.start, frames - start)
        if size > 0:
            mix[start:start + size] += source[zone.start:zone.start + size] * (zone.gain / 32768)
    return mix.T
