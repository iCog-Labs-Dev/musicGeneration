"""Sample the local Apple legato EXS maps for a monophonic fusion melody."""
from pathlib import Path
import struct

import numpy as np
import soundfile as sf

from aimusic.core.woodwinds import TRIO


def read_map(path, directory):
    """Read the key ranges and sample indexes in the stock woodwind maps."""
    data = path.read_bytes()
    pos = 0
    zones, names = [], []
    while pos + 84 <= len(data):
        tag, size = struct.unpack_from("<II", data, pos)
        start = pos + 84
        end = start + size
        if end > len(data):
            raise ValueError(f"Incomplete woodwind map: {path}")
        if tag == 0x1000101:
            if size < 96:
                raise ValueError("Incomplete woodwind zone.")
            root = data[start+1]
            lo, hi = data[start+6:start+8]
            index, = struct.unpack_from("<I", data, start+92)
            zones.append((root, lo, hi, index))
        elif tag == 0x3000101:
            names.append(data[pos+20:start].split(b"\0", 1)[0].decode())
        pos = end
    if not zones or pos != len(data):
        raise ValueError(f"Unsupported woodwind map: {path}")
    files = {p.name: p for p in directory.rglob("*") if p.is_file()}
    bank = {}
    for root, lo, hi, index in zones:
        if index >= len(names) or not lo <= hi <= 127:
            raise ValueError(f"Invalid woodwind zone: {path}")
        name = names[index]
        if name not in files:
            raise FileNotFoundError(directory / name)
        for pitch in range(lo, hi+1):
            bank[pitch] = root, files[name]
    return bank


def load_banks(maps, samples):
    assets = [Path(__file__)]
    banks = []
    for wind in TRIO:
        suffix = "" if wind.name == "Alto Sax" else " Legato"
        path = maps / (wind.name + suffix + ".exs")
        bank = read_map(path, samples / wind.name)
        assets.append(path)
        assets.extend(sorted({p for _, p in bank.values()}))
        banks.append(bank)
    return banks, assets


def _notes(events):
    bend, expression, playing = 0., 127, None
    for data, time in events:
        kind = data[0] & 0xf0
        if kind == 0xb0 and data[1] == 11:
            expression = data[2]
        elif kind == 0xe0:
            bend = (data[1] + 128 * data[2] - 8192) / 4096
            if playing is not None:
                playing[-1].append((time, bend))
        elif kind == 0x90 and data[2]:
            if playing is not None:
                raise ValueError("Woodwind doubles require a monophonic melody.")
            playing = time, data[1], data[2], expression, [(time, bend)]
        elif kind in (0x80, 0x90):
            if playing is None or data[1] != playing[1]:
                raise ValueError("Unmatched woodwind note-off.")
            yield (*playing, time)
            playing = None
    if playing is not None:
        raise ValueError("Unfinished woodwind note.")


def _sample(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 44100 or len(wave) < 17500:
        raise ValueError(f"Unsupported woodwind sample: {path}")
    wave = wave.mean(axis=1)
    start = max(0, np.argmax(abs(wave) > .025 * np.max(abs(wave))) - 220)
    wave = wave[start:]
    rms = np.sqrt(np.mean(wave[3000:17500]**2))
    if not np.isfinite(rms) or rms < 1e-7:
        raise ValueError(f"Silent woodwind sample: {path}")
    return wave / rms


def render(events, frames, banks):
    rate = 44100
    mix = np.zeros((frames, 2), dtype="float32")
    notes = list(_notes(events))
    for wind, bank in zip(TRIO, banks, strict=True):
        cache = {}
        angle = wind.pan * np.pi / 254
        stereo = np.array([np.cos(angle), np.sin(angle)]) * wind.level
        for onset, note, velocity, expression, bends, end in notes:
            pitch = note + wind.transpose
            if pitch not in bank:
                raise ValueError(f"{wind.name} has no zone for note {pitch}.")
            root, path = bank[pitch]
            if path not in cache:
                cache[path] = _sample(path)
            wave = cache[path]
            duration = end - onset
            release = min(.115, duration * .65)
            first = round(rate * onset)
            count = min(frames - first, round((duration + release) * rate))
            if count <= 0:
                continue
            dt = np.arange(count) / rate
            # Integrate the pitch wheel to keep the sample phase continuous.
            bend = np.interp(dt + onset, *zip(*bends))
            index = np.cumsum(2 ** ((pitch - root + bend) / 12)) - 1
            if index[-1] >= len(wave):
                raise ValueError(f"Note exceeds the recorded sustain of {path.name}.")
            part = np.interp(index, np.arange(int(index[-1])+2), wave[:int(index[-1])+2])
            part *= np.minimum(1., dt/.005) * np.cos(np.maximum(0, dt-duration)/release*np.pi/2)**2
            level = min(1.7, 1 / max(.01, np.sqrt(np.mean(part**2))))
            mix[first:first+count] += part[:, None] * stereo * level * (velocity/100)**1.4 * expression/127
    return mix
