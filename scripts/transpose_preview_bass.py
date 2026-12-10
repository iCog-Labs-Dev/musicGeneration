"""Transpose just the bass track of an exported MIDI before a listening render."""

import argparse
from pathlib import Path

import mido


def transpose_bass(source: Path, output: Path, octaves: int) -> None:
    midi = mido.MidiFile(source)
    tracks = [track for track in midi.tracks if track.name == "bass"]
    if len(tracks) != 1:
        raise ValueError("Expected exactly one MIDI track named 'bass'.")
    for index, message in enumerate(tracks[0]):
        if message.type in ("note_on", "note_off", "polytouch"):
            note = message.note + 12 * octaves
            if not 0 <= note <= 127:
                raise ValueError(f"Bass note {message.note} transposes outside MIDI range.")
            tracks[0][index] = message.copy(note=note)
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate output path for the transposed MIDI.")
    output.parent.mkdir(parents=True, exist_ok=True)
    midi.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--octaves", type=int, default=1)
    args = parser.parse_args()
    transpose_bass(args.source, args.output, args.octaves)
