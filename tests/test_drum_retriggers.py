from pathlib import Path

import mido

from aimusic.audio.drum_retriggers import prepare_drum_retriggers


def test_retriggers_close_previous_drum_without_shifting_attacks(tmp_path: Path) -> None:
    source = tmp_path / "source.mid"
    prepared = tmp_path / "prepared.mid"
    midi = mido.MidiFile()
    track = midi.add_track()
    track.extend([
        mido.Message("note_on", channel=9, note=42, velocity=90, time=8),
        mido.Message("note_on", channel=9, note=42, velocity=70, time=12),
        mido.Message("note_on", channel=9, note=42, velocity=0, time=4),
        mido.Message("note_on", channel=9, note=36, velocity=85, time=2),
        mido.Message("note_off", channel=9, note=42, time=6),
        mido.Message("note_off", channel=9, note=36, time=2),
    ])
    midi.save(source)
    original = source.read_bytes()

    assert prepare_drum_retriggers(source, prepared) == 1
    assert source.read_bytes() == original
    events = []
    tick = 0
    for message in mido.MidiFile(prepared).tracks[0]:
        tick += message.time
        if not message.is_meta:
            events.append((tick, message.type, message.note, message.velocity))
    assert events == [
        (8, "note_on", 42, 90),
        (20, "note_off", 42, 0),
        (20, "note_on", 42, 70),
        (26, "note_on", 36, 85),
        (32, "note_off", 42, 64),
        (34, "note_off", 36, 64),
    ]
    unused = tmp_path / "unused.mid"
    assert prepare_drum_retriggers(prepared, unused) == 0
    assert not unused.exists()
