from pathlib import Path

import mido

from aimusic.core.config import StyleConfig
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.annotate import annotate_beat_grid
from aimusic.ml.midi_ingest import parse_midi_beats


def _labels(
    path: Path, meter: str, hits: list[tuple[int, int]],
    families: tuple[str, ...] = ("straight", "syncopated"),
) -> list[str]:
    numerator, denominator = map(int, meter.split("/"))
    midi = mido.MidiFile(ticks_per_beat=480)
    chords = midi.add_track()
    chords.append(mido.MetaMessage("time_signature", numerator=numerator, denominator=denominator))
    for beat in range(numerator):
        chords.append(mido.Message("note_on", note=60, time=0 if beat == 0 else 1920 // denominator))
    drums = midi.add_track()
    last = 0
    for i, (tick, velocity) in enumerate(hits):
        drums.append(mido.Message("note_on", channel=9, note=36 + i, velocity=velocity, time=tick - last))
        last = tick
    midi.save(str(path))
    vocab = build_default_vocabularies(StyleConfig(allowed_meters=(meter,), groove_families=families))
    states = annotate_beat_grid(parse_midi_beats(path), vocab)
    return [vocab.grooves.token_for_id(s.groove_id).label for s in states]


def test_same_hit_counts_different_placement_and_accents(tmp_path: Path) -> None:
    hits = [(0, 90), (240, 80), (480, 70), (720, 100),
            (960, 95), (1080, 80), (1440, 70), (1560, 105)]
    assert _labels(tmp_path / "four.mid", "4/4", hits) == [
        "straight_8ths", "syncopated_8ths", "straight_16ths", "syncopated_16ths",
    ]


def test_simultaneous_hits_ghosts_and_early_attack(tmp_path: Path) -> None:
    hits = [(0, 100), (0, 90), (5, 75), (10, 85), (465, 100), (720, 95),
            (1080, 42), (1680, 96)]
    assert _labels(tmp_path / "five.mid", "5/4", hits) == [
        "straight_8ths", "straight_8ths", "straight_16ths", "syncopated_8ths", "straight_8ths",
    ]


def test_seven_eight_uses_two_two_three_and_absolute_sixteenths(tmp_path: Path) -> None:
    hits = [(0, 100), (240, 85), (720, 100), (960, 70), (1560, 110)]
    assert _labels(tmp_path / "seven.mid", "7/8", hits) == (
        ["straight_8ths"] * 2 + ["syncopated_8ths"] * 2 + ["syncopated_16ths"] * 3
    )


def test_restricted_vocabulary_keeps_subdivision(tmp_path: Path) -> None:
    labels = _labels(tmp_path / "restricted.mid", "4/4", [(120, 90)], ("straight",))
    assert labels == ["straight_16ths"] + ["straight_8ths"] * 3
