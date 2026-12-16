from pathlib import Path

import mido

from aimusic.core.config import EDOConfig
from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.planning.fusion_vocabulary import apply_fusion_vocabulary
from aimusic.render.midi_render import render_midi
from aimusic.theory.edo import EDO


def test_fusion_scales_use_the_chord_colors_and_resolve_dominants():
    score = Score((), 480, 100.0)
    result = apply_fusion_vocabulary(score, bars=20, mode="scales", key=RNGKey(42), bend_range=12)
    by_bar = [[n for n in result.note_events if n.ton // 1920 == bar] for bar in range(20)]
    allowed = [
        {0, 2, 4, 6, 7, 9, 10},  # C Lydian dominant
        {7, 8, 10, 11, 1, 3, 5},  # G altered
        {7, 8, 10, 11, 1, 2, 4, 5},  # G half-whole diminished
        {0, 2, 3, 6, 7, 9, 10},  # C Dorian #4
        {0, 2, 4, 6, 8, 10},  # C whole tone
    ]
    for bar, index, extension in [(0, 0, 6), (4, 1, 8), (8, 2, 8), (12, 3, 6), (16, 4, 8)]:
        assert {n.h % 12 for n in by_bar[bar]} <= allowed[index]
        assert by_bar[bar][-1].h % 12 == extension
    assert (by_bar[5][-1].h, by_bar[6][0].h) == (71, 72)
    assert (by_bar[9][-1].h, by_bar[10][0].h) == (71, 72)


def test_fusion_intervallic_and_expressive_phrases_export(tmp_path: Path):
    backing = NoteEvent(0, 480, 36, 0.8, track="bass")
    score = Score((backing,), 480, 100.0)
    intervallic = apply_fusion_vocabulary(score, bars=12, mode="intervallic", key=RNGKey(42), bend_range=12)
    first_cell = [n.h % 12 for n in intervallic.note_events if n.track == "lead" and n.ton < 1440]
    assert first_cell == [0, 4, 7, 2, 6, 9]
    for bar, interval in [(1, 5), (3, 7), (8, 3)]:
        stack = [n.h for n in intervallic.note_events if n.track == "lead" and n.ton // 1920 == bar][:4]
        assert [b - a for a, b in zip(stack, stack[1:])] == [interval] * 3

    result = apply_fusion_vocabulary(score, bars=12, mode="expressive", key=RNGKey(42), bend_range=12)
    assert [n for n in result.note_events if n.track != "lead"] == [backing]
    for bar, count in enumerate((5, 7, 9)):
        notes = [n for n in result.note_events if n.track == "lead" and n.ton // 1920 == bar]
        assert len(notes) == count + 1
        assert notes[0].ton - bar * 1920 == 19
        assert notes[0].toff == notes[1].ton
    for bar, subdivision in [(3, 120), (7, 80)]:
        notes = [n for n in result.note_events if n.track == "lead" and n.ton // 1920 == bar]
        assert [n.ton - bar * 1920 for n in notes[:-1]] == list(range(0, subdivision * 12, subdivision))
        assert notes[0].toff < notes[1].ton
    assert Score.from_dict(result.to_dict()) == result
    target = tmp_path / "expressive.mid"
    render_midi(result, EDO(EDOConfig(n=12, base_tuning=0, pitch_bend_range=12)), str(target))
    midi = mido.MidiFile(target)
    lead = next(track for track in midi.tracks if track.name == "lead")
    wheels = [event.pitch for event in lead if event.type == "pitchwheel"]
    assert min(wheels) == -8192
    assert max(wheels) > 0  # vibrato crosses the nominal pitch
    assert wheels[-1] == 0
    bass = next(track for track in midi.tracks if track.name == "bass")
    assert all(event.pitch == 0 for event in bass if event.type == "pitchwheel")
